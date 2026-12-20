"""Prepare aligned trials while preserving the original position and deviation definitions."""
import pickle
import numpy as np
import torch


def load_results(path):
    with path.open('rb') as stream:
        return pickle.load(stream)['results']


def prepare_session(result, session_key, frames, fs, position_only):
    FRAME_SLICE = frames
    FS_2P = fs
    FP_FRAME_NUM_2P = 2 * fs
    REACH_TRIALS_PER_SESSION = 140
    mpp_side = 0.1

    neural_spks = result['spks_align']
    dev_on_frames_2p = result['dev_on_frames_2p']
    reach_mask = np.arange(neural_spks.shape[1]) < REACH_TRIALS_PER_SESSION
    dev_mask = ~np.isnan(dev_on_frames_2p) & reach_mask
    non_deviated_mask = np.isnan(dev_on_frames_2p) & reach_mask

    n_trials, n_frames = neural_spks.shape[1], neural_spks.shape[2]
    dev_feat = 1
    dev_state = np.zeros((n_trials, n_frames, dev_feat), dtype=int)
    has_deviated_trials = np.any(dev_mask)
    mean_onset = int(np.nanmean(dev_on_frames_2p[dev_mask])) if has_deviated_trials else 0

    for trial_idx in range(n_trials):
        if dev_mask[trial_idx]:
            start = int(dev_on_frames_2p[trial_idx])
            end = min(start + FP_FRAME_NUM_2P, n_frames)
            dev_state[trial_idx, start:end, 0] = 1
        elif non_deviated_mask[trial_idx]:
            if has_deviated_trials:
                start = mean_onset
                end = min(start + FP_FRAME_NUM_2P, n_frames)
                dev_state[trial_idx, start:end, 0] = -1
            else:
                dev_state[trial_idx, :, 0] = -1

    trk_array_side = result['trk_side']
    bodyparts_side = result['bodyparts_side']
    hand_parts_side = [
        'leftfinger0', 'leftfinger1', 'leftfinger2', 'leftfinger3',
        'leftfingerroot0', 'leftfingerroot1', 'leftfingerroot2', 'leftfingerroot3',
    ]
    hand_idx_side = []
    for part in hand_parts_side:
        matches = np.where(bodyparts_side == part)[0]
        idx = matches[1] if len(matches) > 1 else matches[0]
        hand_idx_side.append(idx)

    tmp_hand_trk_side = np.take(trk_array_side, hand_idx_side, axis=2)
    offset = np.array([400, 400])
    hand_pos_side = (offset - np.median(tmp_hand_trk_side, axis=2)) * mpp_side

    signal_input_sel = neural_spks[:, reach_mask, :]
    tmp_hand_pos_side_sel = hand_pos_side[reach_mask, :, :]
    dev_state_sel = dev_state[reach_mask, :, :]

    n_trial, n_vid_frames, _ = tmp_hand_pos_side_sel.shape
    n_neuron, n_trial2, n_2p_frames = signal_input_sel.shape
    assert n_trial == n_trial2, 'Trial numbers must match'

    frame_idx = np.round(np.linspace(0, n_vid_frames - 1, n_2p_frames)).astype(int)
    pos_downsampled = tmp_hand_pos_side_sel[:, frame_idx, :]
    pos_slice = pos_downsampled[:, FRAME_SLICE, :]
    neural_slice = signal_input_sel[:, :, FRAME_SLICE]
    dev_state_slice = dev_state_sel[:, FRAME_SLICE, :]
    neural_per_trial = np.transpose(neural_slice, (1, 2, 0))
    pos_per_trial = pos_slice

    n_trial_nt, slice_len_nt, n_neuron = neural_per_trial.shape
    n_trial_pos, slice_len_pos, n_feats = pos_per_trial.shape
    assert n_trial_nt == n_trial_pos and slice_len_nt == slice_len_pos, (
        f'Mismatch neural vs behavior shapes: {(n_trial_nt, slice_len_nt)} '
        f'vs {(n_trial_pos, slice_len_pos)}'
    )

    total_frames = n_trial_nt * slice_len_nt
    neural_flat = neural_per_trial.reshape(total_frames, n_neuron).astype(np.float32)
    pos_flat = pos_per_trial.reshape(total_frames, n_feats).astype(np.float32)
    dev_state_flat = dev_state_slice.reshape(total_frames, dev_feat).astype(np.float32)

    if not np.isfinite(neural_flat).all():
        neural_flat = np.nan_to_num(neural_flat, nan=0.0, posinf=0.0, neginf=0.0)
    if not np.isfinite(pos_flat).all():
        col_mean = np.nanmean(np.where(np.isfinite(pos_flat), pos_flat, np.nan), axis=0)
        if not np.isfinite(col_mean).all():
            raise ValueError(f'Position contains an entirely non-finite feature in session {session_key!r}')
        row_idx, col_idx = np.where(~np.isfinite(pos_flat))
        pos_flat[row_idx, col_idx] = col_mean[col_idx]

    # Differentiate along time only, never across trial boundaries.
    xy = pos_flat.reshape(n_trial_nt, slice_len_nt, 2)
    velocity = np.gradient(xy, 1.0 / FS_2P, axis=1)
    raw_labels = np.concatenate((xy, velocity), axis=2).reshape(total_frames, 4)
    center = raw_labels.mean(axis=0, dtype=np.float64)
    scale = raw_labels.std(axis=0, dtype=np.float64)
    scale[scale == 0] = 1.0
    labels = ((raw_labels - center) / scale).astype(np.float32)
    if not np.isfinite(labels).all():
        raise ValueError(f'Invalid kinematic labels for {session_key}')


    if n_trial != 140 or slice_len_nt != frames.stop - frames.start:
        raise ValueError(f'Incomplete training window or trial count in {session_key}')
    record = dict(position=xy, velocity=velocity, trial_label=np.where(dev_mask[reach_mask], 1, -1),
                  deviation=dev_state_slice[..., 0], neurons=n_neuron,
                  labels=pos_flat if position_only else labels,
                  scaling=None if position_only else dict(mean=center, scale=scale))
    return torch.from_numpy(neural_flat), record


def prepare_all(results, config):
    signals, records = {}, {}
    for key, result in results.items():
        if config['joint'] and result['spks_align'].shape[0] <= config['threshold']:
            continue
        signals[key], records[key] = prepare_session(
            result, key, config['frames'], config['fs'], config['kind'] == 'position')
    if sum(r['neurons'] > config['threshold'] for r in records.values()) < 2:
        raise ValueError('Need at least two eligible sessions')
    return signals, records
