"""Checkpoint and embedding reuse for the three notebook workflows."""
from pathlib import Path
import hashlib
import json
import pickle
import uuid
import numpy as np
import torch
from cebra import CEBRA


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_save(path, writer):
    temp = path.with_name(uuid.uuid4().hex + path.suffix)
    try:
        writer(temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def plan(root, source, kind, frames, fs, threshold, params):
    if frames.step not in (None, 1) or not 0 <= frames.start < frames.stop:
        raise ValueError('Training frames must be a contiguous interval')
    joint = kind == 'kinematics_multisession'
    stat = source.stat()
    config = dict(kind=kind, joint=joint, frames=frames, fs=fs, threshold=threshold,
                  params=params, source=[str(source.resolve()), stat.st_size, stat.st_mtime_ns],
                  preprocessing=digest(Path(__file__).with_name('preprocessing.py')))
    identity = config.copy()
    if not joint:
        identity.pop('threshold')  # per-session training includes all sessions
    token = hashlib.sha256(repr(identity).encode()).hexdigest()[:16]
    for directory in ('models', 'embeddings', 'figures'):
        (root / directory).mkdir(parents=True, exist_ok=True)
    return config, root / 'embeddings' / f'{kind}_{token}.pkl'


def load_cache(path, config):
    if not path.is_file():
        return None
    try:
        with path.open('rb') as stream:
            saved = pickle.load(stream)
        if saved['token'] != path.stem:
            return None
        for name, fingerprint in saved['models'].items():
            checkpoint = path.parent.parent / 'models' / name
            if checkpoint.exists() and digest(checkpoint) != fingerprint:
                return None
        records = saved['records']
        size = config['frames'].stop - config['frames'].start
        for row in records.values():
            if row['embedding'].shape != (140, size, 3) or not np.isfinite(row['embedding']).all():
                return None
        return saved
    except (EOFError, pickle.UnpicklingError, KeyError, ValueError, AttributeError):
        print('Incomplete embedding cache. Rebuilding from checkpoints.')
        return None


def legacy_model(root, config, index, key):
    # These 14 files predate input fingerprints. Only allow the recorded original copies.
    if config['kind'] != 'position' or config['frames'] != slice(30, 180) or config['fs'] != 30:
        return None
    manifest = json.loads(Path(__file__).with_name('position_legacy.json').read_text())
    safe = ''.join(ch if ch.isalnum() or ch in '._-' else '_' for ch in str(key)).strip('._-')
    path = root / f'cebra_pos_only_session_{index:02d}_{safe}.pt'
    if (manifest['preprocessing'] != config['preprocessing']
            or manifest['source'] != config['source'] or not path.exists()
            or manifest['files'].get(path.name) != digest(path)):
        return None
    with path.with_name(path.stem + '_params.pkl').open('rb') as stream:
        params = pickle.load(stream)
    if all(params.get(k) == v for k, v in config['params'].items() if k != 'verbose'):
        return path


def fit_or_load(cache_path, config, signals, records, train_missing, force):
    root = cache_path.parent.parent / 'models'
    joint = config['joint']
    groups = [list(records)] if joint else [[name] for name in records]
    paths = []
    for index, keys in enumerate(groups):
        path = root / f'{cache_path.stem}_{index:02d}.pt'
        if not force and not path.exists():
            path = legacy_model(root, config, index, keys[0]) or path
        if force or not path.exists():
            if not train_missing and not force:
                raise FileNotFoundError(f'Missing {path}. Enable TRAIN_MISSING_MODELS to fit.')
            print('Training', path.name)
            x = [signals[k] for k in keys]
            y = [records[k]['labels'] for k in keys]
            model = CEBRA(**config['params'])
            if joint:
                model.fit(x, [torch.from_numpy(a) for a in y])
            else:
                model.fit(x[0], y[0])
            atomic_save(path, model.save)
            metadata = dict(config=config, session_keys=keys,
                            scaling={key: records[key]['scaling'] for key in keys})
            atomic_save(path.with_suffix('.pkl'),
                        lambda dest: dest.write_bytes(pickle.dumps(metadata)))
            del model
        else:
            print('Reusing', path.name)
        paths.append(path)
    return paths


def embed(cache_path, config, signals, records, paths):
    joint = config['joint']
    for i, path in enumerate(paths):
        model = CEBRA.load(path, weights_only=False)
        keys = list(records) if joint else [list(records)[i]]
        for j, key in enumerate(keys):
            x = signals[key]
            z = model.transform(x, session_id=j) if joint else model.transform(x)
            if z.shape != (len(x), 3) or not np.isfinite(z).all():
                raise ValueError(f'Invalid embedding for {key}')
            records[key]['embedding'] = np.asarray(z).reshape(140, -1, 3)
        del model
    saved = dict(token=cache_path.stem, config=config, records=records,
                 models={p.name: digest(p) for p in paths})
    atomic_save(cache_path, lambda path: path.write_bytes(pickle.dumps(saved, protocol=5)))
    return saved
