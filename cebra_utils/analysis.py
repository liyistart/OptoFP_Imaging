"""Distance and session-level statistics shared across model types."""
import numpy as np
import pandas as pd
import pingouin as pg
from scipy.ndimage import gaussian_filter1d


def block_distances(trials, interval, sigma):
    if len(trials) != 140 or interval.stop > trials.shape[1]:
        raise ValueError('Expected 140 trials covering the analysis interval')
    smooth = gaussian_filter1d(trials, sigma=sigma, axis=1)
    reference = smooth[:40].mean(axis=0)[interval]
    vectors = smooth[:, interval]
    euclidean = np.linalg.norm(vectors - reference, axis=2)

    def unit(x):
        x = x.astype(np.float64)
        norms = np.linalg.norm(x, axis=-1, keepdims=True)
        if not np.isfinite(norms).all() or np.any(norms <= 1e-12):
            raise ValueError('Angular distance requires finite, nonzero vectors')
        return x / norms

    cosine = (unit(vectors) * unit(reference)).sum(axis=2)
    angular = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
    return tuple(d.mean(axis=1).reshape(14, 10).mean(axis=1) for d in (euclidean, angular))


def distances(records, frames, window, sigma):
    if not frames.start <= window.start < window.stop <= frames.stop:
        raise ValueError('Analysis frames must lie within training frames')
    if len(records) < 2:
        raise ValueError('At least two eligible sessions are required')
    interval = slice(window.start - frames.start, window.stop - frames.start)
    pairs = [block_distances(row['embedding'], interval, sigma) for row in records.values()]
    return tuple(np.stack(values) for values in zip(*pairs))


def statistics(all_blocks, session_keys=None):
    """Keep the original ANOVA, post-hoc family and perturbation trend."""
    n_sessions, n_blocks = all_blocks.shape
    if n_blocks != 14:
        raise ValueError(f'Expected 14 trial blocks, found {n_blocks}')

    # Overall repeated-measures ANOVA across all blocks.
    df = pd.DataFrame([
        {'Session': session_id, 'Block': block_id, 'Value': all_blocks[session_id, block_id - 1]}
        for session_id in range(n_sessions)
        for block_id in range(1, n_blocks + 1)
    ])
    rm_anova = pg.rm_anova(
        data=df,
        dv='Value',
        within='Block',
        subject='Session',
        detailed=True,
        correction=True,
    )
    rm_columns = [
        col for col in ['Source', 'DF', 'ddof1', 'ddof2', 'F', 'p_unc', 'p-GG-corr', 'p_GG_corr', 'eps']
        if col in rm_anova.columns
    ]
    block_row = rm_anova.loc[rm_anova['Source'] == 'Block']
    if block_row.empty:
        raise RuntimeError('Pingouin did not return a Block effect')
    gg_col = 'p_GG_corr' if 'p_GG_corr' in rm_anova.columns else 'p-GG-corr'
    block_p = block_row[gg_col].iloc[0]

    print('=' * 60)
    print('REPEATED-MEASURES ANOVA ACROSS 14 TRIAL BLOCKS')
    print('=' * 60)
    print(rm_anova[rm_columns].to_string(index=False))
    print(f'Greenhouse-Geisser corrected block effect: p = {block_p:.4e}')

    # Follow with FDR-corrected comparisons of each block against the pre baseline.
    baseline = np.mean(all_blocks[:, :4], axis=1)
    baseline_records = []
    for session_id in range(n_sessions):
        baseline_records.append({
            'Session': session_id,
            'Contrast': 'Pre baseline',
            'Value': baseline[session_id],
        })
        for block_id in range(1, n_blocks + 1):
            baseline_records.append({
                'Session': session_id,
                'Contrast': f'Block {block_id}',
                'Value': all_blocks[session_id, block_id - 1],
            })
    baseline_df = pd.DataFrame(baseline_records)
    baseline_posthoc = pg.pairwise_tests(
        data=baseline_df,
        dv='Value',
        within='Contrast',
        subject='Session',
        parametric=True,
        padjust='fdr_bh',
        effsize='hedges',
    )
    required_posthoc_columns = ['A', 'B', 'T', 'dof', 'p_unc', 'p_corr', 'hedges']
    missing_posthoc_columns = [col for col in required_posthoc_columns if col not in baseline_posthoc.columns]
    if missing_posthoc_columns:
        raise KeyError(f'Pingouin pairwise_tests is missing columns: {missing_posthoc_columns}')
    baseline_posthoc = baseline_posthoc[
        (baseline_posthoc['A'] == 'Pre baseline') | (baseline_posthoc['B'] == 'Pre baseline')
    ].copy()
    baseline_posthoc = baseline_posthoc[required_posthoc_columns]
    baseline_summary = baseline_posthoc.copy()
    baseline_summary['Block'] = [
        int((row['B'] if row['A'] == 'Pre baseline' else row['A']).replace('Block ', ''))
        for _, row in baseline_summary.iterrows()
    ]
    baseline_summary['Sig.'] = np.where(baseline_summary['p_corr'] < 0.05, '*', '')
    baseline_summary = baseline_summary.sort_values('Block')
    baseline_summary = baseline_summary[['Block', 'p_corr', 'hedges', 'Sig.']].rename(
        columns={'p_corr': 'FDR p', 'hedges': 'Hedges g'}
    )

    print('\nBLOCKS VS PRE-BASELINE (FDR-BH CORRECTED)')
    print(baseline_summary.to_string(
        index=False,
        formatters={'FDR p': '{:.3g}'.format, 'Hedges g': '{:.2f}'.format},
    ))
    print('* FDR-adjusted p < 0.05')

    # Then assess attenuation specifically within perturbation blocks 5--10.
    perturbation_blocks = all_blocks[:, 4:10]
    perturbation_numbers = np.arange(5, 11, dtype=float)
    from scipy.stats import linregress
    keys = list(range(n_sessions)) if session_keys is None else list(session_keys)
    if len(keys) != n_sessions:
        raise ValueError('Expected one session key per row')
    fits = [linregress(perturbation_numbers, values) for values in perturbation_blocks]
    regressions = pd.DataFrame({
        'Session': keys,
        'Slope': [fit.slope for fit in fits],
        'Intercept': [fit.intercept for fit in fits],
        'R2': [fit.rvalue**2 for fit in fits],
        'Slope_SE': [fit.stderr for fit in fits],
        'p_unc': [fit.pvalue for fit in fits],
    })
    print('\nSESSION REGRESSIONS ON BLOCKS 5--10 (two-sided, uncorrected slope p-values)')
    print(regressions.to_string(index=False, float_format='{:.5g}'.format))
    perturbation_slopes = regressions['Slope'].to_numpy()
    perturbation_trend = pg.ttest(perturbation_slopes, 0, paired=False)
    trend_p_col = 'p_val' if 'p_val' in perturbation_trend.columns else 'p-val'
    trend_d_col = 'cohen_d' if 'cohen_d' in perturbation_trend.columns else 'cohen-d'
    perturbation_trend_p = perturbation_trend[trend_p_col].iloc[0]
    perturbation_trend_t = perturbation_trend['T'].iloc[0]
    perturbation_trend_d = perturbation_trend[trend_d_col].iloc[0]

    print('\n' + '=' * 60)
    print('ATTENUATION ACROSS PERTURBATION BLOCKS 5--10')
    print('=' * 60)
    print(f'Mean slope = {np.mean(perturbation_slopes):.4e} CEBRA-distance units/block')
    print(
        f'One-sample t-test: t = {perturbation_trend_t:.3f}, '
        f'p = {perturbation_trend_p:.4e}, d = {perturbation_trend_d:.3f}'
    )

    perturbation_df = pd.DataFrame([
        {
            'Session': session_id,
            'Block': block_id,
            'Value': perturbation_blocks[session_id, block_id - 5],
        }
        for session_id in range(n_sessions)
        for block_id in range(5, 11)
    ])
    perturbation_rm_anova = pg.rm_anova(
        data=perturbation_df,
        dv='Value',
        within='Block',
        subject='Session',
        detailed=True,
        correction=True,
    )
    perturbation_block_row = perturbation_rm_anova.loc[
        perturbation_rm_anova['Source'] == 'Block'
    ]
    if perturbation_block_row.empty:
        raise RuntimeError('Pingouin did not return a perturbation Block effect')
    perturbation_gg_col = (
        'p_GG_corr' if 'p_GG_corr' in perturbation_rm_anova.columns else 'p-GG-corr'
    )
    unc_col = 'p_unc' if 'p_unc' in perturbation_block_row else 'p-unc'
    print('Repeated-measures ANOVA across blocks 5--10:')
    print(
        f"  F = {perturbation_block_row['F'].iloc[0]:.3f}, "
        f"uncorrected p = {perturbation_block_row[unc_col].iloc[0]:.4e}, "
        f"GG-corrected p = {perturbation_block_row[perturbation_gg_col].iloc[0]:.4e}"
    )
    return dict(regressions=regressions, anova=rm_anova, posthoc=baseline_summary, slopes=perturbation_slopes,
                trend=perturbation_trend, perturbation_anova=perturbation_rm_anova)
