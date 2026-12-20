"""Notebook figures. Functions return figures for display or PDF export."""
import math
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import sem
from scipy.ndimage import gaussian_filter1d
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MarkerPath
from mpl_toolkits.mplot3d import proj3d


class DirectionArrow(PathPatch):
    """Open chevron oriented along the projected trajectory."""
    def __init__(self, points, color):
        super().__init__(MarkerPath(np.zeros((3, 2)), [1, 2, 2]),
                         facecolor='none', edgecolor='black', linewidth=2,
                         capstyle='round', joinstyle='round', zorder=8)
        self.points = points

    def do_3d_projection(self):
        return 0

    def draw(self, renderer):
        ax = self.axes
        x, y, _ = proj3d.proj_transform(*self.points.T, ax.get_proj())
        before, center, after = ax.transData.transform(np.column_stack((x, y)))
        delta = after - before
        length = np.linalg.norm(delta)
        if length < 1e-8:
            return
        unit = delta / length
        step = unit * renderer.points_to_pixels(7)
        side = np.array([-unit[1], unit[0]]) * renderer.points_to_pixels(4.5)
        vertices = [center-step+side, center, center-step-side]
        self.get_path().vertices[:] = ax.transData.inverted().transform(vertices)
        super().draw(renderer)


def mark_average_lift_and_direction(ax, trajectory, lift_idx, direction_idx, color):
    lift_idx = int(round(lift_idx))
    ax.plot(*trajectory[lift_idx:lift_idx+1].T, linestyle='none', marker='o',
            markersize=9, markerfacecolor='none', markeredgecolor='black',
            markeredgewidth=2.1, zorder=9)
    # Interpolate fractional frame times, including the local tangent.
    i = int(np.floor(direction_idx))
    fraction = direction_idx - i
    indices = i + np.arange(-1, 2)
    points = trajectory[indices]
    if fraction:
        points = (1 - fraction) * points + fraction * trajectory[indices + 1]
    ax.add_artist(DirectionArrow(points, color))


def frame_slice(train, view):
    if view.step not in (None, 1) or not train.start <= view.start < view.stop <= train.stop:
        raise ValueError('Display frames must lie within the training window')
    return slice(view.start - train.start, view.stop - train.start)


def grid(records):
    rows = 1 if len(records) == 1 else 3
    cols = math.ceil(len(records)/rows)
    fig, axes = plt.subplots(rows, cols, squeeze=False,
                             figsize=(6, 6) if rows == 1 else (4*cols, 12),
                             subplot_kw={'projection': '3d'})
    fig.subplots_adjust(wspace=0, hspace=0)
    for ax in axes.flat:
        ax.set_axis_off()
    for ax, row in zip(axes.flat, records.values()):
        ax.text2D(.5, .97, f"{row['neurons']} neurons", transform=ax.transAxes,
                  ha='center', va='top', fontsize=11, color='#364047')
    return fig, axes.flat


def embeddings(records, interval, joint):
    fig, axes = grid(records)
    for ax, row in zip(axes, records.values()):
        z = row['embedding'][:, interval]
        for label, color in [(-1, '#59689a'), (1, '#C13C33')]:
            mask = row['trial_label'] == label
            if not mask.any():
                continue
            colors = dict(color=color) if joint else dict(
                c=row['position'][mask, interval, 1].ravel(), cmap='rainbow')
            ax.scatter(*z[mask].reshape(-1, 3).T, **colors, s=.05, alpha=.75, rasterized=True)
    return fig


def trajectories(records, interval, trials, lift, delay, sigma):
    fig, axes = grid(records)
    direction = lift + delay
    length = interval.stop - interval.start
    if not 0 <= lift < length or not 1 <= direction < length-1:
        raise ValueError('Display window must include lift and frames around the direction arrow')
    ids = np.asarray(list(trials)) - 1
    if not len(ids) or ids.min() < 0 or ids.max() >= 140:
        raise ValueError('Select trials from 1 through 140')
    for ax, row in zip(axes, records.values()):
        z = gaussian_filter1d(row['embedding'][ids, interval], sigma, axis=1)
        for label, color in [(-1, '#a4aca7'), (1, '#C13C33')]:
            group = z[row['trial_label'][ids] == label]
            if not len(group):
                continue
            for track in group:
                ax.plot(*track.T, color=color, alpha=.3, lw=1)
                ax.plot(*track[lift:lift+1].T, ls='none', marker='o', markersize=4,
                        markerfacecolor='none', markeredgecolor=color, markeredgewidth=.9,
                        alpha=.65, zorder=3)
            average = group.mean(axis=0)
            ax.plot(*average.T, color=color, linewidth=3)
            mark_average_lift_and_direction(ax, average, lift, direction, color)
    return fig


def selected(row, interval, trials, sigma, title, *, lift, delay):
    z = row['embedding'][:, interval]
    fig = plt.figure(figsize=(10, 5))
    fig.suptitle(title, fontsize=20)
    colors = np.array(['#59689a', '#a4aca7', '#C13C33'])[row['deviation'][:, interval].ravel()+1]
    for i, name in enumerate(('Pos', 'Dev')):
        ax = fig.add_subplot(1, 2, i+1, projection='3d')
        ax.set_title(name, fontsize=20, y=0)
        kwargs = dict(c=colors) if i else dict(c=row['position'][:, interval, 0].ravel(), cmap='turbo')
        ax.scatter(*z.reshape(-1, 3).T, **kwargs, s=.1)
        ax.view_init(elev=-60, azim=-60)
        ax.set_axis_off()
    tracks = trajectories({'selected': row}, interval, trials, lift, delay, sigma)
    return fig, tracks


def plot_distance(values, ylabel, window):
    start, stop = window.start, window.stop
    pre_blocks = np.arange(1, 5)
    dev_blocks = np.arange(5, 11)
    post_blocks = np.arange(11, 15)
    mean_pre, sem_pre = values[:, :4].mean(axis=0), sem(values[:, :4], axis=0)
    mean_dev, sem_dev = values[:, 4:10].mean(axis=0), sem(values[:, 4:10], axis=0)
    mean_post, sem_post = values[:, 10:14].mean(axis=0), sem(values[:, 10:14], axis=0)
    mean_all = np.concatenate([mean_pre, mean_dev, mean_post])
    block_numbers = np.arange(1, 15)

    phase_colors = {'pre': '#59689a', 'dev': '#C13C33', 'post': '#80A492'}
    fig, ax = plt.subplots(figsize=(6, 6))
    for session_values in values:
        ax.plot(block_numbers, session_values, color='#a4aca7', alpha=0.5, linewidth=1, zorder=0)
    ax.plot(block_numbers, mean_all, color='black', linewidth=1.5, zorder=2)
    ax.errorbar(pre_blocks, mean_pre, yerr=sem_pre, fmt='o', color=phase_colors['pre'],
                markersize=12, markeredgewidth=2, capsize=0, elinewidth=1, label='Pre', zorder=3)
    ax.errorbar(dev_blocks, mean_dev, yerr=sem_dev, fmt='o', color=phase_colors['dev'],
                markersize=12, markeredgewidth=2, capsize=0, elinewidth=1, label='Pert', zorder=3)
    ax.errorbar(post_blocks, mean_post, yerr=sem_post, fmt='o', color=phase_colors['post'],
                markersize=12, markeredgewidth=2, capsize=0, elinewidth=1, label='Post', zorder=3)
    ylim = ax.get_ylim()
    ax.add_patch(plt.Rectangle((4.5, ylim[0]), 6, ylim[1] - ylim[0],
                                facecolor=phase_colors['dev'], alpha=0.1, zorder=0))
    ax.axhline(y=0, color='k', linestyle='--', dashes=(3, 3), alpha=0.3)
    ax.set_xticks([1, 5, 11, 14])
    ax.set_xlim(0.5, 14.5)
    ax.set_ylim(ylim)
    ax.set_xlabel('Block Number')
    ax.set_ylabel(f'{ylabel} (window {start}:{stop})')
    ax.set_title('Across-session CEBRA Separation by Block')
    ax.legend()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    return fig
