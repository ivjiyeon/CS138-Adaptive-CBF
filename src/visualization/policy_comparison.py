"""Replay final checkpoints on common continuous-difficulty layouts."""
import csv

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import Circle

from src.curricula.continuous_curriculum import interpolate_category
from src.plotting import method_color, save_figure
from src.train_parallel import DEFAULT_DIFFICULTY_ANCHORS
from src.visualization.visualize_policy import load_trained_policy, rollout_policy


def plot_final_policies(directory, destination, methods, state, columns, seed=0, layout_seed=10000):
    """One policy per row, one shared layout per column. No fitting or seed selection."""
    levels = (np.arange(columns) + .5) / columns
    tasks = [interpolate_category(d, DEFAULT_DIFFICULTY_ANCHORS) for d in levels]
    names = {'cbf': 'Uniform', 'cbf_fixed': 'Fixed', 'cbf_adaptive': 'Adaptive'}
    fig, axes = plt.subplots(len(methods), columns, squeeze=False,
                             figsize=(2.35*columns+.65, 2.68*len(methods)+.35),
                             layout='constrained')
    records, layouts = [], {}
    for row, method in enumerate(methods):
        agent, env = load_trained_policy(directory/method/f'seed{seed}'/'model.pt')
        env.categories = tasks
        color = method_color(method)
        for col, level in enumerate(levels):
            ax = axes[row, col]
            positions, infos = rollout_policy(agent, env, col, layout_seed+col, state == 'on')
            layout = np.concatenate([positions[0], env.goal_position,
                                     env.obstacle_centers.ravel(), env.obstacle_radii])
            if not np.array_equal(layouts.setdefault(col, layout), layout):
                raise ValueError(f'Unmatched layouts for {method} at difficulty {level}')
            last = infos[-1]
            outcome = ('Safe' if last['safe_success'] else 'Collision' if last['collided']
                       else 'Unsafe goal' if last['reached_goal'] else 'Timeout')
            records.append(dict(method=method, training_seed=seed, layout_seed=layout_seed+col,
                                difficulty=level, obstacles=len(env.obstacle_radii),
                                filter=state, outcome=outcome, steps=len(infos)))
            bound = env.config.world_size / 2
            ax.set(xlim=(-bound,bound), ylim=(-bound,bound), aspect='equal', xticks=[], yticks=[])
            for center, radius in zip(env.obstacle_centers, env.obstacle_radii):
                ax.add_patch(Circle(center, radius+env.config.min_safety_distance,
                                    fill=False, ec='#83909A', ls=':', lw=.9))
                ax.add_patch(Circle(center, radius, color='#CED6DC'))
            ax.plot(*positions.T, color=color, lw=1.8)
            ax.scatter(*positions[0], s=32, color='#142F45', zorder=4)
            ax.scatter(*env.goal_position, s=100, marker='*', color='#F4AD21',
                       edgecolors='#674000', linewidth=.6, zorder=4)
            if not last['reached_goal']:
                ax.scatter(*positions[-1], marker='x', color='#982323', s=45, zorder=5)
            if not row:
                ax.set_title(f'd = {level:.3g}', fontsize=13)
            if not col:
                ax.set_ylabel(names[method], color=color, weight='bold', fontsize=13)
            ax.set_xlabel(f'{outcome} · {len(infos)} steps', fontsize=11)
    destination.mkdir(parents=True, exist_ok=True)
    with (destination/'final_policies.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    return save_figure(fig, destination, 'final_policies.png')
