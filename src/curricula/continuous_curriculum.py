from dataclasses import dataclass

import numpy as np

from src.config import Category


@dataclass(frozen=True)
class DifficultyAnchors:
    """Environment parameters at the two ends of the difficulty axis.

    Attributes:
        easiest: Category. Parameters at difficulty 0.0.
        hardest: Category. Parameters at difficulty 1.0 (keep it feasible).
    """
    easiest: Category
    hardest: Category


def interpolate_category(difficulty, anchors, name="continuous"):
    """Map a scalar difficulty to a concrete Category by linear interpolation of every parameter.

    Args:
        difficulty: float in [0, 1]. 0 = anchors.easiest, 1 = anchors.hardest (values are clipped).
        anchors: DifficultyAnchors.
        name: str. Name given to the returned Category (shown in logs).

    Returns:
        Category with num_obstacles rounded to an int, radius_range and noise_std interpolated.
    """
    difficulty = float(np.clip(difficulty, 0.0, 1.0))
    easiest, hardest = anchors.easiest, anchors.hardest

    def blend(easy_value, hard_value):
        return easy_value + difficulty * (hard_value - easy_value)

    return Category(name=f"{name}_{difficulty:.2f}",
                    num_obstacles=int(round(blend(easiest.num_obstacles, hardest.num_obstacles))),
                    radius_range=(blend(easiest.radius_range[0], hardest.radius_range[0]),
                                  blend(easiest.radius_range[1], hardest.radius_range[1])),
                    noise_std=blend(easiest.noise_std, hardest.noise_std))
