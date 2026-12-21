"""V6 uses tier-major indexing. Every arm draws from these same 24 cells."""
import numpy as np

from src.config import Category

SKILLS = ("sparse", "dense", "large", "gate", "detour", "multi_turn", "trap", "noisy")
RANDOM_SKILLS = ("sparse", "dense", "large", "noisy")


def skill_task(index):
    tier, skill = divmod(index, len(SKILLS))
    name = SKILLS[skill]
    count, radii, noise = {
        "sparse": ((2, 3, 4)[tier], (.35, .75), .02),
        "dense": ((4, 7, 11)[tier], (.45, 1.05), .08),
        "large": ((3, 4, 6)[tier], ((.6, .9), (.9, 1.2), (1.2, 1.7))[tier], .06),
        "gate": ((2, 5, 9)[tier], (.65, 1.15), .06),
        "detour": ((2, 4, 6)[tier], (.5+.25*tier, .8+.3*tier), .05),
        "multi_turn": (3*(tier+2), (.88, .92), .04),
        "trap": (5+2*tier, (.45, .8), .04),
        "noisy": (5, (.45, .95), (.05, .17, .3)[tier]),
    }[name]
    return Category(name, count, radii, noise, skill_tier=tier)


def skill_layout(rng, config, category):
    """Construct alternating barriers or a pocket of increasing depth."""
    from src.layouts import structured_layout
    name, tier = category.name, category.skill_tier
    if name in ("gate", "detour"):
        return structured_layout(rng, config, category, name)
    sign = rng.choice([-1, 1])
    if name == "multi_turn":
        # Each column touches one wall. Successive openings switch sides.
        centers, radii = [], []
        for k, x in enumerate(np.linspace(-2.68, 2.68, tier+2)):
            side = sign*(-1)**k
            offset = rng.uniform(-.025, .025)
            centers.extend([[x, side*y+offset] for y in (.98, 2.8, 4.4)])
            radii.extend(rng.uniform(*category.radius_range, 3))
        route = [[-4., 0.], [4., 0.]]
    else:
        depth = (1.35, 2., 2.7)[tier] + rng.uniform(-.08, .08)
        centers = [[0., 0.], [0., 2.1], [0., -2.1]]
        radii = [1.05]*3
        for side in (-1, 1):
            for x in np.linspace(-depth, 0, tier+2)[:-1]:
                centers.append([x, side*2.1])
                radii.append(1.05)
        route = [[-2., 0.], [4., 0.]]
    return name, np.array(route), np.array(centers), np.array(radii)
