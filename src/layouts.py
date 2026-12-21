"""Structured 2D training tasks with a collision-free reference polyline."""
import numpy as np


def structured_layout(rng, config, category, requested=None):
    count = config.obstacle_count(category)
    if config.space_dim != 2 or count < 2 or config.world_size != 10 or config.min_safety_distance > .4:
        raise ValueError("Structured tasks require the standard 2D world, margin <= .4 and >=2 obstacles")
    sign = rng.choice([-1, 1])
    start, goal = np.array([-4., 0.]), np.array([4., 0.])
    margin = config.min_safety_distance
    radii = rng.uniform(*category.radius_range, size=count)
    offset = sign * rng.uniform(.45, .95)
    if requested == 'trap' or (requested is None and count >= 5 and rng.random() < 1/3):
        # Overlapping discs span x=0 from -3.55 to 3.55. Wings face the start.
        # Any route crossing the barrier must be at least 2*hypot(2,3.55) long.
        family = 'trap'
        radii[:5] = 1.2
        centers = [[0., 0.], [0., 2.35], [0., -2.35], [-1.3, 2.35], [-1.3, -2.35]]
        route = [[-2., 0.], [-3.3, 0.], [-3.3, sign*4.2], [2., sign*4.2], [2., 0.]]
    elif requested == 'gate' or (requested is None and rng.random() < .5):
        # An offset gate. Higher counts reduce the free width above the safety margin.
        family = 'gate'
        gap = margin + max(.12, .58 - .05*count)
        centers = [[0., offset + side*(gap + radius)] for side, radius in zip([-1, 1], radii)]
        route = [start, [-2., offset], [2., offset], goal]
    else:
        family = 'detour'
        centers = [[0., 0.], [0., -sign * (radii[0]+radii[1]+margin)]]
        height = sign * (radii[0]+margin+rng.uniform(.25, .65))
        route = [start, [-2., height], [2., height], goal]
    route = np.asarray(route)
    origins, segments = route[:-1], np.diff(route, axis=0)
    for radius in radii[len(centers):]:
        candidates = rng.uniform(-4.8, 4.8, (64, 2))
        offsets = candidates[:, None] - origins
        fractions = np.clip((offsets*segments).sum(2)/(segments**2).sum(1), 0, 1)
        distances = np.linalg.norm(offsets - fractions[..., None]*segments, axis=2)
        valid = candidates[distances.min(1) > radius+margin+.08]
        if not len(valid):
            raise RuntimeError("Could not place obstacle along structured route")
        centers.append(valid[0])
    rotation = np.eye(2)
    if config.randomize_start_goal:
        angle = rng.integers(4)*np.pi/2 if family == "trap" else rng.uniform(-np.pi, np.pi)
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    return family, route @ rotation, np.asarray(centers) @ rotation, radii


def has_clear_route(start, goal, centers, radii, config):
    """Sufficient test using one bend. May reject feasible multi-bend random layouts."""
    bound = config.world_size / 2 - config.min_safety_distance - .01
    grid = np.linspace(-bound, bound, 7)
    bends = np.vstack([goal, np.array(np.meshgrid(grid, grid)).reshape(2, -1).T])
    clear = np.ones(len(bends), dtype=bool)
    for origin in (start, goal):
        vectors = bends-origin
        offsets = centers-origin
        lengths = np.maximum((vectors**2).sum(1), 1e-12)
        t = np.clip((vectors @ offsets.T)/lengths[:, None], 0, 1)
        residual = offsets - t[:,:,None]*vectors[:,None,:]
        clear &= ((residual**2).sum(2) > (radii+config.min_safety_distance)**2).all(1)
    return clear.any()


def clear_segments(a, b, centers, radii, margin):
    """Check the entire line segment against each inflated disc."""
    v = b - a
    delta = centers - a[:, None]
    t = np.sum(delta*v[:, None], axis=-1) / np.maximum((v*v).sum(1)[:, None], 1e-12)
    residual = delta - np.clip(t, 0, 1)[..., None]*v[:, None]
    return ((residual**2).sum(-1) > (radii + margin)**2).all(1)


def feasible_route(start, goal, centers, radii, config):
    """Certify a polyline, including multi-turn routes. Failure is inconclusive."""
    if config.space_dim != 2:
        raise ValueError("Route certification requires 2D")
    if has_clear_route(start, goal, centers, radii, config):
        return True
    from scipy.spatial import cKDTree
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import breadth_first_order

    bound = config.world_size/2 - config.min_safety_distance - .01
    axis = np.linspace(-bound, bound, 25)
    grid = np.array(np.meshgrid(axis, axis)).reshape(2, -1).T
    margin = config.min_safety_distance
    free = (((grid[:, None] - centers)**2).sum(-1) > (radii + margin)**2).all(1)
    points = np.vstack([start, goal, grid[free]])
    edges = cKDTree(points).query_pairs(1.5*(axis[1]-axis[0]), output_type="ndarray")
    # Connect off-grid endpoints to all visible nodes.
    nodes = np.arange(2, len(points))
    i, j = np.vstack([edges, np.stack([nodes*0, nodes], 1),
                      np.stack([nodes*0+1, nodes], 1)]).T
    ok = clear_segments(points[i], points[j], centers, radii, margin)
    graph = csr_matrix((np.ones(ok.sum()), (i[ok], j[ok])), shape=(len(points),)*2)
    return 1 in breadth_first_order(graph, 0, directed=False, return_predecessors=False)
