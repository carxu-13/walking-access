"""Conservative 2D walking-clearance checker for the shared pilot JSON schema.

Grid cells whose area is closer than w/2 to fixed/movable footprints or
parked Fetch are blocked; four-connected A* cannot cut diagonal corners.
"""
import heapq
import math
import numpy as np
from walking_access.planning.scene_adapter import all_objects, validate_scene


def rect(center_xy, size_xy):
    x, y = center_xy
    w, h = size_xy
    return (x-w/2, y-h/2, x+w/2, y+h/2)


def object_rect(obj):
    return rect(obj['center_m'][:2], obj['size_m'][:2])


def robot_rect(scene):
    robot = scene['robot']
    return rect(robot['root_xyz_m'][:2], robot['footprint_size_m'])


def overlapping(a, b, eps=1e-9):
    return min(a[2], b[2])-max(a[0], b[0]) > eps and min(a[3], b[3])-max(a[1], b[1]) > eps


def room_rect(scene):
    (xmin, ymin), (xmax, ymax) = scene['bounds_xy_m']
    return xmin, ymin, xmax, ymax


def make_grid(scene, include_parked_robot=True):
    validate_scene(scene)
    xmin, ymin, xmax, ymax = room_rect(scene)
    res = scene['grid_m']
    nx, ny = math.ceil((xmax-xmin)/res), math.ceil((ymax-ymin)/res)
    x0 = xmin + np.arange(nx)*res
    y0 = ymin + np.arange(ny)*res
    x1, y1 = np.minimum(x0+res, xmax), np.minimum(y0+res, ymax)
    radius = scene['walking_width_m']/2
    blocked_x = (x0 < xmin+radius-1e-9) | (x1 > xmax-radius+1e-9)
    blocked_y = (y0 < ymin+radius-1e-9) | (y1 > ymax-radius+1e-9)
    blocked = blocked_y[:, None] | blocked_x[None, :]
    bounds = [object_rect(o) for o in all_objects(scene)]
    if include_parked_robot:
        bounds.append(robot_rect(scene))
    for a, b, c, d in bounds:
        dx = np.maximum(np.maximum(a-x1, x0-c), 0)
        dy = np.maximum(np.maximum(b-y1, y0-d), 0)
        blocked |= np.hypot(dy[:, None], dx[None, :]) <= radius+1e-9
    return blocked


def world_cell(scene, pt, grid):
    xmin, ymin, xmax, ymax = room_rect(scene)
    x, y = pt
    if not (xmin <= x < xmax and ymin <= y < ymax):
        return None
    res = scene['grid_m']
    iy, ix = math.floor((y-ymin)/res), math.floor((x-xmin)/res)
    return (iy, ix) if 0 <= iy < grid.shape[0] and 0 <= ix < grid.shape[1] else None


def astar(grid, start, goal):
    if start is None or goal is None or grid[start] or grid[goal]:
        return None
    h = lambda p: abs(p[0]-goal[0]) + abs(p[1]-goal[1])
    heap = [(h(start), 0, start)]
    distances = {start: 0}
    prev = {start: None}
    while heap:
        _, cost, current = heapq.heappop(heap)
        if cost != distances[current]:
            continue
        if current == goal:
            path = []
            while current is not None:
                path.append(current)
                current = prev[current]
            return path[::-1]
        y, x = current
        for nxt in ((y+1,x),(y-1,x),(y,x+1),(y,x-1)):
            if not (0 <= nxt[0] < grid.shape[0] and 0 <= nxt[1] < grid.shape[1]):
                continue
            if grid[nxt]:
                continue
            trial = cost + 1
            if trial < distances.get(nxt, math.inf):
                distances[nxt] = trial
                prev[nxt] = current
                heapq.heappush(heap, (trial+h(nxt), trial, nxt))
    return None


def check_routes(scene, include_parked_robot=True):
    grid = make_grid(scene, include_parked_robot=include_parked_robot)
    results = {}
    for name, route in scene['routes'].items():
        start = world_cell(scene, route['start_xy_m'], grid)
        goal = world_cell(scene, route['goal_xy_m'], grid)
        if start is None or goal is None or grid[start] or grid[goal]:
            results[name] = {'id': route['id'], 'accessible': False,
                             'reason': 'invalid_or_blocked_endpoint', 'path': None}
            continue
        path = astar(grid, start, goal)
        results[name] = {'id': route['id'], 'accessible': path is not None,
                         'reason': 'ok' if path is not None else 'disconnected', 'path': path}
    return {'grid': grid, 'routes': results}
