"""Run on Caroline's JSON fixture files (or generate fixtures with room_env.py)."""
import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from accessibility import check_routes, object_rect, robot_rect, room_rect
from placements import generate_destinations
from planner import plan
from scene_adapter import load_scene, moved_scene


def plot_scene(scene, path, destinations=None):
    result = check_routes(scene)
    fig, ax = plt.subplots(figsize=(7,7))
    xmin,ymin,xmax,ymax = room_rect(scene)
    ax.imshow(result['grid'].astype(int), extent=[xmin,xmax,ymin,ymax],
              origin='lower', interpolation='nearest', cmap='Greys', alpha=0.37, vmin=0, vmax=1)
    for o in scene['fixed']+scene['movable']:
        x0,y0,x1,y1 = object_rect(o)
        ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fc='#999999' if o in scene['fixed'] else '#eaa63b',ec='black'))
    x0,y0,x1,y1 = robot_rect(scene)
    ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fc='#4686bd', alpha=0.6,ec='black'))
    if destinations:
        xy = np.array([c['destination_xy_m'] for c in destinations]); ax.scatter(xy[:,0],xy[:,1],s=8,c='#119955',alpha=0.5)
    for name,r in scene['routes'].items():
        ax.scatter(*r['start_xy_m'], marker='o',s=45, label=f'{name} start')
        ax.scatter(*r['goal_xy_m'], marker='x',s=45, label=f'{name} goal')
        path_cells = result['routes'][name]['path']
        if path_cells:
            x = [xmin+(ix+.5)*scene['grid_m'] for iy,ix in path_cells]
            y = [ymin+(iy+.5)*scene['grid_m'] for iy,ix in path_cells]
            ax.plot(x,y,lw=1.6,label=f'{name} A*')
    ax.set_xlim(xmin-0.15,xmax+0.15);ax.set_ylim(ymin-0.15,ymax+0.15)
    ax.set_aspect('equal');ax.set_xlabel('x (m)');ax.set_ylabel('y (m)');ax.legend(fontsize=7,loc='upper right')
    ax.set_title(f"{scene['layout']} | " + ', '.join(f"{k}: {v['accessible']}" for k,v in result['routes'].items()))
    fig.tight_layout();fig.savefig(path,dpi=160);plt.close(fig)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--scene',type=Path,required=True)
    parser.add_argument('--max-moves',type=int,choices=[0,1,2],default=2)
    parser.add_argument('--out',type=Path,default=Path('outputs/planner_pilot'))
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    scene=load_scene(args.scene)
    print('initial routes:', {k:v['accessible'] for k,v in check_routes(scene)['routes'].items()})
    candidates = [c for obj in scene['movable']
                  for c in generate_destinations(scene, obj['id'])]
    print('geometric candidates:', len(candidates))
    plot_scene(scene,args.out/'before.png')
    plot_scene(scene,args.out/'candidates.png',candidates)
    solution=plan(scene, max_moves=args.max_moves)
    print('bounded relocation plan:',json.dumps(solution,indent=2))
    (args.out/'plan.json').write_text(json.dumps(solution,indent=2))
    current = scene
    for i, action in enumerate(solution['actions'], start=1):
        current=moved_scene(current, action['object_id'], action['destination_xy_m'])
        plot_scene(current, args.out/f'after_move_{i}.png')
        print(f'after move {i}:',
              {k:v['accessible'] for k,v in check_routes(current)['routes'].items()})
    if solution['actions']:
        plot_scene(current, args.out/'after.png')
    print('files:',args.out.resolve())


if __name__=='__main__':main()
