"""Presentation graphics for record_full_demo.py.

The attractive top-down furniture is VISUAL ONLY: all obstacles, route checks,
and candidate positions still come from the unchanged simulator scene JSON.
No additional physical furniture or collision geometry is introduced here.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Arc, Circle
from PIL import Image, ImageDraw, ImageFont
import numpy as np

from walking_access.planning.accessibility import check_routes, object_rect, room_rect
from walking_access.planning.placements import generate_destinations
from walking_access.planning.scene_adapter import moved_scene

SIZE = (1280, 720)
BG = "#101d2b"
INK = "#f1f7fc"
MINT = "#89ded0"
MUTED = "#afc4d5"
RED = "#e46b59"
GREEN = "#279e91"


def _font(sz, bold=False):
    prop = matplotlib.font_manager.FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal")
    path = matplotlib.font_manager.findfont(prop)
    return ImageFont.truetype(path, sz)


def _wrapped(draw, text, font, width):
    lines = []
    for paragraph in text.split("\n"):
        line = ""
        for word in paragraph.split():
            proposed = (line + " " + word).strip()
            if draw.textbbox((0, 0), proposed, font=font)[2] <= width:
                line = proposed
            else:
                if line:
                    lines.append(line)
                line = word
        lines.append(line)
    return "\n".join(lines)


def _label(draw, pos, text, font, fill, maxwidth):
    draw.multiline_text(pos, _wrapped(draw, text, font, maxwidth), font=font,
                        fill=fill, spacing=10)


def _outline(draw, xy):
    draw.rounded_rectangle(xy, radius=20, fill="#192d40", outline="#355069", width=2)


def render_scene(scene, destination, *, mode="room", plan_result=None, walker_xy=None):
    """Render scene at exact world x/y positions; enrich bed appearance only."""
    destination = Path(destination)
    report = check_routes(scene)
    xmin, ymin, xmax, ymax = room_rect(scene)
    fig, ax = plt.subplots(figsize=(6.4, 6.4), dpi=135)
    fig.patch.set_facecolor("#f6f2eb")
    ax.set_facecolor("#e7dccc")
    ax.add_patch(Rectangle((xmin, ymin), xmax-xmin, ymax-ymin,
                           facecolor="#f5f0e7", edgecolor="none", zorder=0))
    # Floor lines are decorative and do not affect occupancy or physics.
    for yy in np.arange(ymin+.26, ymax, .32):
        ax.plot([xmin, xmax], [yy, yy], c="#e7ddcf", lw=.6, zorder=0.5)
    for j, xx in enumerate(np.arange(xmin+.2, xmax, .75)):
        ax.plot([xx, xx], [ymin, ymax], c="#eee5d9", lw=.35, zorder=0.5)

    if mode == "grid":
        ax.imshow(report["grid"].astype(float), origin="lower",
                  extent=(xmin, xmax, ymin, ymax), cmap="Greys", vmin=0, vmax=1,
                  interpolation="nearest", alpha=.37, zorder=1)
        # Subsample line drawing for legibility while retaining real grid data.
        for v in np.arange(xmin, xmax+.001, .20):
            ax.axvline(v, color="#5a6b77", alpha=.25, lw=.6, zorder=2)
        for v in np.arange(ymin, ymax+.001, .20):
            ax.axhline(v, color="#5a6b77", alpha=.25, lw=.6, zorder=2)

    # Furniture drawn with true footprints; details inside bed do not change its size.
    for obj in scene["fixed"]:
        x0, y0, x1, y1 = object_rect(obj)
        w, h = x1-x0, y1-y0
        if obj.get("color") == "wall" or "wall" in obj["id"]:
            ax.add_patch(Rectangle((x0, y0), w, h, facecolor="#777a7e",
                                   edgecolor="#5b6164", lw=.8, zorder=4))
        elif obj["id"].lower() == "bed" or obj.get("color") == "bed":
            ax.add_patch(FancyBboxPatch((x0, y0), w, h,
                         boxstyle="round,pad=0,rounding_size=0.05",
                         facecolor="#6686a3", edgecolor="#486884", lw=1.7, zorder=5))
            margin=.075
            ax.add_patch(FancyBboxPatch((x0+margin, y0+margin),
                         w-2*margin, h-2*margin,
                         boxstyle="round,pad=0,rounding_size=0.05",
                         facecolor="#e5f1f7", edgecolor="#b3d0df", lw=1.2, zorder=6))
            # Decorative blanket and pillow are inside the existing bed footprint.
            ax.add_patch(FancyBboxPatch((x0+margin, y0+margin),
                         (w-2*margin)*.55, h-2*margin,
                         boxstyle="round,pad=0,rounding_size=0.04",
                         facecolor="#a7cbda", edgecolor="#89b3c5", lw=.5, zorder=7))
            ax.add_patch(FancyBboxPatch((x1-.43, y1-.4), .32, .27,
                         boxstyle="round,pad=0,rounding_size=0.045",
                         facecolor="white", edgecolor="#b7cbd4", lw=1, zorder=8))
            ax.text((x0+x1)/2, (y0+y1)/2, "BED", c="#30536e",
                    fontsize=12, ha="center", weight="bold", zorder=9)
        else:
            ax.add_patch(Rectangle((x0,y0), w, h, facecolor="#c69a72",
                                   edgecolor="#876044", lw=1.3, zorder=5))

    # Door opening already exists in real wall geometry; graphic does not add collision.
    (gx, gy) = scene["routes"]["requested"]["goal_xy_m"]
    ax.plot([xmin-.03, xmin+.23], [gy,gy], c="#ba8d65", lw=2, zorder=11)
    ax.add_patch(Arc((xmin+.02, gy), .5, .5,
                     angle=0, theta1=290, theta2=25, color="#ba8d65", lw=2, zorder=11))
    ax.text(xmin+.1, gy+.19, "DOOR", c="#8b5b3b", fontsize=10, weight="bold", zorder=12)

    # Robot's footprint remains geometric placeholder, not a detailed 3D body.
    robot = scene.get("robot")
    if robot:
        rx, ry = robot["root_xyz_m"][:2]
        fw, fd = robot["footprint_size_m"]
        ax.add_patch(FancyBboxPatch((rx-fw/2,ry-fd/2),fw,fd,
                         boxstyle="round,pad=0,rounding_size=0.11",
                         facecolor="#89accf", edgecolor="#416c9a",
                         lw=1.4, zorder=6, alpha=.92))
        ax.add_patch(Circle((rx,ry+.12), .10, facecolor="#d8e8f3",
                            edgecolor="#416c9a", zorder=7))
        ax.text(rx,ry-.10,"FETCH",c="#244d75",fontsize=8.5,
                weight="bold",ha="center",va="center",zorder=8)

    # Objects remain drawn at their true physical dimensions (4 cm cubes here).
    # Do not draw overlapping leaders on the overview candidate panel: the
    # dedicated step-by-step zoom below identifies each action independently.
    for i, obj in enumerate(scene["movable"]):
        x0, y0, x1, y1 = object_rect(obj)
        col = "#d96048" if i % 2 == 0 else "#f2a23f"
        ax.add_patch(Rectangle((x0, y0), x1-x0, y1-y0,
                               facecolor=col, edgecolor="#6d3227", lw=.8, zorder=12))
        cx, cy = obj["center_m"][:2]
        ax.scatter([cx], [cy], s=50, c=col, edgecolors="white", linewidths=.9, zorder=13)
        if mode != "candidates":
            # The labels are intentionally outside the small cube footprints.
            offset_y = .27 if i % 2 == 0 else -.32
            ax.annotate(obj["id"], xy=(cx, cy), xytext=(cx-.38, cy+offset_y),
                        fontsize=8.5, weight="bold",
                        color="#a94030" if i % 2 == 0 else "#975c12",
                        arrowprops={"arrowstyle":"-", "color":"#888", "lw":.7},
                        zorder=16)

    # A* returns actual connected paths; dashed requested line is only goal intent.
    if mode in ("room","grid","after_1","final"):
        for name, route in scene["routes"].items():
            col = RED if name=="requested" else GREEN
            start=route["start_xy_m"]; goal=route["goal_xy_m"]
            path=report["routes"][name]["path"]
            if path:
                res=scene["grid_m"]
                coords=[(xmin+(ix+.5)*res, ymin+(iy+.5)*res) for iy,ix in path]
                ax.plot(*zip(*coords),c=col,lw=3.2,zorder=10,alpha=.95)
            # When blocked, only show endpoints. Never draw a fake A* path.
            ax.scatter([start[0]],[start[1]],c=col,s=65,zorder=18,
                       edgecolor="white",linewidth=1.2)
            ax.scatter([goal[0]],[goal[1]],c=col,s=75,marker="X",zorder=18,
                       edgecolor="white",linewidth=1.1)

    if mode == "candidates":
        samples = []
        for obj in scene["movable"]:
            samples.extend(generate_destinations(scene, obj["id"], .25))
        if samples:
            xy=np.asarray([c["destination_xy_m"] for c in samples])
            ax.scatter(xy[:,0],xy[:,1],s=40,c="#74b5b4",
                       edgecolors="white",linewidths=.6,alpha=.85,zorder=15)
        # The two selected actions are shown in separate enlarged panels in
        # candidate_card(). Plotting both arrows here makes 4 cm cubes appear
        # to overlap at slide scale even though the coordinates are valid.
    if walker_xy is not None:
        # A small presentation marker following the actual A* path; this does
        # not simulate a person or alter occupancy/robot states.
        wx, wy = walker_xy
        ax.add_patch(Circle((wx,wy), .085, facecolor="#f6dc7a",
                            edgecolor="#9c752d", lw=1.7, zorder=24))
        ax.add_patch(Circle((wx,wy+.012), .026, facecolor="#4c647d",
                            edgecolor="white", lw=.5, zorder=25))
        ax.plot([wx-.075,wx+.075],[wy-.08,wy-.08], color="#4c647d", lw=2.5, zorder=26)
        ax.plot([wx-.065,wx-.065],[wy-.08,wy-.035], color="#4c647d", lw=2.0, zorder=26)
        ax.plot([wx+.065,wx+.065],[wy-.08,wy-.035], color="#4c647d", lw=2.0, zorder=26)
    ax.set_xlim(xmin-.10,xmax+.10); ax.set_ylim(ymin-.10,ymax+.10)
    ax.set_aspect("equal")
    ax.set_xticks([]);ax.set_yticks([])
    for spine in ax.spines.values():spine.set_visible(False)
    fig.subplots_adjust(left=.035,right=.965,bottom=.035,top=.965)
    fig.savefig(destination,dpi=145,facecolor="#f6f2eb")
    plt.close(fig)
    return report



def _render_action_zoom(before, action, destination, index):
    """One move per panel, magnified to make nearby 4 cm cubes legible.

    All rectangle sizes, centers, and arrows come from the actual plan and
    scene data. Marker halos are presentation emphasis only.
    """
    after = moved_scene(before, action["object_id"], action["destination_xy_m"])
    objects = before["movable"]
    moved = next(o for o in objects if o["id"] == action["object_id"])
    source = moved["center_m"][:2]
    target = action["destination_xy_m"]
    xs = [o["center_m"][0] for o in objects] + [target[0]]
    ys = [o["center_m"][1] for o in objects] + [target[1]]
    xmin, xmax = min(xs)-.15, max(xs)+.15
    ymin, ymax = min(ys)-.15, max(ys)+.15
    # Preserve equal scale; add padding so leader-free points are distinct.
    span = max(xmax-xmin, ymax-ymin, .65)
    cx, cy = (xmin+xmax)/2, (ymin+ymax)/2
    fig,ax=plt.subplots(figsize=(5.0,3.0),dpi=140)
    fig.patch.set_facecolor('#f8fafb'); ax.set_facecolor('#f8fafb')
    ax.set_xlim(cx-span/2,cx+span/2)
    ax.set_ylim(cy-span/2,cy+span/2)
    ax.set_aspect('equal')
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values(): spine.set_visible(False)
    for j,obj in enumerate(objects):
        current = next(o for o in after['movable'] if o['id']==obj['id'])
        x0,y0,x1,y1=object_rect(current)
        col='#de735d' if j%2==0 else '#e6a63c'
        ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,
                               facecolor=col,edgecolor='#263746',lw=1.4,zorder=10))
        ax.scatter([current['center_m'][0]],[current['center_m'][1]],
                   s=115,c=col,edgecolor='white',lw=1.3,zorder=12)
        if current['id']!=action['object_id']:
            ax.text(current['center_m'][0]+.045,current['center_m'][1]+.02,
                    current['id'],fontsize=10,weight='bold',color='#485d72',zorder=13)
    # Ghost footprint of the active object at its START pose.
    halfx, halfy=moved['size_m'][0]/2,moved['size_m'][1]/2
    ax.add_patch(Rectangle((source[0]-halfx,source[1]-halfy),2*halfx,2*halfy,
                           fc='none',ec='#30435b',lw=1.4,ls='--',zorder=17))
    ax.scatter([source[0]],[source[1]],s=95,facecolor='white',
               edgecolor='#50647b',lw=1.5,zorder=17)
    ax.annotate('',xy=target,xytext=source,
                arrowprops={'arrowstyle':'-|>','lw':2.6,'color':'#286eae','shrinkA':11,'shrinkB':14},zorder=19)
    ax.scatter([target[0]],[target[1]],s=195,facecolor='none',
               edgecolor='#286eae',linewidths=2.2,zorder=20)
    ax.text(target[0]+.045,target[1]-.07,'destination',fontsize=10,
            color='#286eae',weight='bold',zorder=21)
    fig.tight_layout(pad=.2)
    fig.savefig(destination,facecolor='#f8fafb')
    plt.close(fig)
    return after


def _render_plan_state_map(scene, output, *, before=None, action=None):
    """Draw the *whole* room and true A* outcomes for one hypothetical state.

    Cube pins are screen-sized for visibility, but their positions, obstacle
    footprints, route search, and moved states are all read from scene data.
    """
    report = check_routes(scene)
    xmin, ymin, xmax, ymax = room_rect(scene)
    fig, ax = plt.subplots(figsize=(4.25, 4.25), dpi=130)
    fig.patch.set_facecolor('#f8f8f6')
    ax.set_facecolor('#f5f0e7')
    ax.add_patch(Rectangle((xmin, ymin), xmax-xmin, ymax-ymin,
                           facecolor='#f5f0e7', edgecolor='none', zorder=0))
    for obj in scene['fixed']:
        x0,y0,x1,y1 = object_rect(obj)
        w,h=x1-x0,y1-y0
        if obj.get('color') == 'wall' or 'wall' in obj['id']:
            ax.add_patch(Rectangle((x0,y0),w,h,facecolor='#737b82',edgecolor='#626c72',zorder=2))
        elif obj['id'].lower() == 'bed' or obj.get('color') == 'bed':
            ax.add_patch(FancyBboxPatch((x0,y0),w,h,boxstyle='round,pad=0,rounding_size=.055',
                                        facecolor='#82a9c9',edgecolor='#426b8b',lw=1.3,zorder=3))
            ax.add_patch(FancyBboxPatch((x0+.08,y0+.08),w-.16,h-.16,
                                        boxstyle='round,pad=0,rounding_size=.05',
                                        facecolor='#e9f3f8',edgecolor='#b7cfdb',lw=1.2,zorder=4))
            ax.add_patch(FancyBboxPatch((x0+.09,y0+.08),(w-.18)*.52,h-.16,
                                        boxstyle='round,pad=0,rounding_size=.04',
                                        facecolor='#b1d2e0',edgecolor='none',zorder=5))
            ax.add_patch(FancyBboxPatch((x1-.46,y1-.37),.35,.26,
                                        boxstyle='round,pad=0,rounding_size=.04',
                                        facecolor='white',edgecolor='#c1d1d9',zorder=6))
            ax.text((x0+x1)/2,(y0+y1)/2,'BED',ha='center',va='center',
                    fontsize=10,color='#315c79',weight='bold',zorder=7)
        else:
            ax.add_patch(Rectangle((x0,y0),w,h,facecolor='#b5a18d',edgecolor='#826b58',zorder=3))
    # Door's existing aperture only, not added physical geometry.
    ax.plot([xmin-.01,xmin+.20],[2.,2.],color='#b6814c',lw=1.7,zorder=8)
    ax.add_patch(Arc((xmin+.02,2.),.45,.45,theta1=295,theta2=35,
                     color='#b6814c',lw=1.6,zorder=8))
    ax.text(xmin+.10,2.30,'Door',color='#8d603a',fontsize=9,zorder=8)
    if 'robot' in scene:
        robot=scene['robot']
        rx,ry=robot['root_xyz_m'][:2]
        fw,fh=robot['footprint_size_m']
        ax.add_patch(FancyBboxPatch((rx-fw/2,ry-fh/2),fw,fh,
                     boxstyle='round,pad=0,rounding_size=.13',
                     facecolor='#96b9d8',edgecolor='#5079a1',lw=1.2,zorder=6))
        ax.text(rx,ry,'Fetch',ha='center',va='center',fontsize=8,
                weight='bold',color='#315c79',zorder=7)
    # Requested route (coral) and protected route (teal) use actual A* paths.
    for name,route in scene['routes'].items():
        col='#d45f4e' if name=='requested' else '#2b9d8b'
        path=report['routes'][name]['path']
        start=route['start_xy_m']; goal=route['goal_xy_m']
        if path:
            points=[(xmin+(ix+.5)*scene['grid_m'],ymin+(iy+.5)*scene['grid_m']) for iy,ix in path]
            ax.plot(*zip(*points),color=col,lw=2.4,zorder=10,alpha=.96)
        # A blocked route has no A* path; do not connect its endpoints.
        ax.scatter([start[0]],[start[1]],s=32,color=col,edgecolors='white',lw=.8,zorder=11)
        ax.scatter([goal[0]],[goal[1]],s=42,color=col,marker='X',edgecolors='white',lw=.8,zorder=11)
    # Tiny real 4cm cube footprints are still drawn. Screen-sized pins are
    # simply symbolic markers of each real object center, not obstacle sizes.
    cols=('#d46048','#e3a13f')
    for i,obj in enumerate(scene['movable']):
        x0,y0,x1,y1=object_rect(obj)
        cx,cy=obj['center_m'][:2]
        ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,
                     facecolor=cols[i%2],edgecolor='#5b3b30',lw=.7,zorder=14))
        ax.scatter([cx],[cy],s=26,c=cols[i%2],edgecolors='white',lw=.7,zorder=15)
    if before is not None and action is not None:
        moving = next(o for o in before['movable'] if o['id'] == action['object_id'])
        start = moving['center_m'][:2]
        target = action['destination_xy_m']
        # Only one movement arrow per panel. The old start position is an
        # empty ring, and the final colored pin is its destination.
        ax.annotate('',xy=target,xytext=start,
                    arrowprops={'arrowstyle':'-|>','color':'white','lw':5.0,
                                'mutation_scale':17,'shrinkA':5,'shrinkB':6},zorder=16)
        ax.annotate('',xy=target,xytext=start,
                    arrowprops={'arrowstyle':'-|>','color':'#205aaf','lw':2.8,
                                'mutation_scale':15,'shrinkA':5,'shrinkB':6},zorder=17)
        ax.scatter([start[0]],[start[1]],s=53,facecolors='white',
                   edgecolors='#205aaf',linewidths=1.5,zorder=18)
    ax.set_xlim(xmin-.10,xmax+.10)
    ax.set_ylim(ymin-.10,ymax+.10)
    ax.set_aspect('equal')
    ax.set_xticks([]);ax.set_yticks([])
    for spine in ax.spines.values():spine.set_visible(False)
    fig.subplots_adjust(left=.02,right=.98,top=.98,bottom=.02)
    fig.savefig(output,facecolor='#f8f8f6',dpi=130)
    plt.close(fig)
    return report


def candidate_card(scene, plan_result, out):
    """Explain *why* the two relocations work, not isolated tiny cube closeups.

    Three full-room snapshots show the actual route status before, between,
    and after the proposed actions. The walker/video final-state handling is
    unchanged and remains in record_full_demo.py.
    """
    actions=plan_result.get('actions',[])
    if len(actions)!=2:
        raise ValueError('This demo expects exactly two actions')
    out=Path(out)
    snapshots=[scene]
    for action in actions:
        snapshots.append(moved_scene(snapshots[-1],action['object_id'],action['destination_xy_m']))
    reports=[]
    for i,state in enumerate(snapshots):
        reports.append(_render_plan_state_map(
            state, out/f'step4_room_{i}.png',
            before=snapshots[i-1] if i else None,
            action=actions[i-1] if i else None))

    # Keep supplemental close-up files for users who want exact coordinates,
    # but do not show them in the main demo: the two closeups lacked context.
    for i,action in enumerate(actions):
        _render_action_zoom(snapshots[i],action,out/f'zoom_relocation_{i+1}.png',i+1)

    image=Image.new('RGB',SIZE,BG)
    d=ImageDraw.Draw(image)
    d.text((38,23),'5  Why the planner needs two moves',font=_font(35,True),fill=INK)
    d.text((38,79),'One move is not enough. A* rechecks accessibility after each planned relocation.',
           font=_font(20),fill=MINT)
    columns=[36,447,858]
    titles=['Initial room',f'After move 1: {actions[0]["object_id"]}',
            f'After move 2: {actions[1]["object_id"]}']
    descriptions=['Two cubes obstruct the route',
                  'One cube moved; route still blocked',
                  'Both cubes moved; route is clear']
    for i,(x,title,desc) in enumerate(zip(columns,titles,descriptions)):
        width=386
        _outline(d,(x,144,x+width,628))
        d.text((x+19,168),title,font=_font(24,True),fill=INK)
        # Keep the actual states prominent, not an unexplained closeup.
        with Image.open(out/f'step4_room_{i}.png') as plot:
            picture=plot.convert('RGB')
            picture.thumbnail((344,322),Image.Resampling.LANCZOS)
            image.paste(picture,(x+(width-picture.width)//2,226))
        r=reports[i]['routes']
        requested=r['requested']['accessible']
        protected=all(v['accessible'] for k,v in r.items() if k!='requested')
        d.text((x+18,554),'Requested:',font=_font(19),fill=MUTED)
        d.text((x+151,554),'OPEN' if requested else 'BLOCKED',
               font=_font(19,True),fill=MINT if requested else '#ffb18e')
        d.text((x+18,590),'Protected:',font=_font(19),fill=MUTED)
        d.text((x+151,590),'OPEN' if protected else 'BLOCKED',
               font=_font(19,True),fill=MINT if protected else '#ffb18e')
    # Inter-card arrows stand for the distinct, sequential object moves.
    for x in (431,842):
        d.line((x,402,x+12,402),fill=MINT,width=4)
        d.polygon([(x+14,402),(x+4,395),(x+4,409)],fill=MINT)
    dist=[]
    for i,action in enumerate(actions):
        obj=next(o for o in snapshots[i]['movable'] if o['id']==action['object_id'])
        dist.append(math.dist(obj['center_m'][:2],action['destination_xy_m']))
    d.text((640,655),f'Two planned moves  •  {sum(dist):.2f} m total object displacement',
           font=_font(22,True),fill=MINT,anchor='mm')
    d.text((640,686),'Blue arrow marks the moved cube  •  cube markers enlarged for readability.',
           font=_font(16),fill=MUTED,anchor='mm')
    return image


def create_walker_frames(final_scene,out,frame_count=16):
    """Fallback animation: a marker traverses the final actual A* path.

    This is an illustration of walkability, not a simulation of an embodied
    human. Prefer Caroline's walker video when it is available.
    """
    out=Path(out)
    report=check_routes(final_scene)
    cells=report['routes']['requested']['path']
    if not cells:
        raise ValueError('Cannot animate walker: requested A* route is not accessible')
    (xmin,ymin),(xmax,ymax)=final_scene['bounds_xy_m']
    resolution=final_scene['grid_m']
    positions=[(xmin+(ix+.5)*resolution,ymin+(iy+.5)*resolution) for iy,ix in cells]
    frames=[]
    for i in range(frame_count):
        pos=positions[round(i*(len(positions)-1)/max(1,frame_count-1))]
        image_path=out/f'walker_scene_{i:03d}.png'
        render_scene(final_scene,image_path,mode='final',walker_xy=pos)
        card=map_card(image_path,'Walker illustration: walking route open',
            'Illustrative marker following the A* path in the planned final state',
            [('Requested route','A* finds a path in the predicted final arrangement.'),
             ('Protected route','Stays open after each planned relocation.')])
        path=out/f'walker_frame_{i:03d}.jpg'
        card.save(path,quality=89,subsampling=0)
        frames.append((path,'illustrative A* walking-path animation'))
    return frames


def title_card():
    im=Image.new("RGB", SIZE, BG)
    d=ImageDraw.Draw(im)
    d.text((640,260),"Clearing Walking Routes with Fetch",
           font=_font(51,True),anchor="mm",fill=INK)
    d.text((640,348),"Accessibility-aware rearrangement planning",
           font=_font(32),anchor="mm",fill=MINT)
    d.text((640,442),"Caroline Xu  •  Angelica Bain  |  UVA",
           font=_font(25),anchor="mm",fill=MUTED)
    return im


def language_card(instruction, goal, backend):
    """Show the actual named-route interpretation without distractor coordinates."""
    im=Image.new("RGB", SIZE, BG)
    d=ImageDraw.Draw(im)
    d.text((40,28),"2  Understand the request",font=_font(37,True),fill=INK)
    d.text((40,88),"Rule-based route matching (optional LLM interface)",
           font=_font(22),fill=MINT)
    _outline(d,(40,172,500,573))
    d.text((70,208),"User says",font=_font(25,True),fill=MINT)
    _label(d,(70,278),f'“{instruction}”',_font(31,True),INK,405)
    d.line((520,376,566,376),fill=MINT,width=5)
    d.polygon([(571,376),(550,364),(550,388)],fill=MINT)
    _outline(d,(590,172,1240,573))
    d.text((622,210),"Validated planning goal",font=_font(26,True),fill=MINT)
    d.text((622,294),"Clear:",font=_font(23),fill=MUTED)
    _label(d,(740,291),goal['requested_route_id'].replace('_',' '),_font(26,True),INK,452)
    d.text((622,409),"Preserve:",font=_font(23),fill=MUTED)
    protected=", ".join(goal['protected_route_ids']).replace('_',' ')
    _label(d,(755,406),protected,_font(25,True),INK,439)
    d.text((48,638),"Route endpoints and clearance come from the scene, not from invented LLM coordinates.",
           font=_font(21),fill=MUTED)
    return im


def sampling_card(scene, out):
    """Distinguish actual candidate generation from the later chosen action sequence."""
    generated = {o['id']: generate_destinations(scene,o['id'],.25) for o in scene['movable']}
    image=Image.new('RGB',SIZE,BG); d=ImageDraw.Draw(image)
    d.text((38,24),'4  Generate and validate destinations',font=_font(36,True),fill=INK)
    d.text((38,84),'Sample positions every 0.25 m within allowed regions; reject geometric collisions',
           font=_font(20),fill=MINT)
    map_file=out/'candidates.png'
    with Image.open(map_file) as pic:
        pic=pic.convert('RGB')
        pic.thumbnail((690,516),Image.Resampling.LANCZOS)
        image.paste(pic,(30+(690-pic.width)//2,158+(516-pic.height)//2))
    _outline(d,(757,160,1239,675))
    d.text((787,193),'This demo scene',font=_font(26,True),fill=INK)
    count1=len(generated.get('cube',[])); count2=len(generated.get('cube2',[]))
    d.text((789,267),f'{count1} valid destination for cube',font=_font(23,True),fill=MINT)
    d.text((789,323),f'{count2} valid destination for cube2',font=_font(23,True),fill=MINT)
    d.line((787,388,1203,388),fill='#3a5265',width=2)
    d.text((789,417),'Checks before selection:',font=_font(24,True),fill=INK)
    d.text((789,480),'• Inside placement regions',font=_font(21),fill=INK)
    d.text((789,527),'• No overlap with furniture',font=_font(21),fill=INK)
    d.text((789,574),'• Route checks follow sampling',font=_font(21),fill=INK)
    d.text((38,684),'Dots represent the actual sampled destinations in this constrained scene.',
           font=_font(18),fill=MUTED)
    return image


def map_card(picture, heading, subheading, notes):
    """Use room graphic on left, large readable explanation on right."""
    im=Image.new("RGB", SIZE, BG)
    d=ImageDraw.Draw(im)
    d.text((36,21),heading,font=_font(36,True),fill=INK)
    d.text((38,82),subheading,font=_font(21),fill=MINT)
    thumb=Image.open(picture).convert("RGB")
    thumb.thumbnail((690,535),Image.Resampling.LANCZOS)
    im.paste(thumb,(30+(695-thumb.width)//2,155+(535-thumb.height)//2))
    _outline(d,(758,162,1237,675))
    yy=194
    for header,desc in notes:
        d.text((789,yy),header,font=_font(22,True),fill=MINT)
        yy+=39
        msg=_wrapped(d,desc,_font(21),410)
        d.multiline_text((789,yy),msg,font=_font(21),fill=INK,spacing=8)
        yy+=40+30*(msg.count('\n')+1)
    return im


def methods_card():
    im=Image.new('RGB',SIZE,BG); d=ImageDraw.Draw(im)
    d.text((40,28),'6  Compare two planning methods',font=_font(37,True),fill=INK)
    d.text((40,91),'Same placement candidates, walking constraints, and cost objective',
           font=_font(22),fill=MINT)
    _outline(d,(46,177,620,559))
    _outline(d,(658,177,1234,559))
    d.text((73,219),'Accessibility-only',font=_font(29,True),fill=INK)
    d.text((73,293),'Clearance-aware A*',font=_font(25),fill=MINT)
    d.text((73,349),'Assumes moves can be executed',font=_font(21),fill=INK)
    d.text((685,219),'Execution-aware',font=_font(29,True),fill=INK)
    d.text((685,293),'Same search + Fetch feasibility',font=_font(25),fill=MINT)
    d.text((685,349),'Rejects failing execution attempts',font=_font(21),fill=INK)
    d.text((640,623),'The next footage shows one geometrically selected plan executed by Fetch.',
           font=_font(21),fill=MUTED,anchor='mm')
    return im


def motion_card(picture, heading, stage, *, crop_embedded=False):
    """Show robot footage at a useful scale, without doubled old/new titles.

    Old 55s video already has a heading and black margins. The visible 3D
    camera view is approximately x=286:994,y=75:605 of its 1280x720 frame.
    When using fresh env.render() footage, preserve the whole camera image.
    """
    canvas=Image.new('RGB',SIZE,BG)
    d=ImageDraw.Draw(canvas)
    d.text((40,24),heading,font=_font(37,True),fill=INK)
    im=picture.convert('RGB')
    if crop_embedded and im.size==(1280,720):
        im=im.crop((286,75,994,605))
    im.thumbnail((1020,560),Image.Resampling.LANCZOS)
    canvas.paste(im,((1280-im.width)//2,83+(555-im.height)//2))
    label='ManiSkill Fetch rollout  •  time-compressed'
    if not crop_embedded and stage not in ('reused recording','start','end'):
        label+=f'  •  {stage}'
    d.text((640,678),label,font=_font(20),anchor='mm',fill=MINT)
    return canvas


def create_storyboard(scene, goal, plan_result, out, *, instruction, backend,
                      observed=None, input_label="predicted"):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    snapshots=[copy.deepcopy(scene)]
    if observed is not None:
        if len(observed)!=len(plan_result["actions"]):
            raise ValueError("Observed states must correspond one-to-one with actions")
        snapshots += [copy.deepcopy(s) for s in observed]
    else:
        current=scene
        for a in plan_result["actions"]:
            current=moved_scene(current,a["object_id"],a["destination_xy_m"])
            snapshots.append(current)

    reports=[]
    for i,s in enumerate(snapshots):
        mode="room" if i==0 else "after_1" if i==1 else "final"
        reports.append(render_scene(s,out/f"room_state_{i}.png",mode=mode))
    render_scene(scene,out/"grid_astar.png",mode="grid")
    render_scene(scene,out/"candidates.png",mode="candidates",plan_result=plan_result)

    cards={
        "title":title_card(),
        "language":language_card(instruction,goal,backend),
        "room":map_card(out/"room_state_0.png","1  The task: clear a walking route",
              "Two cubes obstruct the requested route; another route must stay open",
              [("Requested route","Blocked initially; must be open at the end."),
               ("Protected route","Must remain open after every relocation.")]),
        "grid":map_card(out/"grid_astar.png","3  Clearance-aware occupancy grid + A*",
              f"Grid: {scene['grid_m']:.2f} m  |  Walking width: {scene['walking_width_m']:.2f} m",
              [("Inflate obstacles",f"By {scene['walking_width_m']/2:.2f} m around furniture and walls."),
               ("A* connectivity","Checks requested and protected routes separately.")]),
        "sampling":sampling_card(scene,out),
        "candidates":candidate_card(scene,plan_result,out),
        "methods":methods_card(),
    }
    for i,report in enumerate(reports[1:],1):
        req = report["routes"]["requested"]["accessible"]
        pro = all(v["accessible"] for k,v in report["routes"].items() if k!="requested")
        final = (i == len(reports)-1)
        prefix="Measured" if observed is not None else "Predicted"
        cards[f"after_{i}"]=map_card(out/f"room_state_{i}.png",
                  ("Final state" if final else f"After move {i}") + f"  •  {prefix.lower()} geometry",
                  f"Requested: {'OPEN' if req else 'BLOCKED'}   |   Protected: {'OPEN' if pro else 'BLOCKED'}",
                  [("Requested walking route", "Clear at end" if req else "Still blocked; another move needed."),
                   ("Protected walking routes","Remain accessible" if pro else "Accessibility violation")])
    for name,image in cards.items():
        image.save(out/f"card_{name}.png")
    return {"cards":cards,"reports":reports,"final_scene":snapshots[-1]}


# Simplified course-demo cards (intentionally separate from the detailed storyboard).
def compact_map_card(picture, headline, subhead, *, requested, protected,
                     evidence="predicted geometry"):
    """One task message, one full-room visual, and two large route-status labels.

    'predicted geometry' explicitly means no observed simulator state was loaded.
    This graphic does not change any robot or scene geometry.
    """
    card = Image.new("RGB", SIZE, BG)
    draw = ImageDraw.Draw(card)
    draw.text((45, 32), headline, font=_font(42, True), fill=INK)
    draw.text((46, 97), subhead, font=_font(24), fill=MINT)
    with Image.open(picture) as source:
        img = source.convert('RGB')
        img.thumbnail((760, 505), Image.Resampling.LANCZOS)
        card.paste(img, (32 + (760-img.width)//2, 146+(505-img.height)//2))
    _outline(draw, (832, 184, 1246, 590))
    draw.text((858, 218), 'WALKING ROUTES', font=_font(26, True), fill=INK)
    draw.text((858, 305), 'Bed to door', font=_font(24), fill=MUTED)
    draw.text((858, 347), 'OPEN' if requested else 'BLOCKED',
              font=_font(34, True), fill=MINT if requested else '#ffb69b')
    draw.text((858, 441), 'North-side route', font=_font(24), fill=MUTED)
    draw.text((858, 482), 'OPEN' if protected else 'BLOCKED',
              font=_font(34, True), fill=MINT if protected else '#ffb69b')
    draw.text((45, 674), 'Coral = requested route   •   Teal = protected route   |   ' + evidence,
              font=_font(17), fill=MUTED)
    return card


def compact_storyboard(scene, plan_result, out, *, observed=None):
    """Self-contained demo: task, grid, observed/predicted move outcomes.

    No NLP parsing flowcharts, sampled-candidate rankings, or method comparisons:
    those belong in the accompanying slide presentation.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    actions = plan_result['actions']
    snapshots = [copy.deepcopy(scene)]
    if observed is not None:
        if len(observed) != len(actions):
            raise ValueError('Observed states must match the number of actions')
        snapshots.extend(copy.deepcopy(state) for state in observed)
    else:
        current = scene
        for action in actions:
            current = moved_scene(current, action['object_id'], action['destination_xy_m'])
            snapshots.append(current)
    reports = []
    for i, state in enumerate(snapshots):
        report = render_scene(state, out / f'compact_room_state_{i}.png',
                              mode='room' if i == 0 else 'after_1' if i < len(actions) else 'final')
        reports.append(report)
    render_scene(scene, out / 'compact_grid_astar.png', mode='grid')
    evidence = 'measured object and robot poses' if observed is not None else 'planned object positions'

    def card(image, headline, subtitle, i):
        result = reports[i]['routes']
        return compact_map_card(out/image, headline, subtitle,
                                requested=result['requested']['accessible'],
                                protected=all(v['accessible'] for k,v in result.items() if k != 'requested'),
                                evidence=evidence)
    cards = {
        'title': title_card(),
        'room': card('compact_room_state_0.png', 'The task: clear a walking route',
                     'From the bed to the door — keep the north route open', 0),
        'grid': card('compact_grid_astar.png', 'Check accessibility with A*',
                     f"{scene['grid_m']:.2f} m occupancy grid  •  {scene['walking_width_m']:.2f} m walking width", 0),
        'after_1': card('compact_room_state_1.png', 'After move 1: still blocked',
                        'The second cube must also move', 1),
        'after_2': card('compact_room_state_2.png', 'After move 2: path restored',
                        'Both walking routes are now accessible', 2),
    }
    for key, im in cards.items():
        im.save(out / f'compact_{key}.png')
    return {'cards': cards, 'final_scene': snapshots[-1], 'reports': reports}


def compact_walker_frames(final_scene, out, frame_count=12):
    """Animated illustrated marker on the final A* path if original walker MP4 is absent."""
    report = check_routes(final_scene)
    cells = report['routes']['requested']['path']
    if not cells:
        raise ValueError('Walker animation requires an accessible requested route')
    (xmin,ymin),(xmax,ymax) = final_scene['bounds_xy_m']
    resolution = final_scene['grid_m']
    positions = [(xmin+(ix+.5)*resolution, ymin+(iy+.5)*resolution) for iy,ix in cells]
    frames=[]
    out=Path(out)
    for i in range(frame_count):
        xy=positions[round(i*(len(positions)-1)/max(1,frame_count-1))]
        plot=out / f'compact_walker_scene_{i:03d}.png'
        render_scene(final_scene, plot, mode='final', walker_xy=xy)
        image=compact_map_card(plot, 'The walking route is now clear',
                               'Illustrative walker following the final A* path',
                               requested=True, protected=True, evidence='walker illustration, not human simulation')
        path=out / f'compact_walker_{i:03d}.jpg'
        image.save(path, quality=90)
        frames.append((path, 'illustrative A* marker'))
    return frames
