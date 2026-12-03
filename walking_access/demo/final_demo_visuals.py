"""Light, fixed-camera demo graphics, driven exclusively by scene/planner data.

Pillow only; no simulator imports. Halos and walker are illustrative symbols.
"""
import json
import math
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from walking_access.demo.demo_visuals import _font
from walking_access.planning.accessibility import check_routes, object_rect, robot_rect
from walking_access.planning.placements import generate_destinations
from walking_access.planning.scene_adapter import moved_scene

SIZE = (1280, 720)
BG = '#f7f9fa'
INK = '#203441'
MUTED = '#647781'
TEAL = '#268b82'
CORAL = '#d96959'
BLUE = '#427eb4'
PROTECTED_BLUE = '#96bedb'
FONT = lru_cache(None)(_font)
TIMELINE = [('title',2),('room',6),('grid',7),('plan_1',6.5),('plan_2',6.5),
            ('robot_1',11),('after_1',3),('robot_2',12),('walker',6)]

def dashed_path(draw, points, color=PROTECTED_BLUE, width=3, dash=10, gap=7):
    """Keep dash phase continuous across the actual A* cell-center polyline."""
    distance = 0.
    for a, b in zip(points, points[1:]):
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        length = np.linalg.norm(b-a)
        offset = 0.
        while offset < length-1e-8:
            phase = distance % (dash+gap)
            visible = phase < dash
            step = min(length-offset, (dash if visible else dash+gap)-phase)
            if step < 1e-8:
                distance += 1e-7
                continue
            if visible:
                draw.line([tuple(a+(b-a)*offset/length),
                           tuple(a+(b-a)*(offset+step)/length)],fill=color,width=width)
            offset += step
            distance += step

class FinalVisuals:
    def __init__(self, scene, plan, parked_xy=(0.65, 0.55)):
        self.plan = plan
        self.states = [scene]
        self.candidates = []
        for a in plan['actions']:
            before = self.states[-1]
            choices = generate_destinations(before, a['object_id'])
            if not any(np.allclose(c['destination_xy_m'], a['destination_xy_m'], atol=1e-7, rtol=0) for c in choices):
                raise ValueError('Selected destination is not a generated valid placement')
            self.candidates.append(choices)
            self.states.append(moved_scene(before, a['object_id'], a['destination_xy_m']))
        # Retain original-scene checks. The user-requested bottom-left parked
        # pose is an explicit presentation assumption, not a measured rollout pose.
        self.planner_reports = [check_routes(s) for s in self.states]
        self.states = deepcopy(self.states)
        for state in self.states:
            state['robot']['root_xyz_m'][:2] = list(parked_xy)
        for i, action in enumerate(plan['actions']):
            choices = generate_destinations(self.states[i], action['object_id'])
            if not any(np.allclose(c['destination_xy_m'], action['destination_xy_m'],
                                   atol=1e-7, rtol=0) for c in choices):
                raise ValueError('Parked Fetch invalidates a selected destination')
        self.reports = [check_routes(s) for s in self.states]
        planner_status = [(r['routes']['requested']['accessible'],
                           r['routes']['protected']['accessible']) for r in self.planner_reports]
        status = [(r['routes']['requested']['accessible'],r['routes']['protected']['accessible']) for r in self.reports]
        if status != [(False,True),(False,True),(True,True)]:
            raise ValueError(f'Unexpected demonstration route states: {status}')
        if planner_status != status:
            raise ValueError('Bottom-left parked Fetch changes original planner route states')
        self.paths = []
        for s,r in zip(self.states,self.reports):
            paths = {}
            for key, route in r['routes'].items():
                cells = route['path']
                if cells:
                    assert all(not r['grid'][tuple(c)] for c in cells)
                paths[key] = [self.xy((s['bounds_xy_m'][0][0]+(x+.5)*s['grid_m'],
                                      s['bounds_xy_m'][0][1]+(y+.5)*s['grid_m'])) for y,x in (cells or [])]
            self.paths.append(paths)

    def xy(self,p):
        (x0,y0),(x1,y1)=self.states[0]['bounds_xy_m']
        scale=536/max(x1-x0,y1-y0)
        return (626+(p[0]-x0)*scale, 646-(p[1]-y0)*scale)

    def box(self, rect):
        x0,y0,x1,y1=rect
        a,b=self.xy((x0,y1)),self.xy((x1,y0))
        return (*a,*b)

    def text(self,d,pos,txt,size=24,color=INK,bold=False,anchor=None):
        d.text(pos,txt,font=FONT(size,bold),fill=color,anchor=anchor)

    def map(self,index,grid=0,active=None,progress=0,walker=None,large_cubes=False):
        s=self.states[index]; im=Image.new('RGB',SIZE,BG); d=ImageDraw.Draw(im)
        d.rectangle(self.box((0,0,4,4)),fill='#ffffff')
        if grid:
            mask=self.reports[index]['grid']
            arr=np.empty((*mask.shape,3),dtype=np.uint8)
            arr[:]=[251,252,252]; arr[mask]=[235,204,197]
            tile=Image.fromarray(arr[::-1]).resize((536,536),Image.Resampling.NEAREST)
            gd=ImageDraw.Draw(tile)
            for v in range(81):
                p=round(v*536/80)
                gd.line((p,0,p,536),fill='#e6e9e8',width=1)
                gd.line((0,p,536,p),fill='#e6e9e8',width=1)
            im.paste(Image.blend(Image.new('RGB',(536,536),'white'),tile,grid),(626,110))
        # Actual wall segments include the west door opening.
        for obj in s['fixed']:
            b=self.box(object_rect(obj))
            if obj['id']=='bed':
                d.rounded_rectangle(b,8,fill='#a9bec8')
                inset=(b[0]+7,b[1]+7,b[2]-7,b[3]-7)
                d.rounded_rectangle(inset,7,fill='#e9eff1')
                d.rectangle((b[0]+8,b[1]+8,b[0]+155,b[3]-8),fill='#cadce1')
                for py in (b[1]+27,b[3]-72):
                    d.rounded_rectangle((b[2]-62,py,b[2]-20,py+44),8,fill='white',outline='#c2d1d7')
                self.text(d,((b[0]+b[2])/2,(b[1]+b[3])/2),'Bed',22,MUTED,anchor='mm')
            else:
                d.rectangle(b,fill='#88999f')
        # Draw exactly the footprint used in occupancy and clearance checks.
        b=self.box(robot_rect(s))
        d.rounded_rectangle(b,8,fill='#dce5eb',outline='#829aa9',width=2)
        cx,cy=(b[0]+b[2])/2,(b[1]+b[3])/2
        self.text(d,(cx,cy-9),'Fetch',18,INK,True,'mm')
        self.text(d,(cx,cy+15),'parked',14,MUTED,anchor='mm')
        # Dashed blue constraint route, solid teal requested route when open.
        dashed_path(d,self.paths[index]['protected'])
        path=self.paths[index]['requested']
        if path:
            d.line(path,fill=TEAL,width=4,joint='curve')
        start=self.xy(s['routes']['requested']['start_xy_m']); goal=self.xy(s['routes']['requested']['goal_xy_m'])
        for p,col in [(start,TEAL if index==2 else CORAL),(goal,TEAL)]:
            d.ellipse((p[0]-5,p[1]-5,p[0]+5,p[1]+5),fill=col)
        self.text(d,(start[0]-26,start[1]-29),'Bedside',16,MUTED)
        self.text(d,(goal[0]-2,goal[1]-27),'Door',17,MUTED)
        # Route endpoint only when blocked: never invent an A* connection.
        for j,obj in enumerate(s['movable']):
            center=obj['center_m'][:2]; moving=active is not None and obj['id']==self.plan['actions'][active]['object_id']
            if moving:
                dest=self.plan['actions'][active]['destination_xy_m']
                a=np.array(self.xy(center)); b=np.array(self.xy(dest))
                d.ellipse((b[0]-9,b[1]-9,b[0]+9,b[1]+9),outline=BLUE,width=2)
                d.line([tuple(a),tuple(b)],fill=BLUE,width=3)
                unit=(b-a)/np.linalg.norm(b-a); normal=np.array([-unit[1],unit[0]])
                d.polygon([tuple(b),tuple(b-unit*10+normal*5),tuple(b-unit*10-normal*5)],fill=BLUE)
                center=np.array(center)*(1-progress)+np.array(dest)*progress
            p=self.xy(center)
            # True 4 cm footprint plus a separate unfilled identification halo.
            radius=12 if moving else 8
            d.ellipse((p[0]-radius,p[1]-radius,p[0]+radius,p[1]+radius),outline=BLUE if moving else CORAL,width=2)
            half=obj['size_m'][0]/2
            d.rectangle(self.box((center[0]-half,center[1]-half,center[0]+half,center[1]+half)),fill=CORAL)
            if large_cubes or moving or (index==0 and active is None):
                # Shared number anchor: enlarged cube callouts crossfade into
                # grid markers without shifting either the labels or leaders.
                offset=(44,2) if j==0 else (-57,-19)
                label=(p[0]+offset[0],p[1]+offset[1])
                d.line((p[0],p[1],label[0],label[1]),fill=MUTED,width=1)
                if large_cubes:
                    # Enlarged identification symbol, offset from the true footprint.
                    # Three shaded faces make it read as the recorded cube, not a dot.
                    x,y=label[0]+9,label[1]-1
                    d.ellipse((x-20,y+13,x+20,y+23),fill='#e2e7e9')
                    top='#efad91' if j==0 else '#e39b82'
                    d.polygon([(x,y-24),(x+19,y-14),(x,y-4),(x-19,y-14)],fill=top)
                    d.polygon([(x-19,y-14),(x,y-4),(x,y+20),(x-19,y+10)],fill='#d77559')
                    d.polygon([(x,y-4),(x+19,y-14),(x+19,y+10),(x,y+20)],fill='#a84e3e')
                    self.text(d,label,str(j+1),17,'white',True,'mm')
                else:
                    d.ellipse((label[0]-12,label[1]-12,label[0]+12,label[1]+12),fill=BG)
                    self.text(d,label,str(j+1),17,BLUE if moving else CORAL,True,'mm')
        if walker is not None:
            x,y,phase=walker
            d.ellipse((x-13,y-8,x+13,y+8),fill='#daeae6')
            swing=4*math.sin(phase)
            d.line((x,y-13,x-5-swing,y),fill=INK,width=3)
            d.line((x,y-13,x+5+swing,y),fill=INK,width=3)
            d.line((x,y-26,x,y-12),fill=TEAL,width=5)
            d.line((x,y-23,x-8,y-15+swing),fill=TEAL,width=3)
            d.line((x,y-23,x+8,y-15-swing),fill=TEAL,width=3)
            d.ellipse((x-4,y-36,x+4,y-28),fill=INK)
        return im

    def frame(self,shot,t=0):
        if shot=='title':
            im=Image.new('RGB',SIZE,BG); d=ImageDraw.Draw(im)
            d.line((64,192,152,192),fill=TEAL,width=5)
            self.text(d,(64,229),'Accessibility-Aware',52,bold=True)
            self.text(d,(64,293),'Rearrangement Planning',52,bold=True)
            self.text(d,(64,364),'for Independent Aging',46)
            self.text(d,(67,470),'Angelica Bain  ·  Caroline Xu',28)
            self.text(d,(67,517),'University of Virginia  |  Learning for Interactive Robots',22,MUTED)
            return im
        index=0; active=None; progress=0; grid=0; walker=None
        if shot=='grid': grid=min(1,t/1.0)
        if shot.startswith('plan_'):
            active=int(shot[-1])-1; index=active
            progress=max(0,min(1,(t-1.5)/2.6)); progress=progress*progress*(3-2*progress)
            if t>=4.5: index+=1; active=None
        if shot=='after_1':index=1
        if shot=='walker':
            index=2
            grid=max(0,1-t/1.5)
            path=self.paths[2]['requested']; u=max(0,min(1,(t-.5)/5))*(len(path)-1)
            k=min(int(u),len(path)-2); f=u-k
            p=np.array(path[k])*(1-f)+np.array(path[k+1])*f
            walker=(*p,t*12)
        large_cubes=shot=='room' or shot.startswith('plan_')
        im=self.map(index,grid,active,progress,walker,large_cubes); d=ImageDraw.Draw(im)
        labels={
            'room':('A clear path starts with a request','“Please clear the path','from my bed to the door.”','Two small cubes block the route.'),
            'grid':('Check walking clearance using a grid and A*','Small obstacles.','A blocked walking route.','0.70 m clearance · 0.05 m grid'),
            'plan_1':('Choose destinations that restore accessibility','Move 1','Clear the first obstacle.','Place cube 1 beside the south wall.'),
            'plan_2':('Choose destinations that restore accessibility','Move 2','Open the remaining gap.','Place cube 2 beside the south wall.'),
            'after_1':('After the first physical relocation','One cube moved.','One still blocks the route.','The second relocation is necessary.'),
            'walker':('Both walking routes are now accessible.','A clear route','from bedside to door.','Walker follows the verified A* path.')}
        heading,line1,line2,sub=labels[shot]
        self.text(d,(54,35),heading,30,bold=True)
        self.text(d,(55,83),'Users can also specify additional constraints.',18,MUTED)
        dashed_path(d,[(55,122),(91,122)],width=2)
        self.text(d,(104,111),'In this example: protect the dashed north path.',18,BLUE)
        self.text(d,(55,189),line1,31,bold=True)
        self.text(d,(55,235),line2,27)
        if not shot.startswith('plan_'):
            self.text(d,(55,303),sub,20,MUTED)
        status=self.reports[index]['routes']
        txt='OPEN' if status['requested']['accessible'] else 'STILL BLOCKED' if index==1 else 'BLOCKED'
        if shot.startswith('plan_'):
            # Context detail includes the bed edge, south wall and route endpoint.
            # Full-room camera stays fixed; this is explicitly magnified, not geometry.
            detail=im.crop((900,470,1176,661)).resize((360,249),Image.Resampling.LANCZOS)
            im.paste(detail,(55,345))
            self.text(d,(55,312),'MAGNIFIED · BEDSIDE CORRIDOR',14,MUTED,True)
            self.text(d,(55,606),'Bed to door: '+txt,24,TEAL if index==2 else CORAL,True)
        else:
            self.text(d,(55,412),'BED TO DOOR',16,MUTED,True)
            self.text(d,(55,443),txt,32,TEAL if index==2 else CORAL,True)
        return im

    def write_validation(self,out):
        data={'geometry':'predicted planner states; not measured execution poses',
              'map_scope':'fixed and movable objects plus assumed bottom-left parked Fetch',
              'display_robot':self.states[0]['robot'],
              'display_robot_pose_source':'user-requested illustrative parked pose, not measured',
              'planner_route_statuses':[{k:v['accessible'] for k,v in r['routes'].items()}
                                       for r in self.planner_reports],
              'actions':self.plan['actions'],'candidate_counts':[len(c) for c in self.candidates],
              'states':[{k:{'accessible':v['accessible'],'path':v['path']} for k,v in r['routes'].items()} for r in self.reports],
              'timeline':TIMELINE,'duration_s':sum(s for _,s in TIMELINE)}
        (Path(out)/'validation.json').write_text(json.dumps(data,indent=2))


def robot_frame(photo,number, *, embedded=True):
    # Exact camera rectangle of original 1280x720 source; discard burned-in captions.
    camera=photo.convert('RGB')
    if embedded:
        camera=camera.crop((286,75,994,605))
    camera=ImageOps.contain(camera,SIZE,Image.Resampling.LANCZOS)
    im=Image.new('RGB',SIZE,'#10181c')
    im.paste(camera,((SIZE[0]-camera.width)//2,(SIZE[1]-camera.height)//2))
    d=ImageDraw.Draw(im)
    text=f'Move {number}: Relocate {"first" if number==1 else "second"} obstacle'
    d.rounded_rectangle((184,22,790,67),8,fill=BG)
    d.text((200,31),text,font=FONT(24,True),fill=INK)
    return im


def contact_sheet(frames,labels,path):
    sheet=Image.new('RGB',(1280,270*math.ceil(len(frames)/3)),BG);d=ImageDraw.Draw(sheet)
    for i,(im,label) in enumerate(zip(frames,labels)):
        x=(i%3)*426; y=(i//3)*270
        sheet.paste(im.resize((420,236),Image.Resampling.LANCZOS),(x,y))
        d.text((x+10,y+242),label,font=FONT(16),fill=INK)
    sheet.save(path)
