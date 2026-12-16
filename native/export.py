"""Build Yeoul's Cubism 4 runtime model from full-canvas rigging layers."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path
import subprocess

import numpy as np

from moc3.build import RigBuilder, ArtMeshSpec
from sidecars import HAIR, MID_HAIR, save_sidecars

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / 'Yeoul'
W, H, PPU = 1024, 1612, 1024
CX, CY = W/2, H/2
PIVOT, NECK = 535, 741
FACEX, FACEY = 215, 334
FACEW, FACEH = 625, 463
EYES = {'L': (417, 553), 'R': (626, 534)}
MOUTH = (533, 677)
FRONT = 'crown sideL sideR lockL lockR fringeL fringeC fringeR forelock curl pin'.split()
LAYERS = ('nape body shadow earL earR jaw cheeks blush browL browR whiteL whiteR irisL irisR '
          'lashL lashR blinkL blinkR nose mouth mouthOpen').split()+FRONT

# Standard Cubism ranges and neutral pose. L/R in the input art refers to
# screen space; in the rig it means the character's anatomical left/right.
PARAM = dict(
    AngleX=([-30, -22.5, -15, -7.5, 0, 7.5, 15, 22.5, 30], 0), AngleY=([-30, 0, 30], 0),
    AngleZ=([-30, 0, 30], 0),
    BodyAngleX=([-10, 0, 10], 0), BodyAngleZ=([-10, 0, 10], 0),
    Breath=([0, 1], 0),
    EyeLOpen=([0, .12, .16, .35, .65, 1, 1.2], 1),
    EyeROpen=([0, .12, .16, .35, .65, 1, 1.2], 1),
    EyeBallX=([-1, 0, 1], 0), EyeBallY=([-1, 0, 1], 0),
    BrowLY=([-1, 0, 1], 0), BrowRY=([-1, 0, 1], 0),
    BrowLAngle=([-1, 0, 1], 0), BrowRAngle=([-1, 0, 1], 0),
    MouthForm=([-1, -.45, 0, 1], 0), MouthOpenY=([0, .05, .14, .5, 1], 0),
    Cheek=([0, 1], 0),
    **{channel:([-1, 0, 1], 0) for channel,*_ in HAIR.values()},
    **{channel:([-1, 1], 0) for channel in MID_HAIR.values()},
    EarSwing=([-1, 0, 1], 0), EarTwitch=([-1, 0, 1], 0)
)
IDX = {k:i for i,k in enumerate(PARAM)}


def smooth(t):
    a = np.clip(t, 0, 1)
    return a*a*(3-2*a)


def points(x,y):
    return np.stack((x,y),axis=-1)


def local(x,y):
    """Coordinates relative to the head's rotation pivot, Y up."""
    return points((x-PIVOT)/PPU, (NECK-y)/PPU)


def warped(x,y):
    """UV coordinates within the face deformer, Y down."""
    return points((x-FACEX)/FACEW, (y-FACEY)/FACEH)


def arc(yaw):
    # The skull, ears and face orbit the same neck pivot before roll.
    return 10*np.sin(.55*yaw)


def shoulder(x, y, turn, tilt, breath, yaw=0):
    # Only the top of the neck follows the skull through part of its arc.
    s = smooth((H - y)/815)
    r = (x-PIVOT)/500
    rib = smooth((y-790)/165)*smooth((1520-y)/375)
    neck = smooth((881-y)/169)*smooth((208-np.abs(x-PIVOT))/90)
    dx = s*((turn*10+tilt*16)*(1-.62*r*r)+4*breath*r*rib-3*r*yaw*yaw)+neck*arc(yaw)*.78
    dy = s*(tilt*9*r+turn*6*r-breath*(1.65+4*r*r+3*rib))
    return points((x+dx-CX)/PPU,(CY-y-dy)/PPU)


def grid(x, y, w, h, cols, rows):
    xx, yy = np.meshgrid(np.linspace(x,x+w,cols+1),np.linspace(y,y+h,rows+1))
    return xx.ravel(),yy.ravel()


def axes(x,y):
    # The anatomical axes are slightly tilted in the original illustration.
    u,v=x-522,y-550
    return .9972*(u-.075*v),.9972*(v+.075*u)


def rotate_back(x,y,dx,dy):
    return x+.9972*(dx+.075*dy),y+.9972*(dy-.075*dx)


def profile(x,y,turn,nod):
    # Project a convex face. Native ParamAngleY is positive looking up.
    X,Y=axes(x,y)
    yaw,pitch=.55*turn,-.153*nod
    sy,cy,sp,cp=np.sin(yaw),np.cos(yaw),np.sin(pitch),np.cos(pitch)
    z=186-X*X/540-.00045*Y*Y
    dx=X*(cy-1)+(z*cp-Y*sp)*sy
    dy=Y*(cp-1)+z*sp
    return rotate_back(x+arc(turn),y,dx,dy)


def jaw(x,y,turn,nod,opening):
    # A narrower depth range keeps the distant cheek in silhouette.
    X,Y=axes(x,y)
    sy,sp,cp=np.sin(.55*turn),np.sin(-.153*nod),np.cos(.153*nod)
    s=smooth((Y-15)/210)
    z=155-36*s-.0016*X*X
    dx=(24+57*s)*sy/.523-X*.045*turn*turn-Y*sp*sy*.65
    dy=Y*(cp-1)+z*sp-3*s*turn*turn
    # Open only the lower contour. Apply exactly the same motion to its cast shadow.
    drop=8*opening*smooth((y-640)/135)
    return rotate_back(x+arc(turn),y,dx,dy+drop)


# Start and end of the free segment, depth offset and lateral travel.
# Units are source pixels, matching hair.js. The curl bends from below.
TIPS = {
    'nape':(574,790,0,8),
    'sideL':(310,683,-8,15), 'sideR':(321,664,-8,14),
    'lockL':(396,689,16,19), 'lockR':(414,673,16,18),
    'fringeL':(283,506,8,8), 'fringeC':(271,540,14,10), 'fringeR':(441,555,6,6),
    'forelock':(215,374,9,6), 'curl':(157,82,7,9)
}
assert TIPS.keys()==HAIR.keys()


def hair_layer(name,x,y,turn,nod,spring=0,mid=0):
    # Every root, including the pin and ear bases, sits on the same cap.
    u=x-522
    d=np.abs(u)
    sy,cy=np.sin(.55*turn),np.cos(.55*turn)
    sp,cp=np.sin(-.153*nod),np.cos(.153*nod)
    dome=1-smooth((d-5)/352)
    rise=.36+.64*smooth((y-118)/302)
    cap=1-smooth((y-232)/275)
    lateral=smooth((d-305)/125)
    front=210-188*smooth((d-5)/330)
    rounded=front+(177-108*smooth(d/364)-front)*cap
    z=.72*(218*dome*rise-17)+.28*rounded
    along=.72*.041*turn*turn*(1-smooth((d-220)/200))+.28*(1-cy)*(.46+.48*cap)*(1-.94*lateral)
    pin=np.exp(-(((x-710)/86)**2+((y-385)/111)**2))
    dx=z*sy-u*along+(x-710)*(.33*turn+.027*turn*turn)*pin
    dy=(y-550)*(cp-1)+z*sp-.06*dx-u/350*turn*(y-397)*.015
    if name=='nape':
        back=1-.45*smooth((d-120)/200)
        dx+=(-15*turn-dx)*back
        dy+=(-4*nod-dy)*back
    if name in TIPS:
        start,end,depth,travel=TIPS[name]
        t=(y-start)/(end-start)
        free=smooth(t)
        # Two overlapping bends share the old excursion budget at the tip.
        # Mid response is linear, so its two endpoint keys suffice.
        if name in MID_HAIR:
            bend=.46*smooth(t/.66)*mid+.54*smooth((t-.32)/.68)*spring
        else:
            bend=free*spring
        dx+=free*depth*sy+travel*bend
        dy+=free*depth*sp+travel*bend*(-.18 if name=='curl' else .11*u/300)
    return local(x+arc(turn)+dx,y+dy)


def ear(x,y,turn,nod,swing,twitch,sign):
    px, py = (290,275) if sign < 0 else (726,270)
    # Pin the inside edge to the skull. Reserve 10px of overlap under
    # the hair even when the tip leans outwards at full extension.
    root = smooth((sign*(px-x)+44)/126)
    overlap = root * smooth((237-y)/48)
    weight = smooth((py-y)/183)*(1-root)
    bend = (swing*.058 + twitch*sign*(.072 if sign<0 else .098))*weight
    c, s = np.cos(bend), np.sin(bend)
    xx = px+(x-px)*c-(y-py)*s
    yy = py+(y-py)*c+(x-px)*s
    # Share the skull motion exactly where each ear enters the hair.
    anchor = hair_layer('crown',x,y,turn,nod)
    retreat = sign*turn
    blade = smooth((py+12-y)/132)*(1-smooth((sign*(px-x)-25)/80))
    xx += blade*(3*turn-(x-px)*(.033*retreat+.015*turn*turn))-sign*overlap*10
    yy += blade*(9*retreat+4*turn*turn+10*nod)
    return anchor + points((xx-x)/PPU,(y-yy)/PPU)


@dataclass
class Mesh:
    verts: np.ndarray
    uvs: np.ndarray
    indices: np.ndarray

    @property
    def vertex_count(self):
        return len(self.verts)


def mesh_for(name, entry, size):
    cell = {'body':24, 'nape':16, 'jaw':14, 'shadow':14, 'cheeks':15,
            'pin':7, 'mouthOpen':5,
            'earL':13, 'earR':13, 'blush':20}.get(name, 12 if name in FRONT else 11)
    w,h = entry['w'],entry['h']
    nx,ny = max(3,(w+cell-1)//cell), max(2,(h+cell-1)//cell)
    x,y = grid(entry['x'],entry['y'],w,h,nx,ny)
    u = (entry['u']+x-entry['x'])/size
    v = 1-(entry['v']+y-entry['y'])/size
    # A complete triangular lattice keeps detached highlights visible.
    tris = []
    for row in range(ny):
        for col in range(nx):
            a = row*(nx+1)+col
            b = a+nx+1
            tris.extend((a,b,a+1, a+1,b,b+1))
    return Mesh(points(x,y),points(u,v),np.array(tris,np.uint16))


def channels(layer, mesh):
    x,y = mesh.verts.T
    sign = -1 if layer.endswith('L') else 1
    side = 'R' if sign<0 else 'L'
    eye = 'Eye'+side+'Open'
    if layer in FRONT or layer == 'nape':
        # The pin is entirely above the first flexible point of fringeR.
        spring = [HAIR[layer][0]] if layer in HAIR else []
        if layer in MID_HAIR:
            spring.append(MID_HAIR[layer])
        return (0,['AngleX','AngleY',*spring],
                lambda a,b,c=0,d=0:hair_layer(layer,x,y,a/30,b/30,c,d),None)
    if layer in ('jaw','shadow'):
        # The shadow turns with the chin but only appears on the neck.
        return (0,['AngleX','AngleY','MouthOpenY'],
                lambda a,b,c:local(*jaw(x,y,a/30,b/30,c)),None)
    if layer == 'cheeks':
        return (1,[],lambda:warped(x,y),None)
    if layer == 'body':
        # Extend the top of the neck behind the jaw. The turtleneck and
        # shoulder line stay fixed while the head looks up or sideways.
        extension = np.clip(y.min()-668,0,64)
        stretch = extension*smooth((810-y)/79)*smooth((134-np.abs(x-PIVOT))/38)
        return (-1, ['BodyAngleX','BodyAngleZ','Breath','AngleX'],
                lambda a,b,c,d: shoulder(x,y-stretch,a/10,b/10,c,d/30), None)
    if layer.startswith('ear'):
        return (0, ['AngleX','AngleY','EarSwing','EarTwitch'],
                lambda a,b,c,d: ear(x,y,a/30,b/30,c,d,sign), None)
    if layer.startswith('brow'):
        ex,_ = EYES[layer[-1]]
        # Respect the overhanging fringe.
        return (1,['Brow'+side+'Y','Brow'+side+'Angle'],
                lambda a,b: warped(x,y-np.clip(3.25*a+b*(x-ex)*sign*.053,-4,4)), None)
    if layer.startswith(('white','lash','blink','iris')):
        close = layer.startswith('blink')
        ex,ey = EYES[layer[-1]]
        def visible(opening,*_):
            # The closed arc takes over only at the end of the blink.
            t = float(smooth((opening-.12)/.04))
            return 1-t if close else t
        if layer.startswith('iris'):
            return (1,[eye,'EyeBallX','EyeBallY'],
                    lambda a,b,c: warped(x+12*b,y-6*c+1.6*(1-a)),visible)
        if close:
            return (1,[eye],lambda a:warped(x,y+1.5*a),visible)
        def eyelid(a):
            px = x-ex
            slope = -.104 if sign<0 else .075
            # Drive both lids towards the painted closed arc. Preserve the
            # thickness of the upper lash above the edge of the sclera.
            hinge = ey+2.5 + slope*px + .0039*px*px
            # Close the iris mask before switching lashes. Retain a small
            # nonzero aperture even on hidden meshes to avoid flat triangles.
            aperture=.025+.095*smooth((a-.12)/.04) if a<=.16 else .065+.935*a
            py = hinge + (y-hinge)*aperture
            if layer.startswith('lash'):
                rim = ey-22 + .008*np.minimum(px*px,56**2) + slope*px
                py += np.minimum(y-rim,0)*.42*max(0,1-a)
            return warped(x,py)
        return (1,[eye],eyelid,visible)
    if layer.startswith('mouth'):
        opened = layer=='mouthOpen'
        mx,my = MOUTH
        u = np.clip((x-mx)/45,-1.1,1.1)
        def lips(a,b,turn):
            # Independent corners and aperture. A frown stays broad when
            # closed, then the corners come together to form a rounded vowel.
            frown,smile=max(0,-b),max(0,b)
            purse=frown*frown*smooth(a/.5)
            dx=(x-mx)*(1+.105*smile-.105*frown-.05*a-.45*purse)
            dx*=1+.14*purse*(1-u*u)
            hinge=my-.072*dx
            height=y-(my-.072*(x-mx))
            dy=height*(.093+.907*a if opened else 1)
            if opened:
                dy+=purse*(.18*height-4-8*u*u*smooth(height/30))
            lip_y=hinge+dy+u*u*(11*frown+7*purse-6*smile)
            return warped(mx+dx+6*turn/30,lip_y)
        def opacity(a,b,turn):
            t = float(smooth((a-.05)/.09))
            return t if opened else 1-t
        return (1,['MouthOpenY','MouthForm','AngleX'],lips,opacity)
    if layer=='blush':
        return (1,['Cheek'],lambda a:warped(x,y),lambda a:a)
    if layer=='nose':
        # Extra relief is applied before the shared face projection.
        return (1,['AngleX','AngleY'],
                lambda a,b:warped(x+19*a/30,y-3*b/30),None)
    raise ValueError(layer)


def deformers(m):
    def binding(names):
        idx = len(m['binding_src.key_table_idx_off'])
        m['binding_src.key_table_idx_off'].append(len(m['key_table_idx_src.idx']))
        m['binding_src.key_table_idx_len'].append(len(names))
        m['key_table_idx_src.idx'].extend(IDX[name] for name in names)
        return idx
    def values(names):
        return [v[::-1] for v in product(*(PARAM[name][0] for name in reversed(names)))]

    spin = ['AngleZ','BodyAngleX','BodyAngleZ','Breath']
    tilt = ['AngleX','AngleY']
    rot,warp = binding(spin),binding(tilt)
    m.set_count('bindings',len(m['binding_src.key_table_idx_off']))
    m.set_count('key_table_idx',len(m['key_table_idx_src.idx']))
    m.set_count('deformers',2)
    m.set_count('rotations',1)
    m.set_count('warps',1)
    def group(section, **fields):
        for field,v in fields.items():
            m[section+'.'+field] = v
    group('deformer_src', id=['NeckPivot','FaceProjection'], binding_idx=[rot,warp],
          visible=[1,1],enable=[1,1],parent_part_idx=[-1,-1],
          parent_deformer_idx=[-1,0],type=[1,0],local_idx=[0,0])
    forms = values(spin)
    n = len(forms)
    m.set_count('rotation_keyforms',n)
    group('rotation_src',binding_idx=[rot],keyform_off=[0],key_len=[n],base_angle=[0])
    origins = [shoulder(PIVOT,NECK,a/10,b/10,c) for _,a,b,c in forms]
    group('rotation_key_src',opacity=[1]*n,angle=[-z*.24-b*.08 for z,_,b,_ in forms],
          origin_x=[p[0] for p in origins],origin_y=[p[1] for p in origins],
          scale=[1]*n,reflect_x=[0]*n,reflect_y=[0]*n)

    forms = values(tilt)
    n = len(forms)
    m.set_count('warp_keyforms',n)
    cols,rows = 26,12
    x,y = grid(FACEX,FACEY,FACEW,FACEH,cols,rows)
    group('warp_src',binding_idx=[warp],keyform_off=[0],key_len=[n],
          vertex_count=[len(x)],row=[rows],col=[cols],quad_transform=[1])
    arr = m['key_pos_src.xy']
    offsets = []
    for a,b in forms:
        offsets.append(len(arr))
        xx,yy = profile(x,y,a/30,b/30)
        arr.extend(local(xx,yy).ravel())
        arr.extend([0]*(-len(arr)%16))
    group('warp_key_src',opacity=[1]*n,key_pos_off=offsets)
    m.set_count('keyform_pos',len(arr))


def rig(reuse_atlas=False):
    layout = HERE/'atlas.json'
    if reuse_atlas:
        atlas = json.loads(layout.read_text(encoding='utf-8'))
        texture = OUT/f"Yeoul.{atlas['size']}"/'texture_00.png'
        if not texture.is_file():
            raise FileNotFoundError(texture)
    else:
        atlas = json.loads(subprocess.check_output(['node',str(HERE/'atlas.cjs'),*LAYERS]))
        layout.write_text(json.dumps(atlas, indent=2)+'\n', encoding='utf-8')
    rb = RigBuilder(W,H,PPU)
    rb.canvas.canvas_width = W
    rb.canvas.canvas_height = H
    rb.canvas.origin_x = CX
    rb.canvas.origin_y = CY
    for name,(keys,default) in PARAM.items():
        rb.add_param('Param'+name,keys[0],keys[-1],default,keys)
    for order,layer in enumerate(LAYERS):
        mesh = mesh_for(layer,atlas['placed'][layer],atlas['size'])
        parent,bind,fn,opacity = channels(layer,mesh)
        def wrap(f, names):
            return lambda cell: f(*(PARAM[k][0][j] for k,j in zip(names,cell)))
        rb.add_mesh(ArtMeshSpec(name='Mesh_'+layer, mesh=mesh,
                    part_index=rb.add_part('Part_'+layer),
                    parent_deformer=parent,draw_order=100+order*10,
                    bound_params=[IDX[k] for k in bind],deform=wrap(fn,bind),
                    opacity=wrap(opacity,bind) if opacity else 1.0))
    m = rb.build()
    deformers(m)
    m['art_mesh_src.drawable_flag'] = [4]*len(LAYERS)  # double sided
    masks = []
    for item,mask in [('shadow','body'),('irisL','whiteL'),('irisR','whiteR')]:
        idx = LAYERS.index(item)
        m['art_mesh_src.mask_off'][idx] = len(masks)
        m['art_mesh_src.mask_len'][idx] = 1
        masks.append(LAYERS.index(mask))
    m['mask_src.art_mesh_idx'] = masks
    m.set_count('masks',len(masks))
    m.to_file(OUT/'Yeoul.moc3')
    save_sidecars(OUT,PARAM,LAYERS,atlas['size'])
    print('Yeoul:', len(LAYERS),'meshes,', len(PARAM), 'parameters,',
          m.get_count('art_mesh_keyforms'), 'mesh keyforms,', m.get_count('deformers'), 'deformers')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--reuse-atlas',action='store_true',help='Keep the current texture and UV layout')
    rig(parser.parse_args().reuse_atlas)
