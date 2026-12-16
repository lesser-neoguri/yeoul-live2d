"""Validate the actual exported .moc3 with Purism Core (v5 ABI).

No mesh positions or deformation functions are imported from the builder.
"""
from pathlib import Path
import argparse
import ctypes as c
import json
from itertools import product
import subprocess
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / 'Yeoul'
ptr = c.c_void_p
cp = c.POINTER
flt,inte = c.c_float,c.c_int

# Expected bindings read back from the exported model, independent of the builder.
HAIR = {
    'ParamHairBack':('nape',), 'ParamHairSideL':('sideL',), 'ParamHairSideR':('sideR',),
    'ParamHairLockL':('lockL',), 'ParamHairLockR':('lockR',),
    'ParamHairFrontL':('fringeL',), 'ParamHairFront':('fringeC',),
    'ParamHairFrontR':('fringeR',), 'ParamHairForelock':('forelock',),
    'ParamHairCurl':('curl',),
}
MIDS = {'ParamHairSideMidL':'ParamHairSideL', 'ParamHairSideMidR':'ParamHairSideR',
        'ParamHairLockMidL':'ParamHairLockL', 'ParamHairLockMidR':'ParamHairLockR'}
SPRINGS = {**HAIR, **{mid:HAIR[tip] for mid,tip in MIDS.items()}}
FRONT = 'crown sideL sideR lockL lockR fringeL fringeC fringeR forelock curl pin'.split()


def spring_pose(amount):
    return {name:amount for name in SPRINGS}


def data(rel):
    return json.loads((DIR/rel).read_text(encoding='utf-8'))


def aligned(n,align):
    mem = c.create_string_buffer(n+align)
    return mem, (c.addressof(mem)+align-1)&-align


class Runtime:
    def __init__(self,lib,manifest_path=None):
        self.lib = core = c.CDLL(str(Path(lib).resolve()))
        def fun(name,typ,*args):
            f = getattr(core,'csm'+name)
            f.restype = typ
            f.argtypes = [ptr,*args]
            return f
        manifest_path = Path(manifest_path) if manifest_path else DIR/'Yeoul.model3.json'
        manifest = json.loads(manifest_path.read_text(encoding='utf-8-sig'))
        self.refs = refs = manifest['FileReferences']
        blob = (manifest_path.parent/refs['Moc']).read_bytes()
        self.mbuf,mem = aligned(len(blob),64)
        c.memmove(mem,blob,len(blob))
        assert fun('HasMocConsistency',inte,c.c_uint)(mem,len(blob)) == 1, 'Invalid moc3'
        moc = fun('ReviveMocInPlace',ptr,c.c_uint)(mem,len(blob))
        assert moc
        n = fun('GetSizeofModel',c.c_uint)(moc)
        self.model_buf,buf = aligned(n,16)
        self.model = m = fun('InitializeModelInPlace',ptr,ptr,c.c_uint)(moc,buf,n)
        assert m and fun('GetLastError',inte)(m)==0
        self.reset = fun('ResetDrawableDynamicFlags',None)
        self.update = fun('UpdateModel',None)
        self.update(m)
        def get(name,typ):
            return fun('Get'+name,typ)(m)
        count = get('ParameterCount',inte)
        nd = get('DrawableCount',inte)
        self.ids = [s.decode() for s in get('ParameterIds',cp(c.c_char_p))[:count]]
        self.names = [s.decode() for s in get('DrawableIds',cp(c.c_char_p))[:nd]]
        self.index = {k:i for i,k in enumerate(self.ids)}
        def arr(name,n,datatype=flt):
            return np.ctypeslib.as_array(get(name,cp(datatype)),(n,))
        self.params = arr('ParameterValues',count)
        self.base = arr('ParameterDefaultValues',count)
        self.low = arr('ParameterMinimumValues',count)
        self.high = arr('ParameterMaximumValues',count)
        self.opacity = arr('DrawableOpacities',nd)
        self.order = arr('DrawableRenderOrders',nd,inte)
        self.flags = arr('DrawableConstantFlags',nd,c.c_ubyte)
        self.texture_indices = arr('DrawableTextureIndices',nd,inte)
        def arrays(kind, count_name, dtype, cols=1):
            sizes = arr('Drawable'+count_name+'Counts',nd,inte)
            contents = get('Drawable'+kind,cp(cp(dtype)))
            return [np.ctypeslib.as_array(contents[i],(int(size),cols))
                    if size else np.empty((0,cols),dtype=np.int32) for i,size in enumerate(sizes)]
        self.xy = arrays('VertexPositions','Vertex',flt,2)
        self.uv = arrays('VertexUvs','Vertex',flt,2)
        self.idx = [a.reshape(-1,3) for a in arrays('Indices','Index',c.c_ushort)]
        self.masks = [a.flatten().tolist() for a in arrays('Masks','Mask',inte)]
        self.w = (flt*2)()
        self.origin = (flt*2)()
        self.ppu = flt()
        fun('ReadCanvasInfo',None,cp(flt),cp(flt),cp(flt))(m,self.w,self.origin,c.byref(self.ppu))

    def pose(self,values):
        self.params[:] = self.base
        for k,v in values.items():
            self.params[self.index[k]] = v
        self.reset(self.model)
        self.update(self.model)
        return np.concatenate([self.opacity,*[a.ravel() for a in self.xy]])

    def check_skull(self):
        # Evaluate the compiled model. A screen translation preserves the
        # ratio of eye widths. A turn should compress the far eye, expose
        # the near cheek and move the back of the bob in the opposite direction.
        self.pose({})
        def pixels(layer):
            i = self.names.index('Mesh_'+layer)
            return self.xy[i].astype(float)*[1024,-1024]+[512,806]
        layers = [n[5:] for n in self.names]
        assert layers[:6]==['nape','body','shadow','earL','earR','jaw'] and layers[-len(FRONT):]==FRONT
        face = [name for name in layers if name not in ('body','earL','earR','nape',*FRONT)]
        def sample():
            return np.vstack([pixels(i) for i in face])
        base = {name:pixels(name) for name in layers}
        def closest(layer,x,y):
            return np.argmin(np.sum((base[layer]-[x,y])**2,axis=1))
        chin = closest('jaw',535,774)
        fringe = closest('fringeC',522,480)
        def delta(name):
            return pixels(name)-base[name]
        def width_ratio(side):
            layer = 'white'+side
            return np.ptp(pixels(layer)[:,0])/np.ptp(base[layer][:,0])
        leak = 0.
        for yaw,pitch in product([-30,-23,-15,-7,0,8,15,22,30],[-30,-16,0,13,30]):
            pose = dict(ParamAngleX=yaw,ParamAngleY=pitch)
            self.pose(pose)
            position = sample()
            for v in (-1,1):
                self.pose(dict(pose,**spring_pose(v),
                               ParamEarTwitch=v,ParamEarSwing=v))
                leak=max(leak,np.max(abs(sample()-position)))
        assert leak<.002, ('spring leakage on face',leak)
        for sign in (-1,1):
            self.pose(dict(ParamAngleX=30*sign))
            near,far = ('L','R') if sign>0 else ('R','L')
            left,right=width_ratio(near),width_ratio(far)
            nose=sign*np.mean(delta('nose')[:,0])
            lips=sign*np.mean(delta('mouth')[:,0])
            jaw=sign*delta('jaw')[chin,0]
            hair=sign*delta('fringeC')[fringe,0]
            def displacement(layer,x,y):
                return sign*delta(layer)[closest(layer,x,y),0]
            rear=displacement('nape',522,772)
            top=displacement('crown',522,145)
            locks=[displacement('side'+s,x,602) for s,x in [('L',167),('R',873)]]
            ear={side:displacement('ear'+side,x,80) for side,x in [('L',243),('R',782)]}
            shadow=displacement('shadow',535,774)
            neck=displacement('body',535,714)
            assert left>1.0 and .45<right<.8 and left/right>1.35,(left,right)
            assert 65<jaw<lips<nose<150 and 90<hair<145 and rear<0
            assert abs(shadow-jaw)<8 and 1<neck<jaw/3
            assert .3*hair<top<1.2*hair and max(locks)>min(locks)
            assert .3*top<ear[near]<1.4*top and ear[far]<.85*ear[near]
            print(f'Yaw {sign*30:+d}: near/far eye scale {left:.3f}/{right:.3f}, '
                  f'nose/lips/chin/bangs/nape travel '
                  f'{nose:.1f}/{lips:.1f}/{jaw:.1f}/{hair:.1f}/{rear:.1f}px')
            print(f'  crown/near ear/far ear/neck/shadow travel '
                  f'{top:.1f}/{ear[near]:.1f}/{ear[far]:.1f}/{neck:.1f}/{shadow:.1f}px')
            self.pose(dict(ParamAngleY=30*sign))
            nose_nod = -sign*np.mean(delta('nose')[:,1])
            chin_nod = -sign*delta('jaw')[chin,1]
            assert 10<chin_nod<nose_nod<40,(chin_nod,nose_nod)
        # No jumps through the center or at intermediate angle keys.
        previous = None
        step = 0
        for yaw in range(-30,31):
            self.pose(dict(ParamAngleX=yaw))
            current = sample()
            if previous is not None:
                step=max(step,np.max(abs(current-previous)))
            previous = current
        assert step<6.0, step
        # Independent impulses must never translate the scalp, eyelids,
        # flower pin or neighboring meshes.
        motion={}
        for param,targets in SPRINGS.items():
            self.pose({param:1})
            moved={name:float(np.max(np.abs(delta(name)))) for name in layers}
            assert {name for name,m in moved.items() if m>.002}==set(targets),(param,moved)
            for name in targets:
                motion[param]=round(moved[name],2)
                assert 0<moved[name]<30,(param,name,moved[name])
        # The first joint must move the middle of a long lock more than
        # the second one, while opposite forces yield an S-shaped bend.
        for mid,tip in MIDS.items():
            name,=HAIR[tip]
            y=base[name][:,1]
            root=y<y.min()+20
            middle=np.abs(y-(y.min()+.55*np.ptp(y)))<10
            end=y>y.max()-10
            self.pose({mid:1,tip:-1})
            dx=delta(name)[:,0]
            assert np.max(abs(dx[root]))<.002 and dx[middle].min()>1 and dx[end].max()<0, name
            self.pose({mid:1,tip:1})
            dx=delta(name)[:,0]
            assert np.max(abs(dx[root]))<.002 and 12<dx[end].max()<20, name
        print(f'Skull checks: max displacement per yaw step {step:.2f}px, '
              f'hair/ear influence on face {leak:.6f}px')
        print('Independent spring travel in px:',motion)

    def check_expressions(self):
        def xy(name):
            return self.xy[self.names.index('Mesh_'+name)]*[1024,-1024]
        def alpha(name):
            return self.opacity[self.names.index('Mesh_'+name)]
        # Sample the eye handoff where both lash textures used to linger.
        for side,other in [('L','R'),('R','L')]:
            u=self.uv[self.names.index('Mesh_white'+other)][:,0]
            center=u==u[np.argmin(abs(u-u.mean()))]
            previous=0
            for opening in np.linspace(0,1,101):
                self.pose({'ParamEye'+side+'Open':opening})
                lash=alpha('lash'+other)
                assert np.isclose(lash+alpha('blink'+other),1)
                assert np.isclose(lash,alpha('white'+other)) and np.isclose(lash,alpha('iris'+other))
                height=np.ptp(xy('white'+other)[center,1])
                assert height+.002>=previous
                previous=height
                if np.isclose(opening,.14):
                    assert 0<height<5, ('iris mask too wide during blink',height)
                if opening<=.12:
                    assert lash<.001
                if opening>=.16:
                    assert lash>.999
                assert alpha('lash'+side)==1
        expressions={e['Name']:{p['Id']:p['Value'] for p in data(e['File'])['Parameters']}
                     for e in self.refs['Expressions']}
        self.pose(expressions['Wink'])
        assert alpha('blinkR')==1 and alpha('whiteL')==1, 'Wink closes the screen-right eye'
        self.pose(expressions['Surprise'])
        assert alpha('mouthOpen')==1
        rounded=np.ptp(xy('mouthOpen')[:,0])
        self.pose(dict(ParamMouthOpenY=1))
        ratio=rounded/np.ptp(xy('mouthOpen')[:,0])
        assert .35<ratio<.55, ('surprise mouth width',ratio)
        for yaw in (-30,0,30):
            self.pose(dict(ParamAngleX=yaw))
            base={k:xy(k) for k in ('jaw','shadow','nose','whiteL','whiteR')}
            for opening in (.1,.5,1):
                self.pose(dict(ParamAngleX=yaw,ParamMouthOpenY=opening))
                drops=[np.max((xy(k)-base[k])[:,1]) for k in ('jaw','shadow')]
                assert 6*opening<drops[0]<10*opening and abs(drops[0]-drops[1])<.1, drops
                for k in ('nose','whiteL','whiteR'):
                    assert np.max(abs(xy(k)-base[k]))<.002,k
        print(f'Expression checks: eyelids, wink, surprise width {ratio:.2f}, jaw/shadow {drops[0]:.2f}px')

    def check_contacts(self):
        """Sample opaque texels to catch separated ears and exposed neck seams."""
        # Use each compiled mesh's UVs and triangles. The resulting coverage
        # maps are only estimates, so require substantial areas of overlap.
        read_png = """const fs=require('node:fs'),{PNG}=require('pngjs')
        const tex=PNG.sync.read(fs.readFileSync(process.argv[1]))
        process.stdout.write(tex.data)"""
        texture=DIR/self.refs['Textures'][0]
        raw=subprocess.check_output(['node','-e',read_png,str(texture)],cwd=ROOT)
        size=int((len(raw)/4)**.5)
        alpha=np.frombuffer(raw,dtype=np.uint8).reshape(size,size,4)[:,:,3]
        self.pose({})
        def projector(name):
            i=self.names.index('Mesh_'+name)
            uv=self.uv[i].astype(float)
            u,v=np.rint(uv*[size,-size]+[0,size]).astype(int).T
            cols,rows=len(np.unique(u))-1,len(np.unique(v))-1
            y,x=np.mgrid[v.min():v.max():2,u.min():u.max():2]
            covered=alpha[y,x]>127
            # Convert texel centers to the corresponding triangle and its
            # barycentric coordinates. Cache this mapping across the sweep.
            fx=(x[covered]+.5-u.min())*cols/np.ptp(u)
            fy=(y[covered]+.5-v.min())*rows/np.ptp(v)
            j,k=fx.astype(int),fy.astype(int)
            a,b=fx-j,fy-k
            lower=(a+b>1)
            tri=self.idx[i][2*(k*cols+j)+lower]
            weights=np.where(lower[:,None],np.stack([1-a,a+b-1,1-b],axis=1),
                             np.stack([1-a-b,b,a],axis=1)).astype('float32')
            # Only keep the ranges that can meet the other surface.
            y0=806-1024*np.einsum('ij,ij->i',self.xy[i][tri,1],weights)
            lo,hi={'crown':(0,380),'body':(0,790),'jaw':(580,850)}.get(name,(0,1612))
            keep=(y0>lo)&(y0<hi)
            tri,weights=tri[keep],weights[keep]
            def draw():
                xy=np.einsum('ikj,ik->ij',self.xy[i][tri],weights)
                x,y=np.rint(xy*[256,-256]+[128,202]).astype(int).T
                valid=(x>=0)&(x<256)&(y>=0)&(y<405)
                mask=np.zeros((405,256),dtype=bool)
                mask[y[valid],x[valid]]=True
                return mask
            return draw
        layers={k:projector(k) for k in ['crown','earL','earR','body','jaw']}
        contacts={'earL':'crown','earR':'crown','jaw':'body'}
        minimum={name:float('inf') for name in contacts}
        poses=product(np.linspace(-30,30,9),[-30,0,30],[-1,1],[-1,1],[-1,1])
        for count,(x,y,z,twitch,swing) in enumerate(poses,1):
            self.pose(dict(ParamAngleX=x,ParamAngleY=y,ParamAngleZ=z*30,ParamBodyAngleX=x/3,
                           ParamBodyAngleZ=-z*10,ParamEarTwitch=twitch,ParamEarSwing=swing,
                           ParamBreath=(1+swing)/2))
            masks={name:draw() for name,draw in layers.items()}
            for item,other in contacts.items():
                area=16*np.count_nonzero(masks[item]&masks[other])
                assert area>1000,('insufficient overlap',item,area,x,y,z,twitch,swing)
                minimum[item]=min(minimum[item],area)
        print('Coverage checks:',count,'poses, minimum estimated overlaps in px²',minimum)

    def turn_samples(self):
        """Read back the one-shot file and sample Cubism restricted Beziers."""
        motion=data(self.refs['Motions']['Turn'][0]['File'])
        m=motion['Meta']
        assert motion['Version']==3 and m['AreBeziersRestricted'] and not m['Loop']
        assert m['Duration']==6 and m['Fps']==60
        t=np.arange(m['Duration']*m['Fps']+1)/m['Fps']
        poses=[{} for _ in t]
        count=0
        for curve in motion['Curves']:
            name=curve['Id']
            idx=self.index[name]
            assert curve['Target']=='Parameter' and name not in poses[0]
            seg=curve['Segments']
            ta,va=seg[:2]
            assert ta==0 and va==self.base[idx]
            samples=np.full_like(t,np.nan)
            for i in range(2,len(seg),7):
                kind,tc,vc,td,vd,tb,vb=seg[i:i+7]
                assert kind==1 and ta<tc<td<tb
                assert abs(3*tc-2*ta-tb)<1e-6 and abs(3*td-ta-2*tb)<1e-6
                mask=(t>=ta)&(t<=tb)
                u=(t[mask]-ta)/(tb-ta)
                samples[mask]=(1-u)**3*va+3*u*(1-u)**2*vc+3*(1-u)*u**2*vd+u**3*vb
                ta,va=tb,vb
                count+=1
            assert ta==m['Duration'] and va==self.base[idx]
            assert samples.min()>=self.low[idx]-1e-6 and samples.max()<=self.high[idx]+1e-6
            if name=='ParamAngleX':
                assert np.allclose([samples.min(),samples.max()],[-30,30])
            for pose,value in zip(poses,samples):
                pose[name]=value
        assert 'ParamAngleX' in poses[0]
        assert len(poses[0])==m['CurveCount'] and count==m['TotalSegmentCount']
        assert len(poses[0])+3*count==m['TotalPointCount']
        return poses

    def check(self):
        assert list(self.w)==[1024,1612] and list(self.origin)==[512,806] and self.ppu.value==1024
        assert sorted(self.order)==list(range(len(self.names)))
        atlas=json.loads((ROOT/'native/atlas.json').read_text(encoding='utf-8'))
        for i,indices in enumerate(self.idx):
            assert indices.min()>=0 and indices.max()<len(self.xy[i])
            assert np.all((self.uv[i]>=0) & (self.uv[i]<=1))
            rect=atlas['placed'][self.names[i][5:]]
            u,v=self.uv[i].T
            bounds=np.array([u.min(),1-v.max(),np.ptp(u),np.ptp(v)])*atlas['size']
            assert np.allclose(bounds,[rect[k] for k in ('u','v','w','h')],atol=.001), (
                self.names[i],'texture layout changed, rebuild with --reuse-atlas')
        for item,mask in [('shadow','body'),('irisL','whiteL'),('irisR','whiteR')]:
            idx=self.names.index('Mesh_'+item)
            source=self.names.index('Mesh_'+mask)
            assert self.masks[idx]==[source] and self.order[source]<self.order[idx]
        for k,a,b in zip(self.ids,self.low,self.high):
            delta = np.max(np.abs(self.pose({k:a})-self.pose({k:b})))
            assert delta>1e-6, k+' does not animate'
        # Check that gaze and brow channels only move the intended axes.
        for a,label,axis,limit in [('EyeBallX','irisL',0,12),('EyeBallY','irisR',1,6),
                                   ('BrowRY','browL',1,4),('BrowLY','browR',1,4)]:
            idx = self.names.index('Mesh_'+label)
            self.pose({'Param'+a:-1})
            before = self.xy[idx].copy()
            self.pose({'Param'+a:1})
            travel = (self.xy[idx]-before)*self.ppu.value
            assert np.allclose(travel[:,1-axis],0,atol=.002)
            assert np.all(np.abs(travel[:,axis])<=2*limit+.002)
            assert np.all(travel[:,axis]>limit)
        for i in range(51):
            v = i/50
            self.pose({'ParamEyeLOpen':v,'ParamMouthOpenY':v})
            assert np.isclose(self.opacity[self.names.index('Mesh_whiteR')]
                              +self.opacity[self.names.index('Mesh_blinkR')],1)
            assert np.isclose(self.opacity[self.names.index('Mesh_mouth')]
                              +self.opacity[self.names.index('Mesh_mouthOpen')],1)
        for side in 'LR':
            self.pose({'ParamEye'+side+'Open':0})
            other = 'L' if side=='R' else 'R'
            assert self.opacity[self.names.index('Mesh_white'+other)]==0
            assert self.opacity[self.names.index('Mesh_white'+side)]==1
        self.check_expressions()
        self.check_skull()
        self.check_contacts()
        rng = np.random.default_rng(2048)
        sweep = [dict(zip(self.ids,rng.uniform(self.low,self.high))) for _ in range(100)]
        for yaw, pitch, roll, swing in product([-30,0,30],[-30,0,30],[-30,0,30],[-1,1]):
            sweep.append(dict(spring_pose(swing),ParamAngleX=yaw, ParamAngleY=pitch, ParamAngleZ=roll,
                              ParamBodyAngleX=yaw/3, ParamBodyAngleZ=roll/3,
                              ParamEarTwitch=swing, ParamEarSwing=swing,ParamBreath=1))
        # An orthogonal array covers every +/- combination of every
        # pair of channels at each authored yaw and pitch, including opposing
        # ear forces. No individual mesh depends on more than two springs.
        static=len(sweep)
        signals=['ParamEarSwing','ParamEarTwitch',*SPRINGS]
        rows=1<<len(signals).bit_length()
        states=[{k:1 if bin(i&n).count('1')%2 else -1 for n,k in enumerate(signals,1)}
                for i in range(rows)]
        for yaw,pitch,state in product(np.linspace(-30,30,9),[-30,0,30],states):
            sweep.append(dict(state,ParamAngleX=yaw,ParamAngleY=pitch))
        springs=len(sweep)-static
        for yaw,form,opening in product((-30,0,30),(-1,-.45,0,1),(0,.05,.14,.5,1)):
            sweep.append(dict(ParamAngleX=yaw,ParamMouthForm=form,ParamMouthOpenY=opening))
        frames=self.turn_samples()
        print('Geometry sweep:',static,'static poses +',springs,'spring combinations +',
              len(sweep)-static-springs,'mouth keys +',
              len(frames),'Turn samples including endpoints')
        sweep.extend(frames)
        for pose in sweep:
            v = self.pose(pose)
            assert np.all(np.isfinite(v)) and np.max(np.abs(v))<1.25
            for name,pos,tri in zip(self.names,self.xy,self.idx):
                pts = pos[tri]
                ab,ac = pts[:,1]-pts[:,0],pts[:,2]-pts[:,0]
                areas = ab[:,0]*ac[:,1]-ab[:,1]*ac[:,0]
                assert np.min(areas)>0, (name,areas.min())
        ids = set(self.ids)
        for path in self.refs['Textures']:
            assert (DIR/path).exists()
        cdi = data(self.refs['DisplayInfo'])
        assert {p['Id'] for p in cdi['Parameters']} == ids
        for entry in self.refs['Expressions']:
            for p in data(entry['File'])['Parameters']:
                assert p['Id'] in ids
        for animations in self.refs['Motions'].values():
            for motion in animations:
                for curve in data(motion['File'])['Curves']:
                    assert curve['Id'] in ids
        phys = data(self.refs['Physics'])
        meta=phys['Meta']
        groups=phys['PhysicsSettings']
        assert len(groups)==meta['PhysicsSettingCount']==len(HAIR)+1
        assert sum(len(g['Vertices']) for g in groups)==meta['VertexCount']
        assert sum(len(g['Input']) for g in groups)==meta['TotalInputCount']
        assert sum(len(g['Output']) for g in groups)==meta['TotalOutputCount']
        ends={g['Output'][-1]['Destination']['Id']:g for g in groups}
        assert set(ends)==set(HAIR)|{'ParamEarSwing'}
        assert meta['TotalOutputCount']==len(SPRINGS)+1
        for mid,tip in MIDS.items():
            g=ends[tip]
            assert len(g['Vertices'])==3
            assert [(x['Destination']['Id'],x['VertexIndex']) for x in g['Output']]==[(mid,1),(tip,2)]
        response=set()
        for p in groups:
            assert sum(x['Weight'] for x in p['Input'])==100
            tip=p['Vertices'][-1]
            assert tip['Radius']>0 and 0<tip['Delay']<=1 and 0<tip['Mobility']<=1
            response.add((tip['Radius'],tip['Delay'],tip['Mobility']))
            for x in p['Input']:
                assert x['Source']['Id'] in ids
            for x in p['Output']:
                assert x['Destination']['Id'] in ids and 0<x['VertexIndex']<len(p['Vertices'])
                assert x['Scale']>0 and x['Weight']==100
                v=p['Vertices'][x['VertexIndex']]
                assert v['Radius']>0 and 0<v['Delay']<=1 and 0<v['Mobility']<=1
        assert len(response)==len(groups)
        print('Purism Core OK:',len(self.names),'drawables,',len(self.ids),'active parameters,',
              sum(map(len,self.idx)),'triangles,',len(sweep),'poses, expressions, motion and physics bindings')



    def render(self,output,icon,extremes,turn=False,hair=False,springs=False,seams=False):
        meta = dict(order=self.order.tolist(), texture=self.refs['Textures'][0],
                    icon=icon,hair=hair,seams=seams,meshes=[],poses=[])
        for uv,idx,msk in zip(self.uv,self.idx,self.masks):
            meta['meshes'].append(dict(uv=uv.tolist(),tri=idx.tolist(),masks=msk))
        expr = {e['Name']:{p['Id']:p['Value'] for p in data(e['File'])['Parameters']}
                for e in self.refs['Expressions']}
        tests = [{},
            dict(spring_pose(.65),ParamAngleX=-30,ParamAngleY=26,ParamAngleZ=-18,ParamBodyAngleZ=-5,
                 ParamHairLockL=.9,ParamEarSwing=-.8,ParamMouthOpenY=.74),
            dict(ParamAngleX=30,ParamAngleY=-24,ParamAngleZ=12,ParamBodyAngleX=8,
                 ParamEyeLOpen=.7,ParamEyeROpen=.7,ParamEyeBallX=.9),
            dict(expr['Wink'],ParamAngleZ=14,ParamEarTwitch=-.6),
            dict(expr['Joy'],ParamMouthOpenY=.9,ParamAngleZ=-16),
            dict(expr['Shy'],ParamAngleY=-15,ParamAngleX=-15,ParamEyeLOpen=.72,ParamEyeROpen=.72)]
        if extremes:
            tests = [dict(spring_pose(z/30),ParamAngleX=x,ParamAngleY=y,ParamAngleZ=z,
                          ParamBodyAngleX=x/3,ParamBodyAngleZ=z/3,ParamMouthOpenY=.85,
                          ParamEyeBallX=x/30,ParamEyeBallY=y/30,ParamHairFront=z/30,
                          ParamEarSwing=z/30,ParamEarTwitch=y/30,ParamBreath=1)
                     for x,y,z in [(-30,30,30),(0,30,0),(30,30,-30),
                                   (-30,-30,-30),(0,-30,0),(30,-30,30)]]
        if turn:
            tests = [dict(ParamAngleX=x,ParamAngleY=y)
                     for x,y in [(-30,0),(0,0),(30,0),(-20,-12),(0,24),(20,12)]]
        if springs:
            tests = [spring_pose(v) for v in (-1,0,1)]
            tests += [dict(spring_pose(-1),ParamAngleX=-30,ParamAngleY=30)]
            tests += [dict({k:(-1)**i*v for i,k in enumerate(SPRINGS)},ParamAngleX=x)
                      for x,v in [(0,-1),(30,1)]]
        if seams:
            tests=[]
            for x,y,v in product([-30,0,30],[-30,0,30],[-1,1]):
                opposite={k:(-1)**i*v for i,k in enumerate(HAIR)}
                same={mid:opposite[tip] for mid,tip in MIDS.items()}
                reverse={mid:-value for mid,value in same.items()}
                for values in (dict(opposite,**same),spring_pose(v),dict(opposite,**reverse)):
                    tests.append(dict(values,ParamAngleX=x,ParamAngleY=y))
        if hair:
            groups=[['nape','crown'],['sideL','sideR'],['lockL','lockR'],
                    ['fringeL','fringeC','fringeR'],['forelock','curl','pin'],None]
            tests=[{} for _ in groups]
        for i,values in enumerate(tests):
            self.pose(values)
            opacity=self.opacity.tolist()
            if hair and groups[i]:
                opacity=[v if k[5:] in groups[i] else 0 for k,v in zip(self.names,opacity)]
            meta['poses'].append(dict(xy=[p.tolist() for p in self.xy],opacity=opacity))
        subprocess.run(['node',str(ROOT/'native/render.cjs'),str(output)],check=True,
                       input=json.dumps(meta).encode())

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('lib')
    parser.add_argument('--render',type=Path,help='Write six native runtime test poses to PNG')
    views=parser.add_mutually_exclusive_group()
    views.add_argument('--icon',action='store_true',help='Also refresh Yeoul/icon.png')
    views.add_argument('--extremes',action='store_true',help='Render the limits of head motion')
    views.add_argument('--turn',action='store_true',help='Render a pure turn and nod without eye tracking')
    views.add_argument('--hair',action='store_true',help='Show the individual hair mesh groups')
    views.add_argument('--springs',action='store_true',help='Check the limits of each hair pendulum')
    views.add_argument('--seams',action='store_true',help='Test 54 rendered poses for internal alpha holes')
    args = parser.parse_args()
    if args.seams and args.render:
        parser.error('--seams checks rendered pixels directly, omit --render')
    runtime = Runtime(args.lib)
    runtime.check()
    if args.render or args.seams:
        runtime.render(args.render,args.icon,args.extremes,args.turn,args.hair,args.springs,args.seams)
