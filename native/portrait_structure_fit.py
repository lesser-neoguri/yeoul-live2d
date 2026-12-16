"""Register neural observations to a PSD. All coordinates are screen space, Y down."""
from dataclasses import replace
import hashlib
import json

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import least_squares

from portrait_surface import _orientation


def length(a):
    return float(np.linalg.norm(a))


def pose_fit(m,eyes,d):
    # Symmetric soft prior for the hidden axis. Fit X and Y scales independently,
    # robustly so an off-centre drawn nose or chin cannot rotate the whole head.
    target=np.vstack((m[:5],eyes,m[23],(m[24]+m[26])/2))
    prior=np.array([[-1,0,0],[-.76,.54,.31],[0,1,.46],[.76,.54,.31],[1,0,0],
                    [-.51,0,.62],[.51,0,.62],[0,.28,.89],[0,.615,.71]])
    center=(m[0]+m[4])/2
    data=(target-center)/d
    def residual(x):
        tx,ty,sx,sy,yaw,pitch=x
        fit=(prior@_orientation(yaw,pitch).T)[:,:2]*[sx,sy]+[tx,ty]
        return np.r_[((fit-data)*np.array([1,.72,1,.72,1,1,1,.74,.94])[:,None]).ravel(),
                     .127*yaw,.175*pitch,.4*ty]
    result=least_squares(residual,[0,0,1,1,0,0],loss="soft_l1",f_scale=.052,
                         bounds=([-.3,-.25,.52,.52,-.83,-.55],[.3,.25,1.65,1.7,.83,.55]))
    return (*result.x[-2:],float(np.sqrt(np.mean(result.fun[:-3]**2))))


class Relief:
    """Smooth layer-specific depth residual in fractions of the eye separation."""
    def __init__(self,p,images,source,depth,conf,key):
        # Resample in head coordinates, at ~12 samples per eye separation.
        scale=min(1.,12/p.unit)
        size=tuple(np.ceil(np.array([p.w,p.h])*scale).astype(int))
        matrix=scale*(p.registration if p.registration is not None else np.eye(2,3))
        def warp(a):
            return cv2.warpAffine(a.astype(np.float32),matrix,size)
        mask=images[key][:,:,3].astype(np.float32)/255.
        if key=="face":
            mask*=1-images["front hair"][:,:,3]/255.
        if key=="back hair":
            for part in ("face","front hair"):
                mask*=1-images[part][:,:,3]/255.
        mask=cv2.resize(mask,size,interpolation=cv2.INTER_AREA)
        def signal(z,weight):
            good=(weight>.18)&(mask>.53)
            if good.sum()<24:
                return np.zeros_like(mask)
            lo,mid,hi=np.percentile(z[good],[10,50,90])
            v=np.tanh((z-mid)/max(.045,.5*(hi-lo)))
            w=weight*mask
            def blur(a):
                return cv2.GaussianBlur(a,(0,0),3.55)
            return blur(v*w)/(.12+blur(w))
        field=signal(warp(depth),warp(conf))
        image=source.with_suffix("")/(key+"_depth.png")
        if image.exists():
            layer=np.asarray(Image.open(image).convert("L"))
            if layer.shape==depth.shape:
                second=signal(1-warp(layer)/255.,warp(layer<250))
                field=.63*field+.37*second
        self.grid=cv2.GaussianBlur(field,(0,0),1.6)*(.155 if key=="face" else .24)
        self.scale=scale

    def __call__(self,x,y):
        u,v=np.broadcast_arrays(np.asarray(x)*self.scale,np.asarray(y)*self.scale)
        a=self.grid
        u=np.clip(u,0,a.shape[1]-1.001)
        v=np.clip(v,0,a.shape[0]-1.001)
        i,j=u.astype(int),v.astype(int)
        fx,fy=u-i,v-j
        return ((a[j,i]*(1-fx)+a[j,i+1]*fx)*(1-fy)+
                (a[j+1,i]*(1-fx)+a[j+1,i+1]*fx)*fy)


class Structure:
    def __init__(self,folder,source):
        self.folder=folder
        self.source=source
        self.ref=source.with_suffix("")/"src_img.png"
        self.meta=json.loads((folder/"landmarks.json").read_text(encoding="utf8"))
        if self.meta["source_sha256"]!=hashlib.sha256(self.ref.read_bytes()).hexdigest():
            raise ValueError("Stale structure data for a different image")
        self.k=np.asarray(self.meta["landmarks"],float)
        q=np.load(folder/"hrnet.npy",allow_pickle=False)
        with np.load(folder/"depth.npz",allow_pickle=False) as data:
            self.depth=data["near"].astype(np.float32)
            self.conf=data["confidence"].astype(np.float32)
        if (q.shape!=(3,28,3) or self.k.shape!=(133,4) or self.depth.shape!=self.conf.shape or
                list(self.depth.shape[::-1])!=self.meta["size"] or
                not all(np.isfinite(x).all() for x in (q,self.k,self.depth,self.conf))):
            raise ValueError("Invalid landmark or depth map dimensions/values")
        m=np.median(q,axis=0)
        self.m=m[:,:2].astype(float)
        self.eyes=np.array([self.m[11:17].mean(0),self.m[17:23].mean(0)])
        self.widths=np.array([length(self.m[i+2]-self.m[i]) for i in (11,17)])
        self.distance=length(self.eyes[1]-self.eyes[0])
        self.face_conf=float(np.median(m[:,2]))
        scatter=np.linalg.norm(q[:,:,:2]-self.m,axis=-1)
        self.face_ok=bool(self.face_conf>.52 and np.median(scatter)<.065*self.distance
                          and self.eyes[1,0]>self.eyes[0,0] and self.distance>15
                          and .85*self.distance>max(self.widths) and min(self.widths)>.14*self.distance)
        self.arms={}
        self.points={}
        self.lengths={}
        self.reliefs={}
        self.fit_error=None

    def roll(self,angle,frame):
        d=frame.unit
        self.face_ok=bool(self.face_ok and abs(self.distance/d-1)<.23 and
                          length(self.eyes.mean(0)-[frame.cx,frame.cy])<.23*d)
        if not self.face_ok:
            return angle
        lines=[self.m[b]-self.m[a] for a,b in ((0,4),(1,3),(6,9),(24,26))]
        angles=np.degrees(np.arctan2(*np.array(lines).T[::-1]))
        return float(.40*angle+.60*np.median(np.clip(angles,angle-9,angle+9)))

    def bind_head(self,p,images):
        if images["face"].shape[:2]!=self.depth.shape:
            raise ValueError("PSD and landmark registration disagree")
        def level(xy):
            if p.registration is None:
                return xy
            return xy@p.registration[:,:2].T+p.registration[:,2]
        surface=p.surface
        if self.face_ok:
            eyes=level(self.eyes)
            # Project the closed lash onto the shared eye line before fitting.
            eyes[:,1]=p.cy
            yaw,pitch,error=pose_fit(level(self.m),eyes,p.unit)
            self.fit_error=error
            self.face_ok=error<.115
            if self.face_ok:
                surface.yaw=float(yaw)
                surface.pitch=float(pitch)
        for key in ("face","front hair","back hair"):
            self.reliefs[key]=Relief(p,images,self.source,self.depth,self.conf,key)
        surface.field=self.reliefs["face"]
        p.reliefs=self.reliefs

    def linked_sleeves(self,images,unit):
        """Keep touching fingers welded on a single mesh with two local arm grids."""
        names=[k for k in ("handwear","handwear-r","handwear-l") if k in images]
        if len(names)!=1 or len(self.points)!=2:
            return
        name=names[0]
        mask=images[name][:,:,3]>95
        near=cv2.distanceTransform((~mask).astype("uint8"),cv2.DIST_L2,3)
        arms={}
        for side,p in self.points.items():
            if "shoulder" not in p or "elbow" not in p:
                return
            w=p.get("wrist")
            if w is None:
                # A dim wrist under a cuff is useful for bounding the elbow's
                # influence, but not reliable enough to drive finger rotation.
                i=int((self.k[5,0]>self.k[6,0])==(side=="L"))
                x,y,score,spread=self.k[9+i]
                if score<.20 or spread>.32*unit or not (0<=x<mask.shape[1] and 0<=y<mask.shape[0]):
                    return
                w=[float(x),float(y)]
            e=p["elbow"]
            if any(near[int(y),int(x)]>.4*unit for x,y in (e,w)):
                return
            radius=min(length(np.subtract(e,q)) for q in (p["shoulder"],w))
            if radius<.53*unit or radius>5.*unit:
                return
            arms[side]=dict(shoulder=p["shoulder"],elbow=e,wrist=w,linked=name,raised=True,
                            contact=None,measured=True,touch=False,estimated_wrist="wrist" not in p,
                            span=radius)
        gap=length(np.subtract(arms["L"]["elbow"],arms["R"]["elbow"]))
        if gap<.97*unit:
            return
        for arm in arms.values():
            arm["span"]=float(min(.83*arm["span"],.52*gap))
        self.arms=arms
        return name

    def release_hand(self,images,unit):
        """Detect a sideways palm after background support has been removed."""
        if not hasattr(self,"source"):
            return
        report=self.source.parent/"repair/report.json"
        if not report.is_file() or not json.loads(report.read_text(encoding="utf8")).get("background_removed"):
            return
        if "objects" in images:
            return
        for side,arm in self.arms.items():
            if arm.get("linked") or arm["touch"]:
                continue
            part=images["handwear-"+("r" if side=="L" else "l")]
            wx,wy=arm["wrist"]
            ex,ey=arm["elbow"]
            if wy-ey<1.1*unit or abs(wx-ex)>.55*(wy-ey):
                continue
            y,x=np.nonzero(part[:,:,3]>110)
            behind=1 if side=="R" else -1
            distal=(y>wy+.15*unit)&((x-wx)*behind>.43*unit)
            if distal.sum()<.055*unit**2 or y.max()-wy>1.27*unit:
                continue
            tip=distal&((x-wx)*behind>np.percentile((x[distal]-wx)*behind,72))
            tx,ty=np.median(x[tip])-wx,np.median(y[tip])-wy
            angle=np.arctan2(ty,tx)
            bend=(np.arctan2(wy-ey,wx-ex)-angle)*behind
            if .38<bend<1.45 and .57*unit<np.hypot(tx,ty)<1.75*unit:
                arm["release"]=float(behind*min(.61,bend*.83))

    def open_hand(self,shoulder,elbow,wrist,alpha,unit):
        """An open hand brushing the silhouette is not a cloth constraint.

        Match the closest observed hand root rather than assuming that
        the anatomical side is the same as the screen side. A bent elbow,
        curled fingers or cropped detection keeps the contact decision.
        """
        if len(self.k)<133:
            return False
        upper,fore=elbow-shoulder,wrist-elbow
        a,b=np.linalg.norm(upper),np.linalg.norm(fore)
        if (min(a,b)<.85*unit or upper[1]<.78*a or fore[1]<.78*b or
                np.dot(upper,fore)<.86*a*b):
            return False
        hand=min((self.k[start:start+21] for start in (91,112)),
                 key=lambda h:np.linalg.norm(h[0,:2]-wrist))
        if (hand[0,2]<.32 or np.linalg.norm(hand[0,:2]-wrist)>.65*unit or
                not np.isfinite(hand).all()):
            return False
        fingers=hand[5:].reshape(4,4,-1)
        coords=fingers[:,:,:2]
        length=np.linalg.norm(np.diff(coords,axis=1),axis=2).sum(axis=1)
        straight=np.linalg.norm(coords[:,3]-coords[:,0],axis=1)/np.maximum(1.,length)
        palm=np.linalg.norm(coords[:,0]-hand[0,:2],axis=1)
        free=((fingers[:,:,2].min(axis=1)>.32)&(straight>.81)&(palm>.19*unit)&
              (coords[:,3,1]-coords[:,0,1]>.30*palm))
        # Reject estimates of extended fingers outside the actual painted
        # hand. Detector tips can overshoot by a few source pixels.
        radius=max(2,int(unit*.23))
        for index,(x,y) in enumerate(np.rint(coords[:,3]).astype(int)):
            if not (0<=x<alpha.shape[1] and 0<=y<alpha.shape[0] and
                    np.any(alpha[max(0,y-radius):y+radius,max(0,x-radius):x+radius]>110)):
                free[index]=False
        return bool(free.sum()>=3)

    def skeleton(self,images,frame,contacts,joints,automatic):
        k=self.k
        d=frame.unit
        for side,i,part,sign in (("L",int(k[5,0]>k[6,0]),"handwear-r",-1),
                                  ("R",int(k[5,0]<=k[6,0]),"handwear-l",1)):
            points={}
            for j,key in enumerate(("shoulder","elbow","wrist","hip","knee","ankle")):
                x,y,score,spread=k[5+2*j+i]
                # A wrist may be tucked inside a cuff. The registered arm
                # alpha is a second check before using a weak observation.
                minimum=.27 if key=="wrist" and part in images else .32
                if score<minimum or spread>.53*d or not (0<=x<frame.w and 0<=y<frame.h):
                    continue
                points[key]=[float(x),float(y)]
            self.points[side]=points
            for a,b in (("shoulder","elbow"),("elbow","wrist"),("hip","knee"),("knee","ankle")):
                if a in points and b in points:
                    self.lengths[side+"_"+a+"_"+b]=length(np.subtract(points[b],points[a]))
            if part not in images or not all(name in points for name in ("shoulder","elbow","wrist")):
                continue
            shoulder,elbow,wrist=[np.array(points[name]) for name in ("shoulder","elbow","wrist")]
            upper,lower=length(elbow-shoulder),length(wrist-elbow)
            if min(upper,lower)<.49*d or max(upper,lower)>5.7*d or not .29<upper/lower<3.3:
                continue
            dist=cv2.distanceTransform((images[part][:,:,3]<95).astype("uint8"),cv2.DIST_L2,3)
            if max(dist[int(y),int(x)] for x,y in (elbow,wrist))>.42*d:
                continue
            touch=part in contacts and automatic
            self.arms[side]=dict(shoulder=shoulder.tolist(),elbow=elbow.tolist(),wrist=wrist.tolist(),
                                 measured=True,touch=touch,
                                 open_hand=bool(automatic and not touch and self.open_hand(
                                     shoulder,elbow,wrist,images[part][:,:,3],d)))
            if not automatic:
                continue
            if touch or wrist[1]>elbow[1]+.26*d:
                joints.pop(side,None)
            elif wrist[1]<elbow[1]-.38*d:
                joints[side]=dict(elbow=elbow,wrist=wrist,angle=sign*5.,twist=-sign*4.,lift=-.075*d)
        # Two hands forming a shape sometimes become a single painted
        # layer. A unilateral wrist rotation would tear the shared surface.
        self.joined_hands=False
        hands=[name for name in ("handwear-r","handwear-l") if name in images]
        if automatic and not contacts and len(hands)==1 and all("wrist" in p and "elbow" in p for p in self.points.values()):
            alpha=images[hands[0]][:,:,3]
            near=cv2.distanceTransform((alpha<95).astype("uint8"),cv2.DIST_L2,3)
            if all(near[int(y),int(x)]<.34*d for part in self.points.values()
                   for x,y in (part["wrist"],part["elbow"])):
                self.joined_hands=True
                joints.clear()
                self.arms.clear()
        self.linked=self.linked_sleeves(images,d) if automatic and not contacts else None
        if self.linked:
            self.joined_hands=False
            joints.clear()
        if automatic:
            self.release_hand(images,d)
        self.leg_support=images["legwear"][:,:,3] if "legwear" in images else None
        self.shoe_support=images["footwear"][:,:,3] if "footwear" in images else None
        for key in ("shoulder","hip"):
            if all(key in v for v in self.points.values()):
                self.lengths[key+"_width"]=length(np.subtract(*[v[key] for v in self.points.values()]))

    def stance(self,s):
        def pair(key):
            if all(key in v for v in self.points.values()):
                return np.array([v[key] for v in self.points.values()])
        d=s.unit
        shoulders,hips=pair("shoulder"),pair("hip")
        self.pelvis_used=False
        if shoulders is not None and 1.2*d<self.lengths["shoulder_width"]<6*d:
            sx,sy=shoulders.mean(0)
            if abs(sx-s.rib_center)<1.4*d and abs(sy-s.neck)<2*d:
                s=replace(s,rib_center=float(sx),shoulder_span=float(self.lengths["shoulder_width"]))
        if hips is not None and shoulders is not None:
            hx,hy=hips.mean(0)
            delta=hips.mean(0)-shoulders.mean(0)
            self.lengths["torso"]=length(delta)
            if (1.45*d<delta[1]<7.5*d and abs(hx-s.center)<1.55*d and
                    .5*d<self.lengths["hip_width"]<4.4*d and
                    hy<s.ankle-(2*d if s.planted else .05*d) and
                    (not s.hem or hy<s.hem-.3*d)):
                waist=min(s.waist,hy-.15*d) if s.planted else s.neck+.73*(hy-s.neck)
                s=replace(s,hip=float(hy),center=float(hx),waist=float(waist))
                self.pelvis_used=True
        knees,ankles=pair("knee"),pair("ankle")
        if (not s.planted and not s.cropped and knees is not None and ankles is not None
                and getattr(self,"leg_support",None) is not None):
            # Confirm fused footwear against the actual alpha under each
            # ankle, even when two close feet form one connected silhouette.
            alpha=self.leg_support
            kx,ky=knees.mean(0)
            ay=ankles[:,1].mean()
            def supported(x,y):
                strip=alpha[int(y+.20*d):int(y+1.45*d),max(0,int(x-.66*d)):int(x+.66*d)]
                return int((strip>115).sum())>.032*d*d
            if (s.hip+.9*d<ky<ay-.9*d and abs(kx-s.center)<1.6*d
                    and all(supported(x,y) for x,y in ankles)):
                s=replace(s,planted=True,foot_layer="legwear",ankle=float(ay),
                          knee_center=float(kx),knee_y=float(ky))
        if s.planted and knees is not None and ankles is not None:
            kx,ky=knees.mean(0)
            ay=ankles[:,1].mean()
            # A high boot can start well above the ankle. Do not lock the
            # shin at the boot's top edge if both ankle joints are inside
            # the boot material and the feet continue below them.
            shoe=getattr(self,"shoe_support",None)
            def boot_at(x,y):
                radius=max(1,int(d*.26))
                patch=shoe[int(y):int(y)+2*radius,max(0,int(x)-radius):int(x)+radius]
                return np.count_nonzero(patch>115)>1.2*radius**2
            boots=(s.foot_layer=="footwear" and shoe is not None and
                   s.ankle<ay<s.ankle+.24*(ay-s.hip) and
                   all(boot_at(x,y) for x,y in ankles))
            if (s.hip+.9*d<ky<ay-.9*d and (abs(ay-s.ankle)<1.35*d or boots) and
                    abs(kx-s.center)<1.6*d and (not s.hem or s.hem<ay-.3*d)):
                s=replace(s,knee_center=float(kx),knee_y=float(ky),ankle=float(ay))
                if hips is not None and self.pelvis_used:
                    joints=np.stack((hips,knees,ankles),axis=1)
                    dx,dy=np.diff(joints,axis=1).reshape(-1,2).T
                    if (dy>.72*d).all() and (np.abs(dx)<.85*dy).all():
                        chains=tuple(tuple(tuple(map(float,p)) for p in leg) for leg in joints)
                        s=replace(s,leg_axes=chains)
        return s

    def diagram(self,report):
        # Render a compact QA sheet from the exact coordinates consumed by the rig.
        from PIL import ImageDraw,ImageFont
        src=Image.open(self.ref).convert("RGBA")
        size=src.size
        paper=(246,244,241)
        canvas=Image.new("RGB",size,paper)
        canvas.paste(src,mask=src.getchannel("A"))
        heat=Image.fromarray(cv2.applyColorMap((self.depth*255).astype("uint8"),cv2.COLORMAP_INFERNO)[:,:,::-1])
        bg=Image.new("RGB",size,paper)
        bg.paste(heat,mask=src.getchannel("A"))
        out=Image.new("RGB",(1536,690),(21,29,46))
        draw=ImageDraw.Draw(out)
        def font(n):
            try:
                return ImageFont.truetype("C:/Windows/Fonts/malgunbd.ttf",n)
            except OSError:
                return ImageFont.load_default()
        x,y,w,h=cv2.boundingRect((np.asarray(src)[:,:,3]>90).astype("uint8"))
        def panel(pic,index,center,span,title,desc):
            u=24+index*504
            left,top=center-np.array([240,250])*span
            box=(left,top,left+480*span,top+500*span)
            frame=pic.transform((480,500),Image.Transform.EXTENT,tuple(box),
                                Image.Resampling.BICUBIC,fillcolor=paper)
            out.paste(frame,(u,83))
            draw.text((u,24),title,fill="white",font=font(26))
            draw.text((u,608),desc,fill=(204,222,244),font=font(18),spacing=6)
            def mark(points,color,closed=False):
                pts=[tuple(np.rint((p-np.array([left,top]))/span+[u,83]).astype(int)) for p in points]
                if len(pts)>1:
                    draw.line(pts+pts[:int(closed)],fill=(27,32,51),width=5)
                    draw.line(pts+pts[:int(closed)],fill=color,width=3)
                for cx,cy in pts:
                    draw.ellipse((cx-4,cy-4,cx+4,cy+4),fill=color,outline=(24,34,49),width=2)
            return mark
        labels=["얼굴 기준점","신체 관절","상대 깊이","눈 사이 거리","화면 양쪽 어깨 사이","밝을수록 카메라에 가까움","단일 원화에서 추정한 상대값"]
        if not hasattr(font(18),"path"):
            labels=["Face","Joints","Relative depth","Eye spacing","Shoulder span","Brighter is closer","Estimated from one view"]
        angles="  /  ".join(f"{report[key]:+.1f}°" for key in ("yaw","pitch","roll"))
        face=panel(canvas,0,self.eyes.mean(0),self.distance/145,labels[0],
                   f"{labels[3]}  {self.distance:.1f} px\nYaw  /  Pitch  /  Roll     {angles}")
        if self.face_ok:
            for start,end in ((0,5),(5,8),(8,11),(11,17),(17,23),(23,24),(24,28)):
                order=[start+i for i in (0,1,2,5,4,3)] if end-start==6 else range(start,end)
                face(self.m[list(order)],"#5af8e8",end-start in (4,6))
            face(self.eyes,"#ffbd53")
        center=np.array([x+w/2,y+h/2])
        span=max(w/464,h/484)
        width=self.lengths.get("shoulder_width")
        desc=f"{labels[4]}  {width:.1f} px" if width else ""
        if "torso" in self.lengths:
            desc+=f"\nTorso / face     {report['relative_to_head']['torso']:.2f}"
        body=panel(canvas,1,center,span,labels[1],desc)
        for side,c in zip("LR",("#51fae8","#ffbb54")):
            pts=self.points[side]
            for a,b in (("shoulder","elbow"),("elbow","wrist"),("shoulder","hip"),("hip","knee"),("knee","ankle")):
                if a in pts and b in pts:
                    body([pts[a],pts[b]],c)
        for k in ("shoulder","hip"):
            if all(k in pts for pts in self.points.values()):
                body([pts[k] for pts in self.points.values()],"#ffffff")
        panel(bg,2,center,span,labels[2],labels[5]+"\n"+labels[6])
        out.save(self.folder/"analysis.png")

    def report(self,p):
        face_height=2*p.surface.ry/(length(p.registration[0,:2]) if p.registration is not None else 1)
        report=dict(face_model="Anime HRNetV2",body_model=self.meta["pose"],depth_model=self.meta["depth"],
                    gpu_uuid=self.meta["gpu_uuid"],source_sha256=self.meta["source_sha256"],
                    landmarks_used=self.face_ok,face_confidence=self.face_conf,fit_error=self.fit_error,
                    roll=p.rest_roll,yaw=float(np.degrees(p.surface.yaw)),pitch=float(np.degrees(p.surface.pitch)),
                    eye_centers=self.eyes.tolist(),eye_spacing_px=self.distance,face_height_px=face_height,
                    joints=self.points,length_px=self.lengths,pelvis_used=self.pelvis_used,
                    relative_to_head={k:v/face_height for k,v in self.lengths.items()},
                    depth_range={k:[float(v.grid.min()),float(v.grid.max())] for k,v in self.reliefs.items()})
        (self.folder/"fit.json").write_text(json.dumps(report,indent=2),encoding="utf8")
        self.diagram(report)
        return report
