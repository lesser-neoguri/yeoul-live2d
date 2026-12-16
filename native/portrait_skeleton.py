"""Shared articulated pose space for the automatic portrait exporter."""
import numpy as np
from export import smooth, points
from portrait_garment import CHANNELS as CHEST, calibrate, side_skin, chest_physics

POSE = ("ParamBodyAngleX", "ParamBodyAngleZ", "ParamBreath", "ParamBodyAngleY",
        "ParamBodySway", "ParamBodyShift")
FOLLOW = ("ParamBodyRibLag", "ParamBodyHipLag")


def arm_fit(plate, skirt, stance, raised):
    """Fit a hanging arm or a hand supporting fabric from the opacity profile."""
    d = stance.unit
    y,x = np.nonzero(plate[:,:,3] > 125)
    if not len(y):
        return None
    top,bottom = np.percentile(y, [.5,99.5])
    length = bottom-top
    if length < 1.15*d:
        return None
    def axis(at):
        band = x[abs(y-at) < .16*d]
        return float(np.median(band if len(band) else x))
    shoulder = max(top, stance.neck+.26*d)
    contact = None
    end=stance.hem or getattr(stance,"fitted_end",None)
    if not raised and skirt is not None and end:
        # Only the distal part of a bent arm may pin the garment. A long
        # relaxed arm grazing the outside of a skirt is free to swing.
        mask = y > max(top+.70*length, bottom-.36*d)
        hand_x,hand_y=x[mask],y[mask]
        touches = skirt[hand_y,hand_x,3] > 112
        if (len(touches) and touches.mean() > .24 and
                bottom < end-.34*d and top < stance.hip):
            # Choose a real overlap pixel, even if the grip is crescent-shaped.
            px,py=hand_x[touches],hand_y[touches]
            i=np.argmin((px-np.median(px))**2+(py-np.median(py))**2)
            contact=[float(px[i]),float(py[i])]
    if raised:
        elbow = float(raised["elbow"][1])
        wrist = float(raised["wrist"][1])
    else:
        rows = np.linspace(top+.29*length,top+.79*length,32)
        profile = np.array([axis(row) for row in rows])
        # A bent arm becomes horizontal near the elbow. A straight arm
        # has no such turn, so use the midpoint of the two long bones.
        bends = np.abs(np.diff(profile))
        elbow = rows[np.argmax(bends)] if bends.max() > .27*d else top+.48*length
        wrist = bottom-min(.67*d,.18*length)
    return dict(shoulder=[axis(shoulder),float(shoulder)],
                elbow=[float(raised["elbow"][0]) if raised else axis(elbow),float(elbow)],
                wrist=[float(raised["wrist"][0]) if raised else axis(wrist),float(wrist)],
                tip=float(bottom),contact=contact,raised=bool(raised))


def spring(channels, length, variant, pendulum):
    group=pendulum(channels,length,variant)
    group["Input"]=[dict(Source=dict(Target="Parameter",Id="ParamBody"+axis),
                         Type="X", Weight=w, Reflect=True)
                    for axis,w in (("Shift",36),("AngleX",29),("AngleZ",24),("Sway",11))]
    for i, v in enumerate(group["Vertices"][1:]):
        v["Mobility"]=.84-.028*i+.012*variant
        v["Acceleration"]=1.24
    return group


def rotate(x,y,pivot,a):
    dx,dy=x-pivot[0],y-pivot[1]
    c,s=np.cos(a)-1.,np.sin(a)
    return x+c*dx-s*dy,y+s*dx+c*dy


def arm_skin(x,y,arm,side,d,roll,drive,delay,carried=False):
    """Two linked rotations. Keep the wrist constrained where it holds a hem."""
    sx,sy=arm["shoulder"]
    ex,ey=arm["elbow"]
    wx,wy=arm["wrist"]
    if "palm" in arm:
        from portrait_palm import bend
        return bend(x,y,arm,d,drive-.37*roll,delay)
    if "grip" in arm:
        from portrait_grip import transport
        turn=.10*drive+.047*delay-.032*roll
        return transport(x,y,arm,turn,-.65*turn,carried=carried)
    if arm.get("linked"):
        flex=1.-smooth(np.hypot(x-ex,y-ey)/arm["span"])
        return (x+d*flex*(.16*drive-.066*roll),
                y+d*flex*(.14*delay+.057*side*roll))

    if arm.get("touch"):
        # The hand follows the cheek, so take up slack at the elbow only.
        span=max(.6*d,min(np.hypot(sx-ex,sy-ey),np.hypot(wx-ex,wy-ey)))
        flex=1.-smooth(np.hypot(x-ex,y-ey)/span)
        return x+d*flex*(.15*drive-.07*roll),y+d*flex*(.11*delay+.05*side*roll)
    if arm["raised"]:
        # The elbow stays on the torso. Bend the forearm, then compensate
        # around the wrist so a plate and the hand under it stay level.
        reach=max(.9*d,ey-wy)
        free=smooth((ey-y)/(.75*reach))
        turn=(.156*drive+.075*delay-.048*roll)*free
        xx,yy=rotate(x,y,(wx,wy),-.80*turn*smooth((wy+.34*d-y)/(.5*d)))
        return rotate(xx,yy,(ex,ey),turn)
    span=max(arm["tip"]-sy,d)
    free=smooth((y-sy-.12*d)/max(.68*d,.26*span))
    if arm["contact"]:
        gx,gy=arm["contact"]
        # The elbow has slack while fingers and cloth share one exact anchor.
        radius=np.hypot(x-gx,y-gy)
        slack=free*smooth((radius-.57*d)/(.70*d))
        return (x+d*slack*(.18*drive-.094*roll),
                y+d*slack*(.15*side*roll-.15*delay))
    # A shoulder initiates the swing, then the forearm and relaxed wrist catch up.
    # On a sideways forearm a narrow horizontal transition can turn the
    # mesh inside out. Broaden the angular blend with the lever arm length.
    def bend(px,py,span):
        width=np.hypot(span,.78*(x-px))
        return smooth(.5+(y-py)/width)
    fore=bend(ex,ey,max(.55*d,.18*(wy-ey)))
    wrist=bend(wx,wy,max(.31*d,arm["tip"]-wy))
    free=bend(sx,sy+.32*d,max(.68*d,.26*span))
    xx,yy=rotate(x,y,(wx,wy),(-.24*delay+.057*side*roll)*wrist)
    xx,yy=rotate(xx,yy,(ex,ey),(-.103*roll-.21*delay-.041*drive)*fore)
    return rotate(xx,yy,(sx,sy),(.053*roll-.126*drive)*free)

def chest_fit(plate,stance):
    """Fit the upper garment between the shoulder seam and the waist."""
    if plate is None:
        return None
    d=stance.unit
    occupied=plate[:,:,3]>116
    yy,_=np.nonzero(occupied)
    if not len(yy):
        return None
    first,last=np.percentile(yy,[1,99.5])
    top=max(first,stance.neck+.35*d)
    if stance.collar:
        top=max(top,np.mean([v[1] for v in stance.collar.shoulders]))
    bottom=min(last,stance.waist+.14*d)
    span=bottom-top
    if span<.89*d:
        return None
    # Use the middle of each opaque row instead of the bounding box:
    # a loose sleeve can be much wider than the other one.
    samples=[]
    for y in range(round(top+.24*span),round(bottom-.12*span)):
        cols=np.flatnonzero(occupied[y])
        if len(cols)<.58*d:
            continue
        l,r=np.percentile(cols,[10,90])
        samples.append(((l+r)*.5,r-l))
    if len(samples)<.23*span:
        return None
    cx,width=np.median(samples,axis=0)
    if width<.72*d:
        return None
    return dict(x=float(cx),top=float(top),bottom=float(bottom),
                radius=float(np.clip(.55*width,.61*d,1.64*d)),
                scale=float(min(d,.45*span,.48*width)))


def chest_skin(x,y,fit,turn,breath,lag_x,lag_y):
    """The sternum, fabric and trim share a continuous, tapered surface."""
    u=(x-fit["x"])/fit["radius"]
    t=np.clip((y-fit["top"])/(fit["bottom"]-fit["top"]),0.,1.)
    weight=16.*t*t*(1.-t)**2*(1.-smooth((np.abs(u)-.54)/.58))
    if fit.get("region"):
        from portrait_thorax import field
        u,weight,_=field(x,y,fit)
    side=np.tanh(2.*u)
    # A shallow arc changes apparent width on a turn. Expansion is
    # tangential, with a small rise under the fabric during inhalation.
    dx=.122*turn*(1.-.46*u*u)+.055*breath*u+.173*lag_x
    dy=-.078*breath-.175*lag_y+.042*side*lag_x+.027*side*turn
    gain=fit.get("relief_gain",1.)
    return x+fit["scale"]*weight*dx*gain,y+fit["scale"]*weight*dy*(.48+.52*gain)





def long_panel(shirt,stance):
    """Detect substantial cloth below a planted pelvis, ignoring sparse tails."""
    if not stance.planted or shirt is None:
        return None
    d=stance.unit
    rows=np.count_nonzero(shirt[:,:,3]>130,axis=1)
    active=(np.arange(len(rows))>stance.hip+.30*d)&(rows>.31*d)
    if active.sum()<1.15*d:
        return None
    end=float(np.percentile(np.flatnonzero(active),99.))
    if end<stance.hip+1.63*d or end>stance.ankle+.62*d:
        return None
    return end


class Skeleton:
    def __init__(self, portrait, images, pieces, params, chains, pendulum, start):
        frame=portrait.body_frame
        self.s=frame.stance
        self.w,self.h=frame.w,frame.h
        self.start=start
        # Each surface stores a small set of controls. The child grids are
        # evaluated in painted space before the parent rotates the torso.
        self.grids=[]
        self.arms={}
        self.contacts=[]
        def grid(name,parent,keys,fn):
            index=start+len(self.grids)
            self.grids.append((name,parent,keys,fn))
            return index
        def inertia(label,keys,length,variant):
            for key in keys:
                params[key]=([-1.,0.,1.],0.)
            chains.append((label,spring(keys,length,variant,pendulum)))
        inertia("Ribs / pelvis",FOLLOW,2.05,-.38)
        base=grid("BodyStance",-1,POSE,self.world)
        core=grid("BodySpine",base,FOLLOW,self.spine)
        self.chest=chest_fit(images.get("topwear"),self.s)
        self.coat_end=long_panel(images.get("topwear"),self.s)
        self.garment_grid=core
        if self.coat_end is not None:
            params["ParamClothPower"]=([0.,100.],getattr(getattr(portrait,"options",None),"cloth_power",70))
            # Insert before the chest springs so upper front, overlap and
            # lining agree below the waist. The leg meshes stay on Knees.
            self.garment_grid=grid("CoatCarry",core,
                ("ParamBodySway","ParamBodyShift","ParamBodyAngleX","ParamClothPower"),self.carry_coat)
        chest=self.garment_grid
        if self.chest and not calibrate(self.chest,images,self.s,getattr(portrait,"structure",None)):
            self.chest=None
        if self.chest:
            chest_physics(params,chains,pendulum,self.chest)
            for j,side in enumerate("LR"):
                def local(x,y,a,b,label=side):
                    return side_skin(x,y,self.chest,label,a,b)
                chest=grid("Chest"+side,chest,CHEST[j*2:j*2+2],local)
            def upper(x,y,turn,breath):
                if self.chest.get("surface"):
                    # Yaw lives on the XYZ surface itself, never on the base.
                    from portrait_volume import section
                    u,w,_=section(x,y,self.chest)
                    w=w*(1.-smooth((abs(u)-.72)/.52))
                    w*=.48+.52*self.chest.get("relief_gain",1.)
                    return x+.021*self.s.unit*u*w*breath,y-.037*self.s.unit*w*breath
                return chest_skin(x,y,self.chest,turn/10.,breath,0.,0.)
            chest=grid("Chest",chest,("ParamBodyAngleX","ParamBreath"),upper)
        arm_ids={}
        grips={}
        linked=getattr(getattr(portrait,"structure",None),"linked",None)
        from portrait_hem import paired_hold, waist_hold
        holds,waist={},{}
        if not (linked or portrait.joints or getattr(portrait,"hands_behind",())):
            holds=paired_hold(images,self.s)
            if not holds:
                waist=waist_hold(images,getattr(portrait,"upper_backing",None),self.s,
                                 getattr(getattr(portrait,"structure",None),"arms",{}))
        for side,key,sign in (("L","handwear-r",-1),("R","handwear-l",1)):
            key=linked or key
            if key not in images:
                continue
            if getattr(getattr(portrait,"structure",None),"joined_hands",False):
                continue
            arm=arm_fit(images[key],images.get("bottomwear"),self.s,portrait.joints.get(side))
            if arm is None and linked:
                arm=dict(tip=float(np.nonzero(images[key][:,:,3]>110)[0].max()))
            if arm is None:
                continue
            fitted=getattr(portrait,"structure",None)
            if fitted and side in fitted.arms:
                measured=fitted.arms[side]
                arm["shoulder"]=measured["shoulder"]
                if side not in portrait.pose_spec.get("joints",{}):
                    arm.update(measured)
                    if arm.get("open_hand") and arm["contact"]:
                        arm["contact"]=None
                    if arm["touch"]:
                        arm.update(raised=True,contact=None,cheek=list(portrait.cheek_contacts[key][1]))
            joint=portrait.joints.get(side,{})
            if "grip" in joint:
                arm.update(grip=list(joint["grip"]),raised=True,contact=None,open_hand=False)
            elif key in getattr(portrait,"hands_behind",()):
                # The overlap is a hidden fill, not a hand pulling the fabric.
                arm.update(behind_skirt=True,contact=None)
                if key in getattr(portrait,"hands_behind_legs",()):
                    arm["behind_legs"]=True
            elif side in holds and not arm["raised"]:
                arm.update(contact=holds[side],open_hand=False)
            elif side in waist and not arm["raised"]:
                arm.update(contact=waist[side],contact_panel="topwear")
            self.arms[side]=arm
            if arm["contact"]:
                self.contacts.append(arm["contact"])
            pair=("ParamBodyArm"+side,"ParamBodyElbow"+side)
            reach=(arm["tip"]-arm["shoulder"][1])/self.s.unit
            inertia("Arm "+side,pair,float(np.clip(reach*.64,1.,3.4)),.29*sign)
            def swing(x,y,angle,a,b,p=arm,k=sign):
                return arm_skin(x,y,p,k,self.s.unit,angle/10.,a,b)
            parent=arm_ids.get("L",core) if linked else core
            if (not arm["raised"] and not arm["contact"] and reach>3.2 and
                    (arm.get("open_hand") or arm["shoulder"][1]<self.s.neck+1.35*self.s.unit) and
                    arm["tip"]<self.h-.24*self.s.unit):
                # A hanging arm crosses several trunk heights. Transport the
                # entire limb from its socket instead of shearing it at the hip.
                def socket(x,y,*pose,p=arm,k=sign):
                    return self.socket(x,y,p,k,*pose)
                parent=grid("Shoulder"+side,-1,POSE,socket)
            if arm.get("touch"):
                frame=portrait.body_frame
                def cheek(x,y,*pose,p=arm):
                    return self.cheek_socket(x,y,p,(frame.px,frame.py),*pose)
                parent=grid("Shoulder"+side,-1,POSE,cheek)
            arm_ids[side]=grid("Arm"+side,parent,("ParamBodyAngleZ",*pair),swing)
            if "grip" in arm:
                def hold(x,y,angle,a,b,p=arm,k=sign):
                    return arm_skin(x,y,p,k,self.s.unit,angle/10.,a,b,carried=True)
                grips[side]=grid("Grip"+side,parent,("ParamBodyAngleZ",*pair),hold)
        lower=core
        if self.s.planted:
            lower=grid("Knees",core,("ParamAngleY","ParamBodyAngleY","ParamBodySway"),self.knees)
        drape=core
        if self.s.hem:
            params["ParamClothPower"]=([0.,100.],getattr(getattr(portrait,"options",None),"cloth_power",70))
            # The ankle constraint belongs to the leg chains. Carry both
            # cloth layers out from the hip before adding the free swing.
            carrier=grid("ClothCarry",core,("ParamBodySway","ParamBodyShift","ParamBodyAngleX"),self.carry_skirt)
            drape=grid("ClothDrape",carrier,("ParamClothHem","ParamBodySway","ParamClothPower"),self.skirt)
        for p in pieces:
            if "ParamBodyAngleX" not in p["params"]:
                continue
            name=p["name"]
            controls=p["params"]
            parent=core
            if name=="bottomwearBack" and self.s.hem:
                parent=drape
            elif name in ("legwear","footwear","bottomwearBack") or (
                    name=="bottomwear" and self.s.trouser_legs):
                parent=lower
            elif "ParamClothHem" in controls:
                parent=drape
            elif (name.startswith(("topwear","neckwear")) or p.get("on_shirt")
                  or p.get("group")==("Accessory","Chest")):
                parent=chest
            side="R" if name==linked else p.get("limb")
            if side in arm_ids:
                parent=arm_ids[side]
                if side in grips and p.get("group")==("Accessory","Prop"):
                    parent=grips[side]
                arm=self.arms[side]
                if (arm.get("release") and not arm["raised"] and not arm["contact"]
                        and (name in ("handwear-r","handwear-l") or p.get("group")==("Accessory","Prop"))):
                    # Apply the rest angle on the actual limb, before animation.
                    # A canvas-wide wrist warp would rotate empty distant corners.
                    def released(xy,v,base=p["deform"],a=arm,k=-1 if side=="L" else 1):
                        vertices,alpha=base(xy,v)
                        x,y=vertices.T
                        wx,wy=a["wrist"]
                        wy+=.19*self.s.unit
                        reach=(.32*k*(x-wx)+.95*(y-wy))/self.s.unit
                        bend=a["release"]*smooth((reach+.48)/.85)
                        return np.column_stack(rotate(x,y,(wx,wy),bend)),alpha
                    p["deform"]=released
            p["parent"]=parent
            p["params"]=[k for k in controls if k not in (*POSE,"ParamAngleY","ParamClothHem")]
            p["cell"]=min(p["cell"],max(6,round(self.s.unit*.106)))
            p["body_grid"]=self.grids[parent-start][0]
        self.resolution=(int(np.clip(np.ceil(2.4*self.w/self.s.unit),32,72)),
                         int(np.clip(np.ceil(3.2*self.h/self.s.unit),40,96)))

    def report(self):
        return dict(self.s.report(),version=25,arms=self.arms,chest=self.chest,
                    neck_socket=getattr(self,"neck_socket",None),
                    fabric=getattr(self,"fabric",{}),
                    grids={k:list(axes) for k,_,axes,_ in self.grids})

    def ground(self,y):
        if not self.s.planted or not hasattr(self,"resolution"):
            return 1.
        # Keep both interpolated rows stationary below the contact line.
        step=self.h/self.resolution[1]
        return smooth((self.s.ankle-step-y)/max(1.,step))

    def world(self,x,y,turn,roll,breath,rise,sway,shift):
        dx,dy=self.s.offset(x,y,turn/10,roll/10,rise/10,breath,sway=sway,shift=shift)
        support=Skeleton.ground(self,y)
        dx,dy=dx*support,dy*support
        return (x+dx-self.w/2)/self.w, (self.h/2-y-dy)/self.w

    def cheek_socket(self,x,y,arm,neck,turn,roll,breath,rise,sway,shift):
        # A fingertip touching the head inherits the same global transform as
        # NeckPivot. Fade to the normal trunk field before reaching the elbow.
        px,py=neck
        ex,ey=arm["elbow"]
        cx,cy=arm["cheek"]
        axis=(cx-ex,cy-ey)
        t=((x-ex)*axis[0]+(y-ey)*axis[1])/max(1.,np.dot(axis,axis))
        mix=smooth((t-.08)/.60)
        angle=np.deg2rad(.32*roll+.55*sway+1.35*shift)
        rx,ry=rotate(x,y,neck,angle)
        args=(turn/10,roll/10,rise/10,breath)
        tx,ty=self.s.offset(px,py,*args,sway=sway,shift=shift)
        dx,dy=self.s.offset(x,y,*args,sway=sway,shift=shift)
        u=x+dx+mix*(rx+tx-x-dx)
        v=y+dy+mix*(ry+ty-y-dy)
        return (u-self.w/2)/self.w,(self.h/2-v)/self.w

    def socket(self,x,y,arm,side,turn,roll,breath,rise,sway,shift):
        sx,sy=arm["shoulder"]
        wx,wy=arm["wrist"]
        inputs=(turn/10.,roll/10.,rise/10.,breath)
        dx,dy=self.s.offset(sx,sy,*inputs,sway=sway,shift=shift)
        hx,_=self.s.offset(wx,self.s.hip,*inputs,sway=sway,shift=shift)
        # Allow more clearance on the outside of a turn. On the inside
        # the hanging wrist follows the hip instead of crossing the torso.
        gap=(dx-hx)*side
        lean=np.arctan2((dx-hx)*(.32 if gap>0 else .91),max(self.s.unit,wy-sy))
        px,py=rotate(x,y,(sx,sy),lean)
        return (px+dx-self.w/2)/self.w,(self.h/2-py-dy)/self.w

    def spine(self,x,y,rib,hip):
        d=self.s.unit
        t,s,_,support=self.s.bands(y)
        axis=self.s.rib_center+(self.s.center-self.s.rib_center)*s
        u=1.8*np.tanh((x-axis)/(1.8*d))
        # A continuous bend with no residual offset at the head socket.
        ribs=smooth((t-.015)/.42)*(1.-smooth((t-.42)/.54))
        lag=hip+.63*rib
        dx=.095*ribs*rib+.19*s*lag
        dy=u*(.012*ribs*rib-.017*s*lag)
        support=support*Skeleton.ground(self,y)
        return x+d*support*dx,y+d*support*dy

    def knees(self,x,y,pitch,rise,sway):
        d=self.s.unit
        _,_,z,_=self.s.bands(y)
        # Attenuate once at the ankle. The stance already anchors the feet.
        flex=16*z*z*(1-z)**2*smooth((.94-z)/.12)*Skeleton.ground(self,y)
        side=np.tanh(1.7*(x-self.s.knee_center)/d)
        bow=smooth((min(-pitch/30.,-rise/10.)-.13)/.58)
        # During weight transfer the unloaded knee has more travel. Keep
        # the compression small where the two legs meet in projection.
        free=.5*(abs(sway)-side*sway)
        dx=.12*side*bow+.077*sway-.051*side*free
        dy=.105*bow+.051*free-.019*side*sway
        return x+d*flex*dx,y+d*flex*dy

    def carry_coat(self,x,y,sway,shift,turn,power):
        """Transfer the hip sweep to a long coat while both boots stay planted."""
        s=self.s
        d=s.unit
        span=self.coat_end-s.hip
        t=smooth((y-s.hip)/max(1.5*d,.85*span))
        _,_,_,support=s.bands(y)
        # Only the lost hip support is restored at zero fabric power.
        t=t*(.72*(1.-support)+1.13*(power/100.)*min(1.,span/(3.4*d)))
        for gx,gy in self.contacts:
            t*=smooth((np.hypot(x-gx,y-gy)-.55*d)/(1.3*d))
        return x+d*t*(.57*sway+.27*shift+.023*turn),y

    def carry_skirt(self,x,y,sway,shift,turn):
        """Restore the hip translation attenuated by the planted foot.

        Only compensate below the hip and only for a free hanging panel.
        Pin the same points used by the arm and fabric solvers at a grip.
        """
        s=self.s
        d=s.unit
        _,_,_,support=s.bands(y)
        weight=(1.-support)*smooth((y-s.hip)/(1.16*d))
        for gx,gy in self.contacts:
            weight*=smooth((np.hypot(x-gx,y-gy)-.58*d)/d)
        travel=.59*sway+.26*shift+.022*turn
        return x+d*weight*travel,y

    def skirt(self,x,y,lag,sway,power=70.):
        d=self.s.unit
        span=self.s.hem-self.s.hip
        edge=smooth((y-self.s.hip)/span)
        for gx,gy in self.contacts:
            edge*=smooth((np.hypot(x-gx,y-gy)-.58*d)/1.0/d)
        u=2.*np.tanh((x-self.s.center)/(2*d))
        reach=min(1.,span/(2.6*d))*(power/100.)
        return (x+d*reach*edge*(.39*lag+.83*sway),
                y-d*reach*edge*(.155*lag*u+.095*sway*u+.082*abs(lag)))

    def keyform(self,index,x,y,values):
        name,parent,_,deform=self.grids[index]
        px,py=deform(x,y,*values)
        if name.startswith("Arm") or name in ("ClothDrape","ClothCarry","CoatCarry"):
            # A high elbow or a short skirt at a hand anchor can reverse
            # a local patch. Bound the gradient of the displacement on
            # both axes. This bound is preserved by keyframe blending.
            rows,cols=self.resolution[1]+1,self.resolution[0]+1
            delta=np.stack([px-x,py-y],axis=-1).reshape(rows,cols,2)
            dx=np.linalg.norm(np.diff(delta,axis=1),axis=-1)*(cols-1)/self.w
            dy=np.linalg.norm(np.diff(delta,axis=0),axis=-1)*(rows-1)/self.h
            stretch=np.hypot(np.maximum(dx[1:],dx[:-1]),np.maximum(dy[:,1:],dy[:,:-1])).max()
            if stretch>.72:
                px,py=x+(.72/stretch)*(px-x),y+(.72/stretch)*(py-y)
        if parent<0:
            return points(px,py)
        return points(px/self.w,py/self.h)
