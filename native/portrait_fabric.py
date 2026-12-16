"""Secondary motion in garment rest space. Maps are evaluated once per ArtMesh.
The pose hierarchy transports the skeleton. Relative cloth offsets are applied
before that transport so hems and cuffs stay attached through a turn.
"""
import cv2
import numpy as np
from export import smooth


def sleeve_ease(piece, arm, d):
    """Estimate room around the elbow and cuff, in the arm's local axes."""
    y, x = np.nonzero(piece["rgba"][:, :, 3] > 110)
    if len(x) < 12 or d < 1:
        return 0.
    points = np.column_stack((x+piece["x"], y+piece["y"]))
    s, e, w = (np.asarray(arm[k], float) for k in ("shoulder", "elbow", "wrist"))
    def widths(start, end):
        bone = end-start
        length = np.linalg.norm(bone)
        if length < .35*d:
            return []
        tangent = bone/length
        pos = (points-start)@tangent/length
        offset = (points-start)@[-tangent[1], tangent[0]]/d
        sizes = []
        for center in (.18, .4, .6, .8):
            cross = offset[np.abs(pos-center) < .09]
            if len(cross) >= max(8, .025*d*d):
                lo, hi = np.percentile(cross, [3, 97])
                if hi-lo > .20:
                    sizes.append(hi-lo)
        return sizes
    upper = widths(s, e)
    # In a folded pose a returning hand can cross the cap a second time.
    # Only the upper arm is represented on the recovered cap.
    cap = piece["name"].startswith("ClothSleeveCap")
    lower = [] if cap else widths(e, w)
    available = lower or upper
    if not available:
        return 0.
    opening = float(np.percentile(available, 70))
    flare = opening/max(.6, float(np.median(upper))) if upper and lower else 1.
    loose = max((opening-.94)/.54, (flare-1.06)/.49)
    return round(float(smooth(loose)), 4)


def _chain(region,span,params,chains,pendulum,delay=60,ease=0.):
    keys=["ParamCloth"+region+suffix for suffix in ("Drive","Tip")]
    for key in keys:
        params[key]=([-1.,0.,1.],0.)
    group=pendulum(keys,float(np.clip(.52*span,.72,3.0)),.1)
    inputs=[("BodyShift",32),("BodySway",23),("BodyAngleX",31),("BodyAngleZ",-14)]
    sleeve = region.startswith("Sleeve")
    if sleeve:
        # Keep the shoulder planted. A loose sleeve follows its own arm
        # after the spine and has a longer, softer second link at the cuff.
        side = region[-1]
        inputs = [("BodyShift", 30), ("BodyAngleX", 21), ("BodyAngleZ", -16),
                  ("BodySway", 14), ("BodyAngleY", 10 if side=="L" else -10)]
        source = next((k+side for k in ("Gesture","BodyArm") if "Param"+k+side in params), None)
        if source:
            inputs.append((source, 9))
        else:
            inputs[0] = ("BodyShift", 39)
    group["Input"]=[dict(Source=dict(Target="Parameter",Id="Param"+k),
                         Type="X",Weight=abs(w),Reflect=w>0) for k,w in inputs]
    # The step size in Cubism is proportional to Delay. To lengthen the
    # response soften the second link, without decoupling the waistband.
    fall=float(smooth((span-.85)/4.1))
    tuning=(delay-60.)/100.
    length=(4.05+.81*fall)*(1.20+.66*ease if sleeve else 1.)
    y=0.
    for i,link in enumerate(group["Vertices"][1:]):
        radius=length*(.80 if i else 1.)
        y+=radius
        link.update(Radius=radius,Position=dict(X=0.,Y=y),
                    Delay=(.83-.18*i-.057*ease if sleeve else .92-.17*i)-(.09+.15*i)*tuning,
                    Mobility=.744+.048*i+.062*tuning+.012*fall+(.035+.042*ease if sleeve else 0.),
                    Acceleration=(1.92-.99*i)*((.86-.18*ease if sleeve else 1.)-.31*tuning))
    chains.append(("Fabric "+region,group))
    return keys


def _skin_color(face):
    p=face[face[:,:,3]>185,:3].astype(float)
    if len(p)<20:
        return None
    # Robust colour of the face plate excluding outlines and specular white.
    p=p[(p[:,0]>p[:,2]+5)&(p[:,0]>p[:,1])&(p.mean(1)>70)]
    return np.median(p,axis=0) if len(p)>15 else None


def _skin(rgb,sample):
    rgb=rgb.astype(np.float32)
    if sample is None:
        return np.zeros(rgb.shape[:2],bool)
    gain=np.clip((rgb@sample)/(sample@sample),.55,1.17)
    delta=np.linalg.norm(rgb-gain[:,:,None]*sample,axis=2)
    return (delta<25)&(rgb[:,:,0]-rgb[:,:,2]>6)&(rgb[:,:,0]>rgb[:,:,1])


def cuff_evidence(rgb,solid,x,y,arm,d,skin):
    """Distinguish ivory sleeves from bare arms using a wrist cross-section.

    A pale shirt can have the same brightness and similar RGB as the face.
    Require a sustained change of chroma along the forearm, and a physical
    boundary (a narrowing or a line crossing the interior of the cuff).
    """
    ex,ey=arm["elbow"]
    wx,wy=arm["wrist"]
    length=max(1.,np.hypot(wx-ex,wy-ey))
    t=((x-ex)*(wx-ex)+(y-ey)*(wy-ey))/length**2
    across=np.abs((x-ex)*(wy-ey)-(y-ey)*(wx-ex))/length
    interior=solid&(across<.92*d)
    armzone=interior&(t>.18)&(t<.78)
    handzone=interior&(t>1.13)&(t<1.48)
    if min(armzone.sum(),handzone.sum())<max(.07*d*d,10):
        return False
    def chroma(data):
        return (data[:,:2]-data[:,1:])/np.maximum(48.,data.mean(1,keepdims=True))
    upper=chroma(rgb[armzone])
    lower=chroma(rgb[handzone])
    face=chroma(np.array(skin,dtype=float).reshape(1,3))[0]
    palm=np.median(lower,axis=0)
    # Use both red-green and green-blue changes. This also permits
    # portraits with cool lighting and shaded hands.
    difference=np.linalg.norm(np.median(upper,axis=0)-palm)
    if difference<.058 or np.linalg.norm(face-palm)>.13:
        return False
    if np.mean(np.linalg.norm(upper-palm,axis=1)>.042)<.69:
        return False
    width_ratio=(armzone.sum()/.60)/(handzone.sum()/.35)
    # A narrow line across the inside of the sleeve corroborates a cuff.
    c=interior&(t>.72)&(t<1.14)&(across<.22*d)
    bins=np.floor((t[c]-.72)*length/max(1.,.035*d)).astype(int)
    light=rgb.mean(2)
    dark=light[c]<min(np.median(light[handzone]),np.median(light[armzone]))-32
    line=np.bincount(bins,weights=dark.astype(float))
    area=np.bincount(bins)
    peak=np.any((line>np.maximum(3.,area*.34))&(area>.17*d))
    return bool((peak and width_ratio>1.12) or (width_ratio>1.43 and difference>.076))


def sleeve_boundary(rgba,solid,palm,x,y,arm,d,skin):
    """Estimate a cuff along the two bones, not from individual skin pixels.

    A painted crease is often as peach as a hand. Even a very large connected
    colour mask can be wrong on an ivory coat. Sample the *whole section*
    across the bone and look for a sustained change towards the wrist.
    """
    sx,sy=arm["shoulder"]
    ex,ey=arm["elbow"]
    wx,wy=arm["wrist"]
    arm_len=max(np.hypot(ex-sx,ey-sy),1.)
    fore=max(np.hypot(ex-wx,ey-wy),1.)
    along=lambda u,v,vx,vy,length: np.clip(((x-u)*vx+(y-v)*vy)/length,0.,length)
    upper=along(sx,sy,ex-sx,ey-sy,arm_len)
    lower=along(ex,ey,wx-ex,wy-ey,fore)
    a=np.hypot(x-sx-upper*(ex-sx)/arm_len,y-sy-upper*(ey-sy)/arm_len)
    b=np.hypot(x-ex-lower*(wx-ex)/fore,y-ey-lower*(wy-ey)/fore)
    progress=np.where(a<b,upper,arm_len+lower)
    # Keep the wrist and small extremities on the arm even with bad tracking.
    rgb=rgba[:,:,:3].astype("float32")
    red=rgb[:,:,0]-rgb[:,:,2]
    hand=palm&solid&_skin(rgb,skin)
    tone=float(np.median(red[hand])) if hand.sum()>.045*d*d else float(skin[0]-skin[2])
    threshold=max(9.,min(tone*.65,(skin[0]-skin[2])*.82))
    bare=_skin(rgb,skin)&(red>=threshold)
    count=int(np.clip(round((arm_len+fore)/(.24*d)),8,52))
    index=np.minimum(count-1,(progress*count/(arm_len+fore)).astype(int))
    ids=index[solid]
    total=np.bincount(ids,minlength=count)
    coverage=np.bincount(index[bare&solid],minlength=count)/np.maximum(total,1)
    # Isolated light folds, sleeve lining and cuff highlights are not joints.
    wide=total/np.maximum(1.,(arm_len+fore)/count)
    skin_band=(coverage>.61)&(wide<1.36*d)
    if (bare&solid).sum()>.55*solid.sum() and cuff_evidence(rgb,solid,x,y,arm,d,skin):
        return palm
    if (bare&solid).sum()>.82*solid.sum():
        return np.ones_like(solid)
    scores=np.where(total>max(3,.018*d*d),np.where(skin_band,1.,-1.55),0.)
    scores[-1]=0.
    suffix=np.cumsum(scores[::-1])[::-1]
    start=int(np.argmax(suffix))
    # A short bare stretch by the hand is covered by the palm guard already.
    if suffix[start]<1.9:
        return palm
    return palm|(progress>=start*(arm_len+fore)/count)


def sleeve(piece,arm,side,d,skin,other=None):
    """Separate a sleeve from its hand without moving a wrist, grip or prop."""
    if arm.get("touch") or skin is None:
        return None
    rgba=piece["rgba"]
    solid=rgba[:,:,3]>110
    if solid.sum()<.25*d*d:
        return None
    h,w=solid.shape
    y,x=np.mgrid[:h,:w]
    x=x+piece["x"]
    y=y+piece["y"]
    sx,sy=arm["shoulder"]
    ex,ey=arm["elbow"]
    wx,wy=arm["wrist"]
    dist=np.hypot(x-wx,y-wy)/d
    fore=np.hypot(wx-ex,wy-ey)
    end=((x-wx)*(wx-ex)+(y-wy)*(wy-ey))/max(1.,fore*d)
    folded=(sx-wx)*(wx-ex)+(sy-wy)*(wy-ey)>-.45*fore*d
    palm=(dist<.66)|((end>-.21)&((dist<1.36) if folded else True))
    if arm.get("contact"):
        gx,gy=arm["contact"]
        palm|=np.hypot(x-gx,y-gy)<.68*d
    if other:
        ox,oy=other["elbow"]
        tx,ty=other["wrist"]
        palm|=np.hypot(x-tx,y-ty)<1.09*d
        palm|=np.hypot(x-ex,y-ey)+.14*d>np.hypot(x-ox,y-oy)
    if (solid&palm).sum()<.055*d*d or fore<.54*d:
        return None
    blocked=sleeve_boundary(rgba,solid,palm,x,y,arm,d,skin)
    blocked&=rgba[:,:,3]>12
    distance=cv2.distanceTransform((~blocked).astype("uint8"),cv2.DIST_L2,5)
    cloth=distance>.115*d
    if distance[solid].max()<.61*d:
        return None
    if (solid&cloth).sum()<max(.28*d*d,(.052 if other else .19)*solid.sum()):
        return None
    # Use matching rest-space mesh cells on both sides. Leave an opaque
    # underlap beneath the cut, preserving the original outer transparency.
    front=rgba.copy()
    front[~cloth,3]=0
    under=rgba.copy()
    inner=distance>.21*d
    under[inner|((rgba[:,:,3]<255)&cloth),3]=0
    fabric=dict(piece,name="ClothSleeve"+side,rgba=front,group=("Clothing","Sleeves"))
    piece.update(rgba=under,group=("Body","Arms"))
    px,py=piece["x"],piece["y"]
    def field(x,y):
        ix=np.clip(np.rint(x-px).astype(int),0,w-1)
        iy=np.clip(np.rint(y-py).astype(int),0,h-1)
        free=smooth((distance[iy,ix]/d-.43)/.78)
        # A wide sleeve cap can sit over half an eye-spacing outside the
        # socket. Distance to the joint alone made that sewn edge flutter.
        # Measure release down the humerus and keep a returning wrist free.
        upper=max(.42*d,np.hypot(ex-sx,ey-sy))
        along_bone=((x-sx)*(ex-sx)+(y-sy)*(ey-sy))/upper
        radial=np.hypot(x-sx,y-sy)
        release=np.maximum(along_bone,radial-.68*d)
        shoulder=smooth((release-.16*d)/min(.83*d,.72*upper))
        along=np.clip(((x-ex)*(wx-ex)+(y-ey)*(wy-ey))/fore**2,0.,1.)
        normal=np.clip(((x-ex)*(wy-ey)-(y-ey)*(wx-ex))/(fore*d),-1.,1.)
        # The forearm turns inside the sleeve. Give the outer edge a longer
        # lever, with a second fold arriving later toward the cuff.
        strength=d*free*shoulder
        a=strength*(.31+.19*along)
        b=strength*(.094+.142*along)
        return (a,a*(.31*normal+.14)),(b,b*(.41*normal-.23))
    return fabric,field


def _pin(x,y,contacts,d):
    weight=np.ones_like(x,dtype=float)
    for gx,gy in contacts:
        weight*=smooth((np.hypot(x-gx,y-gy)/d-.59)/1.42)
    return weight


def panel(stance,contacts,end,rear=False):
    d=stance.unit
    span=max(end-stance.waist,1.1*d)
    freedom=min(1.,span/(3.6*d))
    def field(x,y):
        u=np.tanh((x-stance.center)/(1.67*d))
        t=np.clip((y-stance.waist)/span,0.,1.)
        free=_pin(x,y,contacts,d)*smooth((t-.04)/.96)
        if stance.planted and not getattr(stance,"free_panel",False):
            free*=smooth((stance.ankle-y)/(.82*d))
        # Preserve the waist. Let a travelling diagonal fold reach the two
        # corners at different times. The back panel trails the front.
        phase=smooth((t-.27-.12*u)/.62)
        swing=free*freedom*d
        a=swing*(1.86 if rear else 1.58)*(.87+.13*u*u)
        b=swing*phase*(.58 if rear else .37)
        return (a,-a*.42*u),(b,b*(.32*u-.21*np.cos(4.1*u)))
    return field


def bodice(s,fit,end,contacts,carried_hem=False):
    d=s.unit
    r=fit["radius"] if fit else max(.72*d,(s.shoulder_span or 2.*d)*.45)
    cx=fit["x"] if fit else s.rib_center
    c=np.mean([p["compliance"] for p in fit["sides"].values()]) if fit else .48
    def field(x,y):
        t=np.clip((y-s.neck)/max(d,s.waist-s.neck),0.,1.)
        u=np.tanh((x-cx)/r)
        side=smooth((np.abs(u)-.42)/.56)
        # Suppress contact at the collar and fitted waistband. A coat or
        # apron extending below the pelvis gains clearance as it falls.
        rib=16*t*t*(1-t)**2
        waist=s.waist
        if fit and fit.get("region"):
            region=fit["region"]
            waist=max(waist,region["y"]+region["half_height"])
        loose=smooth((y-waist)/max(1.25*d,end-waist))
        skirt=min(1.,max(0.,end-s.waist)/(3.4*d))
        free=d*_pin(x,y,contacts,d)
        if s.planted:
            free*=smooth((s.ankle-y)/(.84*d))
        # A long coat also receives the body's lateral sweep through the
        # carrier. Leave the soft tip response, avoid adding the full throw twice.
        follow=.72 if carried_hem else 1.
        a=free*((.055+.17*side)*rib*(.73+.37*c)+1.96*loose*skirt*follow)
        b=free*((.042+.095*side)*rib*t+.81*loose**2*skirt*follow)
        if fit and fit.get("surface"):
            # Fitted cloth follows the projected cap. Loose cloth can still
            # swing below the waist, but should not heave the shoulder seam.
            carried=.12+.88*loose
            a,b=a*carried,b*carried
        vertical=smooth((end-y)/(.63*d)) if s.cropped else 1.
        return (a,vertical*a*(-.31*u+.10)),(b,vertical*b*(.5*u-.12))
    return field


def cord_field(piece,body,d,contacts):
    """A lead follows the same parent as the shirt, with slack in its span."""
    top=piece["y"]
    span=max(d,piece["rgba"].shape[0])
    def field(x,y):
        (dx,dy),(ex,ey)=body(x,y)
        s=np.clip((y-top)/span,0.,1.)
        ease=np.sin(np.pi*s)**2*_pin(x,y,contacts,d)
        return ((dx+.17*d*ease,dy+.028*d*ease),
                (ex+.12*d*ease*s,ey-.015*d*ease))
    return field


def bounded_modes(mesh,modes):
    """Bound the change of tangent on every triangle, including grip boundaries.
    The two independent inputs live in [-1,1]. The four corners bound the norm
    over that square, including all linearly interpolated parameter values.
    """
    tri=mesh.indices.reshape(-1,3)
    def edges(data):
        points=data[tri]
        return points[:,1:]-points[:,:1]
    inverse=np.linalg.inv(edges(mesh.verts))
    a,b=modes
    peak=max(float(np.linalg.norm(inverse@edges(direction),axis=(1,2)).max())
             for direction in (a+b,a-b))
    factor=.73/max(.73,peak)
    return [value*factor for value in modes],factor


def _bind(piece,field,keys,d):
    base=piece.get("deform")
    piece["params"]=[*piece["params"],*keys,"ParamClothPower"]
    piece["cell"]=min(piece["cell"],max(4,round(d*.106)))
    def prepare(mesh):
        modes=[np.column_stack(mode) for mode in field(*mesh.verts.T)]
        offsets,limit=bounded_modes(mesh,modes)
        # A split coat can occupy three different draw depths, each with a
        # different set of pruned triangles. They still share one warp gain.
        piece["cloth_limit"]=float(limit)
        def cloth(xy,values):
            pos,alpha=base(xy,values) if base else (xy,1.)
            delta=offsets[0]*values[keys[0]]+offsets[1]*values[keys[1]]
            power=values["ParamClothPower"]*.01*piece["cloth_limit"]/limit
            return pos+delta*power,alpha
        piece["deform"]=cloth
        return float(limit)
    piece["prepare_cloth"]=prepare


def seat_sleeve(arm,hand,sleeve,shirt,reference,x,y,d):
    """Put a real overlap on the shoulder side of a folded forearm.

    A very short projected forearm can bring the protected palm radius into
    the upper sleeve. Lifting all of it over the coat would expose an unseen
    triangle. Return just that overlap to the matching sleeve, preserving its
    geometry and a shared opaque underlap instead of erasing the fragment.
    """
    if (hand["rgba"].shape!=sleeve["rgba"].shape or
            (hand["x"],hand["y"])!=(sleeve["x"],sleeve["y"])):
        return 0
    wx,wy=arm["wrist"]
    sx,sy=arm["shoulder"]
    gx,gy=arm["grip"]
    reach=np.hypot(sx-wx,sy-wy)
    if reach<.65*d:
        return 0
    a=hand["rgba"]
    b=sleeve["rgba"]
    along=((x-wx)*(sx-wx)+(y-wy)*(sy-wy))/reach
    free=(along>.48*d)&(np.hypot(x-gx,y-gy)>.72*d)
    shared=(a[:,:,3]>12)&(shirt[:,:,3]>9)&free
    if not shared.any():
        return 0
    pigment=reference[:,:,:3].astype(np.int16)
    difference=np.abs(pigment-a[:,:,:3]).mean(2)-np.abs(pigment-shirt[:,:,:3]).mean(2)
    opaque=(a[:,:,3]>190)&(shirt[:,:,3]>180)&(reference[:,:,3]>204)
    count,labels,stats,_=cv2.connectedComponentsWithStats(shared.astype(np.uint8))
    move=np.zeros_like(shared)
    for i in range(1,count):
        if stats[i,4]<max(12,.018*d*d):
            continue
        region=labels==i
        confident=region&opaque
        # A foreshortened elbow leaves a thin wedge. The correctly
        # painted one-pixel seam can then account for a large fraction
        # of the overlap. Require the shirt to win by a clear ratio.
        wins=np.count_nonzero(difference[confident]>5.)
        losses=np.count_nonzero(difference[confident]<-8.)
        if (np.sum(confident)<.45*stats[i,4] or
                wins<.55*np.sum(confident) or wins<3.5*losses or
                (region&(b[:,:,3]>100)).sum()<max(3,.025*stats[i,4])):
            continue
        move|=region
    if not move.any():
        return 0
    # Both grids have zero extra sleeve swing at this split. Retain an
    # underlap on the sleeve side, giving the shirt its original curved edge.
    extend=cv2.distanceTransform((~move).astype(np.uint8),cv2.DIST_L2,5)
    extra=(extend<max(2.,.073*d))&(a[:,:,3]==255)
    use=(move|extra)&(a[:,:,3]>b[:,:,3])
    b[use]=a[use]
    a[move,3]=0
    return int(move.sum())


def contact_order(rig,images,pieces,reference):
    """Let a hand rest over a jacket even when its shoulder sits below it."""
    if reference is None or "topwear" not in images:
        return
    d=rig.s.unit
    for side,arm in rig.arms.items():
        grip=arm.get("grip")
        if arm.get("linked") or arm.get("touch"):
            continue
        if grip is None and (not arm.get("contact") or arm.get("raised")):
            continue
        name="handwear-"+("r" if side=="L" else "l")
        hand=next((p for p in pieces if p["name"]==name),None)
        if hand is None or hand.get("body_grid")!="Arm"+side:
            continue
        if hand["params"] and not (grip is not None and hand["params"]==["ParamGesture"+side]):
            continue
        last=max((i for i,p in enumerate(pieces) if p["name"].startswith("topwear")
                  or p.get("flex_cord")),default=-1)
        if last<=pieces.index(hand):
            continue
        rgba=hand["rgba"]
        h,w=rgba.shape[:2]
        x,y=hand["x"],hand["y"]
        shirt=images["topwear"][y:y+h,x:x+w]
        ref=reference[y:y+h,x:x+w]
        if shirt.shape!=rgba.shape or ref.shape!=rgba.shape:
            continue
        # Measure against the source in body coordinates, not the levelled face.
        wx,wy=arm["wrist"]
        ex,ey=arm["elbow"]
        reach=np.hypot(wx-ex,wy-ey)
        if reach<.45*d:
            continue
        yy,xx=np.ogrid[y:y+h,x:x+w]
        t=((xx-wx)*(wx-ex)+(yy-wy)*(wy-ey))/reach
        overlap=(rgba[:,:,3]>20)&(shirt[:,:,3]>20)
        distal=overlap&(t>-.28*d)&(np.hypot(xx-wx,yy-wy)<1.65*d)
        visible=distal&(rgba[:,:,3]>170)&(shirt[:,:,3]>120)&(ref[:,:,3]>190)
        def error(part):
            return np.abs(part[visible,:3].astype(np.int16)-ref[visible,:3]).max(axis=1)
        finger,coat=error(rgba),error(shirt)
        wins=(finger<42)&(finger+12<coat)
        if wins.sum()<max(12,.012*d*d,.42*len(finger)) or wins.sum()<2*(coat+12<finger).sum():
            continue
        # The sleeve simulator often already carries the shoulder. Reuse
        # its cut if the remaining hand has no painted pixels at the socket.
        # The contact is a free-moving prop, not a constraint on the coat.
        upper=next((p for p in pieces if p["name"]=="ClothSleeve"+side),None)
        if grip is not None and upper is not None:
            sx,sy=arm["shoulder"]
            socket=np.hypot(xx-sx,yy-sy)<max(.75*d,.52*np.hypot(sx-ex,sy-ey))
            if not np.any(socket&(rgba[:,:,3]>40)):
                held=seat_sleeve(arm,hand,upper,shirt,ref,xx,yy,d)
                if held:
                    rig.fabric.setdefault("seated_sleeves",{})[side]=held
                pieces.remove(hand)
                pieces.insert(last,hand)
                rig.fabric.setdefault("front_hands",[]).append(side)
                continue
        # Look for a clear strip in the forearm. A cut across a shared
        # silhouette would expose a hard line as the sleeve rotates.
        margin=max(2.,.09*d)
        shared=t[overlap]
        cut=next((c for c in np.linspace(-.32*reach,-.82*reach,24)
                  if c<-.28*d and np.min(np.abs(shared-c))>margin),None)
        if cut is None:
            continue
        # Keep the registered grip on the distal mesh used by the motion test.
        gx,gy=grip if grip is not None else arm["contact"]
        if ((gx-wx)*(wx-ex)+(gy-wy)*(wy-ey))/reach<=cut+margin:
            continue
        front=t>=cut
        if not (overlap&~front).any():
            pieces.remove(hand)
            pieces.insert(last,hand)
        else:
            # Reuse the original arm grid. One opaque row overlaps at the
            # cut and the antialiased outline belongs to exactly one piece.
            tip=rgba.copy()
            tip[~front,3]=0
            rgba[front&((t>cut+1.5)|(rgba[:,:,3]<255)),3]=0
            left,top,width,height=cv2.boundingRect(tip[:,:,3])
            patch=dict(hand,name="ContactHand"+side,group=("Body","Arms"),
                       x=x+left,y=y+top,rgba=tip[top:top+height,left:left+width].copy())
            pieces.insert(last+1,patch)
        rig.fabric.setdefault("front_hands",[]).append(side)


def bind(rig,images,pieces,params,chains,pendulum,options=None,caps=None):
    from portrait_options import PortraitOptions
    options=options or PortraitOptions()
    s=rig.s
    d=s.unit
    skin=_skin_color(images["face"])
    cloth=dict(channels={},meshes={},sleeves=[],limits={},power=options.cloth_power,
               delay=options.cloth_lag)
    def attach(p,region,field,span,arm=None):
        if region not in cloth["channels"]:
            params["ParamClothPower"]=([0.,100.],options.cloth_power)
            ease = sleeve_ease(p, arm, d) if arm else 0.
            if arm:
                cloth.setdefault("sleeve_ease", {})[region[-1]] = ease
            cloth["channels"][region]=_chain(region,span,params,chains,pendulum,options.cloth_lag,ease)
        _bind(p,field,cloth["channels"][region],d)
        cloth["meshes"][p["name"]]=region
    def extent(key,minimum):
        if key not in images:
            return minimum
        y=np.nonzero(images[key][:,:,3]>98)[0]
        return float(np.percentile(y,99.8)) if len(y) else minimum
    upper=extent("topwear",s.waist)
    lower=extent("bottomwear",s.waist)
    back=extent("bottomwearBack",lower)
    for p in pieces.copy():
        name=p["name"]
        if not p.get("body_grid") or name=="topwearLining":
            continue
        if name in ("legwear","footwear","neck"):
            p["group"]=("Body","Base")
        if name in ("handwear-l","handwear-r","handwear"):
            linked=rig.arms.get("L",{}).get("linked")==name
            for side in ("LR" if linked else [p.get("limb")]):
                arm=rig.arms.get(side)
                if not arm or len(p["params"])>1:
                    continue
                other=rig.arms["R" if side=="L" else "L"] if linked else None
                if caps and side in caps and not linked:
                    import portrait_sleeves
                    patch,field,span=portrait_sleeves.insert(pieces,p,rig,arm,side,caps[side])
                    attach(patch,"Sleeve"+side,field,span,arm)
                    cloth["sleeves"].append(side)
                    continue
                split=sleeve(p,arm,side,d,skin,other)
                if split:
                    fabric,field=split
                    p["cell"]=min(p["cell"],max(4,round(d*.106)))
                    pieces.insert(pieces.index(p)+1,fabric)
                    span=np.linalg.norm(np.subtract(arm["elbow"],arm["shoulder"]))/d
                    attach(fabric,"Sleeve"+side,field,span,arm)
                    cloth["sleeves"].append(side)
        elif name.startswith(("topwear","CoatUnder")) or p.get("on_shirt") or p.get("group")==("Accessory","Chest"):
            carried=getattr(rig,"coat_end",None) is not None
            field=bodice(s,rig.chest,upper,rig.contacts,carried)
            if p.get("flex_cord"):
                field=cord_field(p,field,d,rig.contacts)
                cloth.setdefault("cords",[]).append(name)
            attach(p,"Upper",field,(upper-s.neck)/d)
            if name.startswith("topwear") and p.get("group")!=("Clothing","Volume"):
                p["group"]=("Clothing","Upper")
        elif name in ("bottomwear","bottomwearBack") or p.get("body_grid")=="ClothDrape":
            if name=="bottomwear" and getattr(s,"fitted_end",None):
                p["group"]=("Clothing","Lower")
                continue
            rear=name=="bottomwearBack" or p.get("on_panel")=="bottomwearBack"
            joined=getattr(s,"continuous_drape",False)
            end=max(back,lower) if joined else (back if rear else lower)
            if end-s.waist<.7*d:
                continue
            # Depth pieces from one painting share the material coordinates
            # and dynamics. An independent lining retains its own chain.
            separate=rear and not joined
            attach(p,"Rear" if separate else "Panel",panel(s,rig.contacts,end,separate),(end-s.waist)/d)
            if name.startswith("bottomwear"):
                p["group"]=("Clothing","Rear" if rear else "Lower")
    rig.fabric=cloth
