"""Rig controls in drawing space. No per-character landmark tables."""
import cv2
import numpy as np

from export import smooth


def free_hair(p,x,y):
    """Fraction free to bend off the shared scalp, in a levelled head frame."""
    if not hasattr(p,"dome_height"):
        return np.ones_like(x,dtype=float)
    u=(x-p.cx)/p.unit
    v=(y-p.cy)/p.unit-p.slope*u
    # Protect contours and highlights around the parting. At the sides of
    # the skull, locks peel off earlier and may curve back above the ears.
    side=smooth((np.abs(u)-.8)/.85)
    depth=1.+v/p.dome_height
    return .035+.965*smooth((depth-.31+.28*side)/.38)


def curve_guide(piece):
    """Resample the traced centreline after the root has been sewn to its parent."""
    root, tip = np.asarray(piece["root"],float), np.asarray(piece["tip"],float)
    path = piece.get("trace")
    if path is None or len(path)<3:
        path = np.array([root,tip])
    else:
        # A relocated root can lie partway along the original stroke.
        start = np.linalg.norm(path-root,axis=1).argmin()
        path = np.vstack((root,path[start:],tip))
    s = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
    t = np.linspace(0.,1.,25)
    line = np.stack([np.interp(t*s[-1],s,col) for col in path.T],axis=1)
    for _ in range(3):
        line[1:-1] = .25*line[:-2]+.5*line[1:-1]+.25*line[2:]
    return line


def strand_bend(guide, travel, channels):
    """Integrate small local rotations along arc length, preserving the root tangent."""
    seg = np.diff(guide,axis=0)
    arc = np.r_[0.,np.cumsum(np.linalg.norm(seg,axis=1))]
    length = max(arc[-1],1.)
    s = arc/length
    mid = .5*(s[1:]+s[:-1])
    normal = seg[:,::-1]*[1.,-1.]
    if normal[:,0].sum()<0:
        normal *= -1
    # The solver returns each rotation relative to its predecessor. Integrate
    # its tangent from the joint to the free end. Let the influence taper
    # downstream so that the last joints can curl against an earlier bend.
    count=len(channels)
    modes=[]
    for t in np.linspace(0.,1.,count):
        start=.045+(.78-1./count)*t
        width=(1.18+.24*t)/count
        weight=smooth((mid-start)/width)
        weight*=1.-.43*(1.-t)*smooth((mid-start)/max(.01,1.-start))
        lever=np.dot(weight,np.diff(arc))
        amount=(1.-.46*t)*(.94 if count==2 else 1.1)
        scale=amount*travel/max(.19*length,lever)
        delta=np.cumsum(weight[:,None]*normal*scale,axis=0)
        modes.append(np.vstack(([0.,0.],delta)))
    modes=np.stack(modes,axis=-1)
    chord = guide[-1]-guide[0]
    eps = (.086*length)**2
    def bend(xy, values):
        # Smooth interpolation avoids a hard jump where a curl doubles back.
        distance = ((xy[:,0,None]-guide[:,0])**2+(xy[:,1,None]-guide[:,1])**2)
        weights = (eps/(eps+distance))**3
        along = (weights@s)/np.maximum(1e-15,weights.sum(axis=1))
        straight = np.clip((xy-guide[0])@chord/max(1.,chord@chord),0.,1.)
        blend = smooth((np.sqrt(distance.min(axis=1))/length-.07)/.31)
        along += (straight-along)*blend
        near = np.sqrt(distance[:,0])/length
        along *= smooth(near/.15)
        end = smooth(1.-np.sqrt(distance[:,-1])/length/.1)
        along += (1.-along)*end
        field = modes @ np.asarray([values[k] for k in channels])
        return xy+np.stack([np.interp(along,s,col) for col in field.T],axis=1),1.
    return bend


def blink_chain():
    """The moving pivot gets a horizontal impulse from either lid closing."""
    scale = dict(Minimum=-1,Maximum=1,Default=0)
    return dict(Input=[dict(Source=dict(Target="Parameter",Id="ParamEye"+s+"Open"),
                            Type="X",Weight=50,Reflect=True) for s in "LR"],
                Output=[dict(Destination=dict(Target="Parameter",Id="ParamEyeBounce"),
                             Type="Angle",VertexIndex=1,Scale=2.4,Weight=100,Reflect=False)],
                Vertices=[dict(Position=dict(X=0,Y=0),Mobility=1,Delay=1,Acceleration=1,Radius=0),
                          dict(Position=dict(X=0,Y=3),Mobility=.71,Delay=.83,Acceleration=1.9,Radius=3)],
                Normalization=dict(Position=scale,Angle=scale))


def eye_response(iris,white=None,gaze=60):
    # The pupil, expression overlay and corneal highlight all call this same warp.
    base = iris["deform"]
    cy = iris["y"]+.5*iris["rgba"].shape[0]
    if white is not None:
        from portrait_optics import gaze_limits
        gains=iris["gaze_limits"]=gaze_limits(white,iris,gaze)
    def bounce(xy,v):
        if white is not None:
            x,y=v["ParamEyeBallX"],v["ParamEyeBallY"]
            v=dict(v,ParamEyeBallX=x*gains[int(x>0),0],
                     ParamEyeBallY=y*gains[int(y<0),1])
        pts,alpha = base(xy,v)
        k = v["ParamEyeBounce"]  # The eyelid mask already clips this layer.
        pts[:,1] += .012*k*(xy[:,1]-cy)
        return pts,alpha
    iris.update(params=iris["params"]+["ParamEyeBounce"],deform=bounce)


def join_headwear(extra,dressed,unit):
    """Recover thin painted links stranded between two independent crown masks."""
    parts=[(item,img) for item,img in extra if item["anchor"]=="crown"]
    if len(parts)<2:
        return []
    # Only accept isolated paint from the original transparency silhouette.
    # An opaque portrait or a lock connected to the head is deliberately skipped.
    masks=[im[:,:,3] for _,im in parts]
    coverage=np.maximum.reduce(masks)
    missing=(coverage<120)&(dressed[:,:,3]>155)
    n,ids,stats,_=cv2.connectedComponentsWithStats(missing.astype("uint8"))
    added=[]
    for i,(x,y,w,h,area) in enumerate(stats[1:],1):
        if (max(w,h)>.65*unit or max(w,h)<.055*unit or area<max(8,.0008*unit**2)
                or area/max(w,h)>.112*unit):
            continue
        sl=np.s_[max(0,y-3):y+h+3,max(0,x-3):x+w+3]
        core=ids[sl]==i
        region=cv2.dilate(core.astype("uint8"),np.ones((5,5),np.uint8))>0
        ends=[j for j,a in enumerate(masks) if np.count_nonzero(region&(a[sl]>158))>=3]
        if len(ends)!=2:
            continue
        # Separate contacts must actually span the missing segment.
        contacts=[np.argwhere(region&(masks[j][sl]>158)).mean(axis=0) for j in ends]
        if np.linalg.norm(contacts[0]-contacts[1])<.65*max(w,h):
            continue
        left,right=ends
        item,base=parts[left]
        partner,other=parts[right]
        patch=base[sl]
        # Include a narrow underlap at each end so resampling cannot open a seam.
        select=region&(dressed[sl][:,:,3]>patch[:,:,3])
        patch[select]=dressed[sl][select]
        # Keep both endpoint layers editable and use one depth field for the pair.
        partner["linked_crown"]=item["name"]
        added.append(dict(names=[item["name"],partner["name"]],pixels=int(select.sum())))
    return added


def split_headwear(pieces,p):
    """Split broad registered headgear at a narrow join, keeping the join welded."""
    from portrait_clothing import _take
    unit=p.unit
    def depth(base,seam,sign,span):
        def deform(xy,v):
            pts,alpha=base(xy,v) if base else (xy,1.)
            u=(xy[:,0]-p.cx)/unit
            k=smooth((sign*(xy[:,1]-seam)-.045*unit)/span)
            z=k*unit*(.032 if sign>0 else -.014)
            a,b=v["ParamAngleX"]/30,v["ParamAngleY"]/30
            return pts+np.column_stack((z*a*(1-.17*a*np.tanh(u)),-.74*z*b)),alpha
        return deform
    linked={s["name"]:s["linked_crown"] for s,_ in getattr(p,"extra",[]) if "linked_crown" in s}
    fields={}
    for i in reversed(range(len(pieces))):
        item=pieces[i]
        if (item["name"] in linked or item["parent"]<0 or "support" in item or
                not item["name"].startswith(("headwear","AutoHead")) or
                any(not key.startswith("ParamShow") for key in item["params"])):
            continue
        rgba=item["rgba"]
        h,w=rgba.shape[:2]
        if w<.63*unit or h<.34*unit or max(w,h)<.85*unit or item["y"]>=p.chin:
            continue
        mass=rgba[:,:,3].sum(axis=1).astype(float)
        cdf=np.cumsum(mass)/max(1,mass.sum())
        rows=np.arange(h)
        allowed=np.flatnonzero((cdf>.19)&(cdf<.81)&(rows>.24*h)&(rows<.78*h))
        if not allowed.size:
            continue
        width=cv2.GaussianBlur(mass[:,None],(1,0),max(1.,unit*.018))[:,0]
        cost=width/max(1,width.max())+.32*abs(cdf-.54)
        y=allowed[np.argmin(cost[allowed])]
        fade=max(1.,min(.05*h,.021*unit))
        rear=rgba.copy()
        front=_take(rear,smooth(.5+(rows[:,None]-y)/(2*fade)))
        layers=[]
        for sign,tile,suffix in ((-1,rear,""),(1,front,"Rim")):
            x0,y0,ww,hh=cv2.boundingRect(tile[:,:,3])
            layers.append(dict(item,name=item["name"]+suffix,x=item["x"]+x0,y=item["y"]+y0,
                        rgba=tile[y0:y0+hh,x0:x0+ww].copy(),depth_pair=item["name"],
                        params=item["params"]+["ParamAngleX","ParamAngleY"],
                        deform=depth(item.get("deform"),item["y"]+y,sign,max(.18*unit,.62*hh))))
        fields[item["name"]]=(item["y"]+y,max(.18*unit,.62*layers[1]["rgba"].shape[0]))
        pieces[i:i+1]=layers
    for item in pieces:
        anchor=linked.get(item["name"])
        if anchor in fields:
            seam,span=fields[anchor]
            item.update(params=item["params"]+["ParamAngleX","ParamAngleY"],
                        deform=depth(item.get("deform"),seam,1,span))



def restore_shoulder_locks(images, ref):
    """Move a visible forelock out of the hidden hair plate before rigging.

    Require a continuous strand crossing the collar, with the colour of the
    rear plate and strong disagreement with the reconstructed clothing.
    Work in the original drawing axes before levelling the head.
    """
    if not {"back hair", "front hair", "face", "topwear"} <= images.keys():
        return 0
    back, front, cloth = (images[k] for k in ("back hair", "front hair", "topwear"))
    x, y, w, h = cv2.boundingRect((images["face"][:, :, 3] > 128).astype("uint8"))
    if w < 26:
        return 0
    def loss(im):
        return cv2.absdiff(im[:, :, :3], ref[:, :, :3]).max(2).astype(np.int16)
    hair, shirt = loss(back), loss(cloth)
    eligible = (back[:, :, 3] > 12) & (ref[:, :, 3] > 140)
    for key in ("handwear-r", "handwear-l", "handwear", "face", "objects", "neckwear"):
        if key in images:
            other = images[key]
            eligible &= ~((other[:, :, 3] > 152) & (loss(other) <= hair+4))
    votes = (eligible & (back[:, :, 3] > 180) & (cloth[:, :, 3] > 155)
             & (front[:, :, 3] < 128) & (hair < 40) & (hair+29 < shirt))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(votes.astype(np.uint8))
    selected = np.zeros_like(votes)
    for i, (u, v, dx, dy, count) in enumerate(stats[1:], 1):
        if (not y+h-.26*w < v < y+h+.56*w or abs(u+dx/2-x-w/2) > 1.15*w
                or dy < .67*w or dx > .63*w or dy < 1.85*dx or count < .05*w*w):
            continue
        selected |= labels == i
    if not selected.any():
        return 0
    # Fractional edge pixels may be closer to the shirt than the hair.
    # Estimate their coverage from the local hair colour and the clean
    # garment. Hard colour thresholds leave a dashed line along every wisp.
    i, j, width, height = cv2.boundingRect(selected.astype("uint8"))
    pad = round(.32*w)
    sl = np.s_[max(0,j-pad):j+height+pad, max(0,i-pad):i+width+pad]
    core = selected[sl]
    distance, labels = cv2.distanceTransformWithLabels(
        (~core).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    base = cloth[sl][:, :, :3].astype(np.float32)
    color = ref[sl][:, :, :3].astype(np.float32)
    local = np.zeros((labels.max()+1, 3), np.float32)
    local[labels[core]] = color[core]
    pigment = local[labels]
    line = pigment-base
    strength = np.sum(line*line, 2)
    matte = np.clip(np.sum((color-base)*line, 2)/np.maximum(strength, 1.), 0., 1.)
    residual = np.max(np.abs(color-base-line*matte[:, :, None]), 2)
    t = cloth[sl][:, :, 3]
    portion = np.clip((.155*w-distance)/(.06*w), 0., 1.)
    coverage = matte*portion*np.clip((54.-residual)/28., 0., 1.)*np.clip((strength-900.)/2400., 0., 1.)
    coverage[core] = 1.
    coverage[(t < 140) & ~core] = 0.
    # Extend toward the root along ink, not into bare skin or the neckline.
    upper = np.arange(t.shape[0])[:,None] < j-sl[0].start+.10*w
    root = upper & (np.max(np.abs(color-pigment), 2) < 52) & (distance < .29*w)
    attached = root | (upper & (t < 140) & (distance < .19*w) & (hair[sl] < 38))
    coverage[attached] = np.clip((.29*w-distance[attached])/(.095*w), 0., 1.)
    coverage *= eligible[sl]
    support = cv2.morphologyEx((coverage > .09).astype(np.uint8), cv2.MORPH_CLOSE,
                               np.ones((3, 3), np.uint8))
    _, groups = cv2.connectedComponents(support)
    coverage[~np.isin(groups, np.unique(groups[core]))] = 0
    fill = cv2.morphologyEx(coverage, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    coverage = np.where((hair[sl] < 53) & (t > 140), fill, coverage)
    # Reject sleeve seams crossing a vertical wisp, and fade faint colour
    # disagreement on a textured shirt outside the actual lock.
    vertical = cv2.blur(coverage.astype(np.float32), (3, 7))
    coverage *= np.where(core, 1., np.clip((vertical-.08)/.22, 0., 1.))
    coverage *= np.where((distance > .035*w) & ~attached, np.clip((coverage-.15)/.40, 0., 1.), 1.)
    guide = cv2.dilate(coverage, np.ones((1, 3), np.uint8))
    guide = cv2.erode(guide, np.ones((5, 1), np.uint8))
    coverage *= np.where(core | (distance < .024*w), 1., np.clip(guide*3., 0., 1.))
    _, regions = cv2.connectedComponents(cv2.dilate((coverage > .11).astype(np.uint8),
                                                  np.ones((3, 3), np.uint8)))
    coverage[~np.isin(regions, np.unique(regions[core]))] = 0
    # A broad dark nape is also close in colour to the lock. The latter
    # must grow from the observed side bangs, not a rectangular swatch
    # sampled from the nape. Taper just the short inferred overlap.
    top = j-sl[0].start
    close = max(2, round(.12*w))
    tips = front[sl][:top, :, 3] > 120
    yy, xx = np.nonzero(tips)
    head_x = np.median(np.nonzero(core[top:top+close])[1])
    valid = (abs(xx-head_x) < .26*w) & (yy > top-.30*w)
    if valid.any():
        tip_y = yy[valid].max()
        tip_x = np.median(xx[valid & (yy >= tip_y-.044*w)])
        row, col = np.ogrid[:len(core), :core.shape[1]]
        phase = np.clip((row-tip_y+.04*w)/(top-tip_y+.15*w), 0., 1.)
        width = (.027+.14*phase)*w
        delta = abs(col-(tip_x+(head_x-tip_x)*phase))
        taper = np.clip((width-delta)/max(1., .023*w)+.5, 0., 1.)
        coverage *= np.maximum(taper, np.clip((row-top+.018*w)/(.13*w), 0., 1.))
    py, px = np.nonzero(coverage > .025)
    # Source-over keeps the original front layer (including translucent tips)
    # above the newly recovered lock, without painting on the shirt.
    fg = front[sl][py, px].astype(np.float32)
    bg = back[sl][py, px].astype(np.float32)
    blend = root[py, px]
    bg[blend, :3] = color[py[blend], px[blend]]
    bg[:, 3] *= coverage[py, px]
    edge = (coverage[py, px] < .95) & (t[py, px] > 140)
    bg[edge, :3] = pigment[py[edge], px[edge]]
    weight = bg[:, 3:] * (1.-fg[:, 3:]/255.)
    alpha = fg[:, 3:] + weight
    fg[:, :3] = (fg[:, :3]*fg[:, 3:] + bg[:, :3]*weight)/np.maximum(alpha, 1.)
    fg[:, 3:] = alpha
    front[sl][py, px] = np.rint(fg).astype(np.uint8)
    # Leave underpaint in the hidden layer. Removing a negative stencil
    # behind the neck reveals a hole when the front lock swings away.
    return int(selected.sum())


def reclaim_trim(images,ref):
    """Reassign isolated bits of costume in the rear mask surrounded by shirt."""
    if not all(k in images for k in ("topwear","back hair","face")):
        return 0
    cloth,hair=images["topwear"],images["back hair"]
    _,y,w,h=cv2.boundingRect((images["face"][:,:,3]>96).astype("uint8"))
    if w<12:
        return 0
    # Only transfer isolated opaque components, never cut across long locks.
    n,ids,stats,_=cv2.connectedComponentsWithStats((hair[:,:,3]>32).astype("uint8"))
    count=0
    for i,(x0,y0,dx,dy,area) in enumerate(stats[1:],1):
        if (y0<y+h or area<max(12,.00016*w*w) or max(dx,dy)>.53*w or
                max(dx,dy)>4*min(dx,dy) or area<.22*dx*dy):
            continue
        sl=np.s_[max(0,y0-4):y0+dy+4,max(0,x0-4):x0+dx+4]
        part=ids[sl]==i
        ring=(cv2.dilate(part.astype("uint8"),np.ones((7,7),np.uint8))>0)&~part
        if not ring.any() or (cloth[sl][ring,3]>180).mean()<.85:
            continue
        src=ref[sl]
        visible=part&(src[:,:,3]>235)&(hair[sl][:,:,3]>130)
        for key in ("front hair","neck","handwear-l","handwear-r","objects"):
            if key in images:
                visible &= images[key][sl][:,:,3]<24
        match=cv2.absdiff(src[:,:,:3],hair[sl][:,:,:3]).max(axis=2)<30
        if (match&visible).sum()<.68*area:
            continue
        # This component is detached from the rear silhouette. The surrounding
        # pixels there are transparent, so no hair texture is needed underneath.
        cloth[sl][visible]=src[visible]
        hair[sl][part,3]=0
        count+=1
    return count
