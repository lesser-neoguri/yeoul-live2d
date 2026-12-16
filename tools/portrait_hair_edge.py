"""Remove temporary background colours before fitting the moving forelocks.

Only edge coverage is smoothed. RGB comes from the individual stroke or
its registered colour observation. The interior texture remains intact.
"""
import cv2
import numpy as np


def _ramp(v):
    t = np.clip(v, 0., 1.)
    return t*t*(3.-2.*t)


def resolve_rim(original, rgba, paper, edit):
    """Decontaminate valleys revealed by the new hair silhouette.

    Project the original RGB supplied by the local editor onto the axis of the temporary
    paper tint. A shadow on the paper often survives colour-distance
    keying. Require that tint at the actual moving edge, and check that
    the local registered source is significantly different. Only lower
    coverage where both the tone and the tint point to the backdrop.
    """
    alpha = rgba[:,:,3]
    strong = original[:,:,3] > 188
    if not strong.any() or alpha.min() > 40:
        return 0
    paper = np.asarray(paper, np.float32)
    tint = paper-paper.mean()
    if np.linalg.norm(tint) < 18.:
        return 0
    radius = np.clip(min(alpha.shape)*.012, 4., 10.)
    dist = cv2.distanceTransform((alpha > 36).astype(np.uint8),cv2.DIST_L2,5)
    rim = (dist < radius*4.5) & (alpha > 4)
    if not rim.any():
        return 0
    d, ids = cv2.distanceTransformWithLabels((~strong).astype(np.uint8),cv2.DIST_L2,5,
                                             labelType=cv2.DIST_LABEL_PIXEL)
    y,x = np.nonzero(rim & (d<radius))
    if not len(x):
        return 0
    ref = np.zeros((ids.max()+1, 3), np.float32)
    ref[ids[strong]] = original[strong,:3]
    pigment = ref[ids[y,x]]
    raw = edit[y,x,:3].astype(np.float32)
    chroma = tint/(tint@tint)
    axis = pigment-paper
    delta = raw-paper
    contrast = np.linalg.norm(axis,axis=1)
    tone = (delta*axis).sum(1)/np.maximum(1.,contrast**2)
    hue = raw@chroma
    change = hue-pigment@chroma
    # A slit can run well past the first transparent texel when its
    # backdrop carries a painted shadow. Follow contiguous tint only.
    spill = np.zeros_like(alpha)
    spill[y,x] = ((hue>.32) & (change>.32) & (tone<.72) & (contrast>60.))
    count, labels = cv2.connectedComponents(spill)
    active = np.bincount(labels[(dist<=2.5)&(spill>0)],minlength=count)>0
    active[0] = False
    linked = active[labels[y,x]]
    radius_in = np.where(linked,radius*4.5,radius)
    tinted = _ramp((hue-.32)/.30)
    vivid = _ramp((change-.93)/.55)
    highlight = _ramp((hue-.035)/.19)*vivid*_ramp((.45-tone)/.19)
    mix = (np.maximum(tinted,highlight)*_ramp((change-.18)/.36)
           * _ramp((contrast-50.)/53.)*_ramp((.82-tone)/.36)
           * _ramp((radius_in-dist[y,x])/(.35*radius))
           * _ramp((radius-d[y,x])/(.52*radius)))
    # Neighbouring pale antialias samples can share an opaque backdrop
    # estimate. Follow a connected spill out to those soft samples.
    field = np.zeros(alpha.shape,np.float32)
    field[y,x] = mix
    spread = cv2.GaussianBlur(cv2.dilate(field,np.ones((3,3),np.uint8)),(3,3),.64)
    follow = (_ramp((hue-.02)/.32)*_ramp((change-.07)/.31)
              *_ramp((.88-tone)/.45)*_ramp((contrast-40.)/55.))
    weight = np.maximum(mix, spread[y,x]*follow)
    take = weight > .012
    if not take.any():
        return 0
    y,x = y[take],x[take]
    a = alpha[y,x]/255.
    old = rgba[y,x,:3].astype(np.float32)
    w = weight[take]
    ratio = np.clip(tone[take],0.,1.)
    paint = pigment[take]+np.clip(delta[take]-axis[take]*ratio[:,None],-9.,9.)
    rgb = old+w[:,None]*(paint-old)
    coverage = np.clip((ratio-.07)/.8,0.,1.)
    coverage *= 1.-_ramp((hue[take]-.55)/.33)*_ramp((.55-ratio)/.21)
    a += w * (np.minimum(a,coverage)-a)
    result = np.rint(np.column_stack((rgb,255*a))).clip(0,255).astype(np.uint8)
    count = int(np.count_nonzero(np.any(result != rgba[y,x],axis=1)))
    rgba[y,x] = result
    return count


def fair_edge(plate):
    """Smooth coverage along a coherent edge without blurring the hair paint."""
    a = plate[:,:,3].astype(np.float32)/255.
    if min(a.shape) < 8:
        return 0
    dist = cv2.GaussianBlur(a,(0,0),1.65)
    gx,gy = (cv2.Sobel(dist,cv2.CV_32F,i,1-i,ksize=3,scale=.125) for i in (1,0))
    norm = np.hypot(gx,gy)
    k = np.ones((3,3),np.uint8)
    high = cv2.dilate(a,k)
    low = cv2.erode(a,k)
    y,x = np.nonzero((norm>.083)&(low<.97)&(high>.43))
    if not len(x):
        return 0
    u,v = x.astype(np.float32),y.astype(np.float32)
    nx,ny = gx[y,x]/norm[y,x],gy[y,x]/norm[y,x]
    def sample(src,dx,dy):
        # Only sample the boundary. Remap dimensions must fit signed shorts.
        coords = np.column_stack((u+dx,v+dy)).astype(np.float32)
        return np.concatenate([cv2.remap(src,xy.reshape(-1,1,2),None,cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)[:,0] for xy in np.array_split(coords,len(u)//30000+1)])
    small = cv2.GaussianBlur(a,(3,3),.5)
    current = a[y,x]
    mean = .22*small[y,x]
    for length,w in ((1.33,.255),(2.68,.135)):
        for sign in (-1.,1.):
            s=sign*length
            mean += w*sample(small,-ny*s,nx*s)
    # Subpixel averaging broadens the central transition; constrain it to
    # the bracket made by the input's neighbours, keeping its half contour.
    desired = np.clip((mean-.5)*1.29+.5,low[y,x],high[y,x])
    strength = .87*_ramp((norm[y,x]-.083)/.117)
    delta = np.clip(desired-current,-.31,.31)*strength
    rgb = plate[:,:,:3]
    target = np.rint((current+delta)*255.).astype(np.uint8)
    rise = (target>plate[y,x,3])&(current<.22)
    if rise.any():
        amount = np.clip(delta/np.maximum(.01,current+delta),0.,1.)
        premul = np.dstack((a[:,:,None]*rgb,a))
        support = sample(premul,nx,ny)
        paint = support[:,:3]/np.maximum(.001,support[:,3:])
        amount *= _ramp((support[:,3]-.05)/.25)
        keep = (1.-amount[:,None])*rgb[y,x]+amount[:,None]*paint
        rgb[y[rise],x[rise]] = np.rint(keep[rise]).clip(0,255).astype(np.uint8)
    edited = int(np.count_nonzero(target!=plate[y,x,3]))
    plate[y,x,3] = target
    return edited


def restore_wisp_pigment(original, rgba, paper, edit):
    """Undo paper mixing on an existing semi-transparent ink stroke.

    A one-pixel wisp might have no opaque centre from which to borrow
    colour. Only correct that wisp if compositing its own original pigment
    over the editor's measured paper predicts the local observation.
    """
    old, current = original[:,:,3],rgba[:,:,3]
    core=cv2.morphologyEx((old>=201).astype(np.uint8),cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
    dist=cv2.distanceTransform(1-core,cv2.DIST_L2,5)
    # Keep the six-pixel neighbourhood of a possible wisp root, including
    # its join with an opaque lock. Do not process whole opaque interiors.
    fringe = cv2.dilate(1-core, np.ones((15,15),np.uint8))
    y,x = np.nonzero((old>22) & (current>8) & (fringe>0))
    if not len(y):
        return 0
    paper = np.asarray(paper,np.float32)
    ink = original[y,x,:3].astype(np.float32)
    src = edit[y,x,:3].astype(np.float32)
    out = rgba[y,x,:3].astype(np.float32)
    a = old[y,x].astype(np.float32)/255.
    strand = ink-paper
    distance = np.linalg.norm(strand,axis=1)
    ratio = ((src-paper)*strand).sum(1)/np.maximum(1.,distance**2)
    residual = src-paper-strand*ratio[:,None]
    error = np.linalg.norm(residual,axis=1)
    shift = ((out-ink)*-strand).sum(1)/np.maximum(1.,distance)
    weight = _ramp((.26-np.abs(ratio-a))/.15)*_ramp((distance-74.)/77.)
    weight *= _ramp((.115*distance+5.-error)/(.084*distance+2.))
    weight *= _ramp((shift-9.)/22.)*_ramp((ratio-.07)/.18)
    # Carry confidence along a real thin stroke. A single antialias
    # sample on the silhouette of a broad strand is not a flyaway.
    candidates=np.zeros(current.shape,np.float32)
    opacity=current[y,x].astype(np.float32)/255.
    match=_ramp((.31-np.abs(opacity-a))/.20)
    candidates[y,x] = weight*a*match
    mean=cv2.GaussianBlur(candidates,(0,0),1.6)
    support=cv2.GaussianBlur(old.astype(np.float32)/255.,(0,0),1.6)
    coherent=_ramp((mean[y,x]/np.maximum(.095,support[y,x])-.13)/.38)
    keep=_ramp((dist[y,x]-.8)/3.8)*_ramp((.73-support[y,x])/.30)
    seed=np.zeros_like(candidates)
    seed[y,x]=keep*coherent
    spread=cv2.dilate(seed,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13)))
    near=cv2.GaussianBlur(spread,(0,0),1.1)[y,x]
    trust = np.zeros_like(candidates)
    trust[y,x] = match*_ramp((.36-np.abs(ratio-a))/.19)*opacity
    crowd = cv2.GaussianBlur(current.astype(np.float32)/255.,(0,0),1.24)
    trust = cv2.GaussianBlur(trust,(0,0),1.24)/np.maximum(.07,crowd)
    weight = near*_ramp((trust[y,x]-.18)/.43)*_ramp((shift-4.)/18.)*_ramp((distance-105.)/140.)
    weight *= _ramp((.38-np.abs(ratio-a))/.14)*_ramp((.20*distance+5.-error)/(.09*distance+2.))
    # The redraw can thin the opaque end of a wisp into a translucent
    # junction. Use the new coverage there only when the paper mixture
    # agrees with that coverage and belongs to a confirmed nearby stroke.
    join = _ramp((near-.05)/.30)*_ramp((a-.72)/.21)*_ramp((a-opacity-.018)/.08)
    join *= _ramp((trust[y,x]-.20)/.45)*_ramp((distance-135.)/105.)*_ramp((shift-5.)/21.)
    join *= _ramp((.321-np.abs(ratio-opacity))/.12)*_ramp((.092*distance+1.-error)/(.053*distance+1.))
    weight = np.maximum(weight,join)
    if not np.any(weight>.01):
        return 0
    # Preserve the line's intrinsic colour detail without amplifying paper
    # quantisation in the final translucent pixels. Keep coverage unchanged.
    clean = ink+np.clip(residual/np.maximum(.56,ratio)[:,None],-11.,11.)
    solved = np.zeros((*current.shape,4),np.float32)
    confidence = match*opacity
    solved[y,x,:3] = confidence[:,None]*clean
    solved[y,x,3] = confidence
    smooth = cv2.GaussianBlur(solved,(0,0),.91)[y,x]
    base = smooth[:,:3]/np.maximum(.001,smooth[:,3:])
    mix = match*np.clip(smooth[:,3]*2.,0.,1.)
    paint = base+mix[:,None]*(clean-base)
    weight *= _ramp((smooth[:,3]-.02)/.08)
    use = weight>.01
    new = np.rint(out+weight[:,None]*(paint-out)).clip(0,255).astype(np.uint8)
    rgba[y[use],x[use],:3] = new[use]
    return int(np.count_nonzero(np.any(new[use]!=out[use],axis=1)))
