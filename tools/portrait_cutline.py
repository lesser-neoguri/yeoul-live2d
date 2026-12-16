"""Recover fine original ink lost between an accessory mask and its underpaint."""
import cv2
import numpy as np
from PIL import Image


def condition_image(path):
    """Sanitize the working PNG for LayerDiffuse's separate RGB conditioning.

    Some editors store the removed art behind alpha zero. The encoder reads
    RGB before the decoder sees that alpha. Keep every nonzero sample; bleed
    a fraction of the local foreground across the last pixel to avoid mattes.
    """
    with Image.open(path) as im:
        if "A" not in im.getbands() and "transparency" not in im.info:
            return 0
        rgba=np.array(im.convert("RGBA"))
    a=rgba[:,:,3]
    if a.min()>0:
        return 0
    changed=0
    # A bounded overlap keeps very tall outpaints cheap, including 4K inputs.
    for y in range(0,len(a),256):
        top=max(y-4,0)
        band=rgba[top:y+260]
        region=rgba[y:y+256]
        empty=region[:,:,3]==0
        if not empty.any():
            continue
        old=region[empty,:3]
        alpha=band[:,:,3].astype(np.float32)/255.
        def blur(v):
            return cv2.GaussianBlur(v,(9,9),1.18)[y-top:y-top+256][empty]
        weight=blur(alpha)[:,None]
        ink=blur(band[:,:,:3]*alpha[:,:,None])
        # The neutral exterior is independent of the hidden layer's colour.
        rgb=np.rint((ink+.011*255.)/(weight+.011)).clip(0,255).astype(np.uint8)
        changed+=int(np.count_nonzero(np.any(old!=rgb,axis=1)))
        region[empty,:3]=rgb
    if changed:
        Image.fromarray(rgba).save(path)
    return changed


def recover_rim(part, source, under, occupied=None):
    """Refine a registered layer in place at source density.

    The mask usually contains the fill of a small accessory, but GrabCut can
    assign the dark contour to the hair. Require a local change relative to
    the *actual* plate underneath. Do not grow into matching folds, the open
    centre of a ring, a second part, or a disconnected hair stroke.
    """
    if part.shape!=source.shape or part.shape!=under.shape:
        return 0
    height,width=part.shape[:2]
    x,y,w,h=cv2.boundingRect((part[:,:,3]>82).astype(np.uint8))
    if min(w,h)<4:
        return 0
    reach=float(np.clip(min(.0042*min(height,width),.13*min(w,h)),1.55,8.))
    pad=int(np.ceil(3*reach+2))
    sl=np.s_[max(0,y-pad):y+h+pad,max(0,x-pad):x+w+pad]
    patch=part[sl]
    alpha=patch[:,:,3].astype(np.float32)/255.
    ink=source[sl]
    plate=under[sl]
    stable=(ink[:,:,3]>220)&(plate[:,:,3]>213)
    seed=alpha>.52
    if (seed&stable).sum()<max(9,.35*seed.sum()):
        return 0
    gap,nearest=cv2.distanceTransformWithLabels((~seed).astype(np.uint8),cv2.DIST_L2,5,
                                                labelType=cv2.DIST_LABEL_PIXEL)
    outside=(gap>1.38*reach)&(gap<2.6*reach)&stable
    if outside.sum()<18:
        return 0
    rgb=ink[:,:,:3].astype(np.float32)
    bare=plate[:,:,:3].astype(np.float32)
    diff=np.abs(rgb-bare).max(2)
    noise=float(np.percentile(diff[outside],68))
    if noise>48:
        return 0
    level=max(15.,noise+8.)
    delta=(bare-rgb).mean(2)
    # Stronger distance penalty for colours without an ink edge. A bright
    # accessory's outline can have almost the same hue as the surface.
    proximity=np.clip(1.-gap/(reach+1.),0.,1.)
    evidence=diff*(.56+.44*proximity)+.28*np.maximum(delta,0.)
    gain=np.clip((evidence-level)/max(19.,level*.74),0.,1.)
    # Accept a continuation of the local fill or the contrasting dark line
    # around it. A newly painted hair highlight next to a pin is neither.
    lut=np.zeros((nearest.max()+1,3),np.float32)
    lut[nearest[seed]]=rgb[seed]
    near=lut[nearest]
    mismatch=np.linalg.norm(rgb-near,axis=2)
    separation=np.linalg.norm(rgb-bare,axis=2)
    continuation=np.clip((1.22*separation-mismatch+8.)/24.,0.,1.)
    grey=rgb.mean(2)
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
    ridge=cv2.morphologyEx(grey,cv2.MORPH_CLOSE,kernel)-grey
    stroke=np.clip((delta-10.)/20.,0.,1.)*np.clip((ridge-2.)/11.,0.,1.)
    # A new underpaint can have a different highlight. Learn a small
    # background colour model from visible neighbouring pixels, including
    # the natural variation along a dark or a light lock.
    context=rgb[outside]
    mu=np.median(context,axis=0)
    sigma=np.clip(np.median(np.abs(context-mu),axis=0)*1.48,4.,20.)
    z=np.linalg.norm((rgb-mu)/sigma,axis=2)
    distinct=np.clip((z-2.25)/2.4,0.,1.)
    # Preserve a thin black outline even against dark blue hair.
    distinct=np.maximum(distinct,np.clip(ridge/18.,0.,1.)*np.clip((delta-8.)/12.,0.,1.))
    color_axis=mu-mu.mean()
    color_var=float(np.linalg.norm(color_axis))
    deviation=rgb-grey[:,:,None]
    along=deviation@color_axis/max(1.,color_var*color_var)
    deviation_norm=np.linalg.norm(deviation,axis=2)
    same_tint=(deviation@color_axis)/np.maximum(1.,color_var*deviation_norm)
    if color_var>15.:
        # Reject shadows of the neighbouring lock that remain saturated
        # in its own hue, not a metal pin's colour or its fine outline.
        tint=np.clip((same_tint-.83)/.16,0.,1.)*np.clip((along-.49)/.27,0.,1.)
        distinct*=1.-tint*np.clip((mismatch-10.)/34.,0.,1.)
    gain*=np.maximum(continuation,stroke)*distinct
    gain*=np.clip(reach+1.-gap,0.,1.)*stable
    # Fill a single missing sample on a strongly contrasted arc, but
    # never join it to a second, unrelated piece of linework.
    close=cv2.morphologyEx(gain,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
    gain=np.maximum(gain,close*.66*np.clip((diff-level*.54)/14.,0.,1.)*stable)
    gain=cv2.GaussianBlur(gain,(3,3),.55)*stable
    gain*=np.clip((reach+.92-gap)/(max(1.,reach*.48)),0.,1.)
    if occupied is not None:
        gain[occupied[sl]]=0.
    allowed=(gain>.19)|seed
    n,labels=cv2.connectedComponents(allowed.astype(np.uint8),connectivity=8)
    connected=np.bincount(labels[seed],minlength=n)>=1
    connected[0]=False
    gain[~connected[labels]]=0.
    extra=(gain>alpha+.035)
    if not extra.any() or extra.sum()>max(15,.98*seed.sum()):
        return 0
    # The observed pixels already include a trace of the hair. Unmix them
    # against the clean registered surface to prevent a halo when moving.
    a=np.maximum(gain,alpha)
    color=bare+(rgb-bare)/np.maximum(.38,a[:,:,None])
    lo=np.minimum(rgb,bare)-30.
    hi=np.maximum(rgb,bare)+30.
    paint=np.rint(np.clip(color,lo,hi)).clip(0,255).astype(np.uint8)
    patch[extra,:3]=paint[extra]
    patch[extra,3]=np.rint(255.*a[extra]).astype(np.uint8)
    return int(extra.sum())


def restored_parts(folder,parts,source,under,coverage=None):
    """Offer the same refinement to a new cut and to a saved pose package."""
    entries=[p for p in parts if p["name"].isalnum()]
    if len(entries)!=len(parts):
        raise ValueError("Invalid accessory key")
    occupied=np.zeros(source.shape[:2],bool)
    for part in entries:
        with Image.open(folder/(part["name"]+".png")) as im:
            if im.size!=source.shape[1::-1]:
                raise ValueError("Registration mismatch in accessory package")
            occupied|=np.asarray(im.convert("RGBA"))[:,:,3]>12
    for part in entries:
        role=part.get("role") or part.get("anchor","").removeprefix("auto")
        do_rim=role in ("head","wear") and "rim_pixels" not in part
        do_trim=role=="head" and "trimmed_px" not in part
        if not (do_rim or do_trim):
            continue
        with Image.open(folder/(part["name"]+".png")) as im:
            cut=np.array(im.convert("RGBA"))
        unavailable=occupied&(cut[:,:,3]<=12)
        rim=spill=0
        if do_rim:
            rim=recover_rim(cut,source,under,unavailable)
            part["rim_pixels"]=rim
        if do_trim:
            from portrait_ornament import trim_spill
            was=cut[:,:,3]>32
            spill=trim_spill(cut,source,under)
            part["trimmed_px"]=spill
            # Leave the actual uncovered hair on the head, not on the
            # ornament. Adjacent masks are disjoint except for antialiasing.
            if spill and coverage is not None:
                coverage[was]=cut[was,3]
        occupied|=cut[:,:,3]>12
        if rim or spill:
            yield part["name"],cut


def preserve_silhouette(source,under,coverage,free_shape=None):
    """Constrain an inferred plate to the source outside real occlusions.

    Head decorations and brooches can cover hair or a collar, but removing
    them cannot create a new limb beyond the whole portrait. Only let
    the local silhouettes near a prop or broad headdress change freely.
    """
    h,w=coverage.shape
    radius=float(np.clip(.0032*min(h,w),1.9,7.5))
    gap=cv2.distanceTransform((coverage<38).astype("uint8"),cv2.DIST_L2,5)
    free=None
    if free_shape is not None and free_shape.any():
        free=cv2.distanceTransform((free_shape<38).astype("uint8"),cv2.DIST_L2,5)<.10*min(h,w)
    removed=restored=0
    for y in range(0,h,160):
        distance=gap[y:y+160]
        src=source[y:y+160]
        out=under[y:y+160]
        af=src[:,:,3].astype(np.float32)
        ab=out[:,:,3].astype(np.float32)
        edge=(af<251)|(ab<251)
        if free is not None:
            edge &= ~free[y:y+160]
        # Permit a subpixel antialiased seam but no protrusions outside
        # the registered drawing, even when a headdress touches the edge.
        lost=edge&(af>ab+4)&(distance>radius)
        added=edge&(ab>af+4)
        shifted=edge&(distance>radius)&(af>0)&(af<=250)
        if not (lost|added|shifted).any():
            continue
        removed+=int(np.count_nonzero(added))
        restored+=int(np.count_nonzero(lost))
        t=np.clip((distance-radius)/radius,0.,1.)
        t=t*t*(3.-2.*t)
        weight=(lost|added|shifted)*t
        # Keep existing local pigment when only clamping a silhouette.
        alpha=af*weight+np.minimum(af,ab)*(1.-weight)
        blend=af*weight/np.maximum(1.,alpha)
        ink=out[:,:,:3].astype(np.float32)
        ink+=(src[:,:,:3]-ink)*blend[:,:,None]
        use=lost|added|shifted
        out[use,:3]=np.rint(ink[use]).clip(0,255).astype(np.uint8)
        out[use,3]=np.rint(alpha[use]).astype(np.uint8)
    return dict(removed_overflow_px=removed,restored_edge_px=restored)


def joint_openings(source_alpha, painted_alpha, to_hat, to_prop, scale):
    """Holes outlined by two removable objects are not hair silhouettes.

    Only keep the already painted backing of a small enclosed slot if it
    touches both movable masks. Preserve the outer contour and ordinary
    negative space between locks.
    """
    out=np.zeros(source_alpha.shape,bool)
    _,ids,stats,_=cv2.connectedComponentsWithStats((source_alpha<138).astype("uint8"))
    margin=max(2.,.003*scale)
    for i,(x,y,w,h,area) in enumerate(stats[1:],1):
        if x<=0 or y<=0 or x+w>=ids.shape[1] or y+h>=ids.shape[0]:
            continue
        if area>.018*scale**2 or area<6 or max(w,h)>.32*scale:
            continue
        box=np.s_[y:y+h,x:x+w]
        m=ids[box]==i
        if to_hat[box][m].min()>margin or to_prop[box][m].min()>margin:
            continue
        if (painted_alpha[box][m]>210).mean()<.76:
            continue
        out[box]|=m
    if out.any():
        # Include the partially covered pixel at the edge of the old hole.
        out=cv2.dilate(out.astype("uint8"),np.ones((3,3),"uint8"))>0
    return out


def constrain_head(source,under,coverage,head,held=None,peaks=False):
    """Keep the revealed hair under the original silhouette.

    A large headdress exposes previously hidden regions, not a different
    head. Match an identifiable high tip before limiting any new overhang.
    Handheld props may uncover fingers outside the original silhouette.
    """
    if head is None or not head.any():
        return {}
    scale=min(head.shape)
    pad=max(12,round(.12*scale))
    x,y,w,h=cv2.boundingRect(head)
    # Include the far end of slots crossing the projection window.
    radius=pad if held is None or not held.any() else max(pad,round(.33*scale))
    box=np.s_[max(0,y-radius):y+h+radius,max(0,x-radius):x+w+radius]
    raw=source[box]
    plate=under[box]
    occ=coverage[box]
    cut=head[box]
    gaps=cv2.distanceTransform((cut<50).astype('uint8'),cv2.DIST_L2,5)
    a=raw[:,:,3]
    b=plate[:,:,3]
    project=(gaps<pad)
    if held is not None and held.any():
        reach=cv2.distanceTransform((held[box]<70).astype('uint8'),cv2.DIST_L2,5)
        project&=gaps<reach
        project&=~joint_openings(a,b,gaps,reach,scale)
    overshoot=project&(b>np.minimum(255,a.astype(np.int16)+3))
    if not overshoot.any():
        return {}
    # Match a protruding peak to a nearby exposed peak on the source.
    # Local shear follows the slope of the original all the way to its tip.
    # Fade to identity well above the eye line.
    n,cc,stats,_=cv2.connectedComponentsWithStats((overshoot&(b>139)&(a<83)).astype("uint8"))
    sy=np.argmax(a>138,axis=0)
    src_top=np.where((a>138).any(axis=0),sy,len(b))
    owner=cut[sy,np.arange(len(sy))]
    n_peaks=0
    exposed=np.zeros(a.shape,np.float32)
    for idx,(X,Y,W,H,area) in enumerate(stats[1:],1):
        if not peaks:
            break
        if H<.014*scale or area<.00014*scale**2 or H>2.8*W or W>3*H or H>=pad:
            continue
        if max(0,y-radius)+Y>.44*len(head):
            continue
        xx=int(np.median(np.flatnonzero(cc[Y]==idx)))
        if (b[:Y,max(0,xx-3):xx+4]>150).any():
            continue
        reach=min(pad,round(1.8*max(W,H)))
        horiz=np.arange(len(sy))-xx
        cand=(abs(horiz)<reach)&(src_top>=Y+2)&(src_top<Y+reach)&(owner<45)
        if not cand.any():
            continue
        neighbor=max(5,round(.28*min(W,H)))
        left=np.roll(src_top,neighbor)
        right=np.roll(src_top,-neighbor)
        cand&=(src_top<=left)&(src_top<=right)&(left+right-2*src_top>neighbor*.58)
        if not cand.any():continue
        cand[:neighbor]=False
        cand[-neighbor:]=False
        if not cand.any():
            continue
        x1=np.argmin(np.where(cand,src_top+.12*abs(horiz),1.e9))
        y1=src_top[x1]
        dx=int(x1-xx)
        dy=int(y1-Y)
        if abs(dx)>1.68*H or dy>1.35*H:
            continue
        length=round(max(abs(dx)*2.25,1.6*H,dy*2.45,.045*scale))
        width=round(max(2.3*W,3.4*abs(dx),2.*abs(dy)))
        crop=np.s_[max(0,Y-6):y1+length,max(0,x1-width):x1+width+1]
        yy,xg=np.mgrid[max(0,Y-6):min(y1+length,len(b)),max(0,x1-width):min(x1+width+1,len(sy))]
        w=np.clip(1.-(yy-y1)/length,0.,1.)*np.clip(1.66*(1.-np.abs(xg-x1)/width),0.,1.)
        p=plate[crop].astype(np.float32)
        p[:,:,:3]*=p[:,:,3:]/255.
        xmap=(xg-max(0,x1-width)-w*dx).astype(np.float32)
        ymap=(yy-max(0,Y-6)-w*dy).astype(np.float32)
        q=cv2.remap(p,xmap,ymap,cv2.INTER_LINEAR)
        q[:,:,:3]*=255./np.maximum(1.,q[:,:,3:])
        use=(w>0)&project[crop]
        plate[crop][use]=np.rint(q[use]).clip(0,255).astype(np.uint8)
        peak=np.hypot((yy-y1)/length,(xg-x1)/(.69*width))
        exposed[crop]=np.maximum(exposed[crop],np.clip((1.2-peak)*3.,0.,1.))
        n_peaks+=1
    if n_peaks:
        overshoot=project&(b>np.minimum(255,a.astype(np.int16)+3))
    reach=max(3.,.024*scale)
    dist=cv2.distanceTransform((~overshoot).astype('uint8'),cv2.DIST_L2,5)
    valid=project&(b>2)&(a>0)&(occ<144)
    t=np.maximum(exposed,np.clip(1.-dist/reach,0.,1.))*np.clip(gaps/max(1.,.0025*scale),0.,1.)*valid
    t=t*t*(3.-2.*t)
    m=t>.01
    plate[m,:3]=np.rint(plate[m,:3]+(raw[m,:3].astype(np.float32)-plate[m,:3])*t[m,None])
    b[overshoot]=a[overshoot]
    # Specks detached from the only reconstructed layer should not drift
    # in front of the moving lock. Only remove specks near the cut, where
    # the original was demonstrably a continuous, connected silhouette.
    n,labels,stats,_=cv2.connectedComponentsWithStats((b>31).astype('uint8'))
    trim=stats[:,4]<(.011*scale)**2
    trim[0]=False
    dots=trim[labels]&project
    if dots.any():
        n,ref,stats,_=cv2.connectedComponentsWithStats((a>31).astype('uint8'))
        valid=(stats[:,4]>.0009*scale**2)
        valid[0]=False
        dots &= valid[ref]
        b[cv2.dilate(dots.astype('uint8'),np.ones((3,3),'uint8'))>0]=0
    return dict(matched_peaks=n_peaks,projected_px=int(overshoot.sum()),detached_px=int(dots.sum()))


def seal_dropped_paint(source,under,*,scale=None):
    """Restore only small *enclosed* opacity losses over solid original art.

    Bright uniform cloth beneath a removed patch is sometimes classified as
    background. The dark ink on the removed patch must not bleed back into
    the cloth. Extrapolate its own opaque neighbourhood instead. A true slit,
    edge, large residual opening, or an original alpha hole is left intact.
    """
    if source.shape!=under.shape:
        return 0
    h,w=under.shape[:2]
    size=scale if scale is not None else min(h,w)
    limit=max(3,round(.029*size))
    margin=max(2,round(.0055*size))
    below=(under[:,:,3]<246).astype(np.uint8)
    if not below.any():
        return 0
    _,labels,stats,_=cv2.connectedComponentsWithStats(below)
    restored=0
    for i,(x,y,wx,hy,area) in enumerate(stats[1:],1):
        if (min(x,y,w-x-wx,h-y-hy)<margin or max(wx,hy)>limit
                or area>limit*limit*.57 or max(wx,hy)>6*min(wx,hy)):
            continue
        window=np.s_[y-margin:y+hy+margin,x-margin:x+wx+margin]
        patch=under[window]
        void=labels[window]==i
        if (patch[void,3].min()>211 or
                source[window][:,:,3].min()<239):
            continue
        # The ring may be textured. Require almost complete pigment support
        # and agreement, so a deliberately opened gap remains negative space.
        ring=cv2.dilate(void.astype(np.uint8),np.ones((3,3),np.uint8),
                        iterations=margin)>0
        keep=ring&~void
        donor=keep&(patch[:,:,3]>245)
        if donor.sum()<.56*keep.sum():
            continue
        paint=patch[:,:,:3]
        base=np.median(paint[donor],axis=0)
        scatter=np.linalg.norm(paint[donor]-base,axis=1)
        if np.quantile(scatter,.75)>37:
            continue
        reliable=donor&(np.linalg.norm(paint-base,axis=2)<55)
        # Weighted colour at each boundary. Dark designs that belonged to
        # the removed part do not supply a single pixel here.
        from portrait_ends import _nearest
        fill=_nearest(paint,reliable)
        tint=cv2.GaussianBlur(fill,(0,0),max(.68,min(wx,hy)*.24))
        old=patch[void,3:4].astype(np.float32)/255
        trust=old**3*np.clip((54.-np.linalg.norm(paint[void]-base,axis=1,keepdims=True))/37.,0.,1.)
        paint[void]=np.rint(trust*paint[void]+(1.-trust)*tint[void])
        patch[void,3]=255
        restored+=int(void.sum())
    return restored


def seal_interior(source,under,coverage,head):
    """Close narrow slots bounded by a clip and the inferred hair.

    Work outward from the bare plate. A legitimate new profile (for example
    an ear behind a large headdress) must never be joined to the old profile.
    """
    if head is None or not np.any(head):
        return 0
    size=min(head.shape)
    radius=max(2,min(10,round(.005*size)))
    x,y,w,h=cv2.boundingRect(head)
    pad=radius*9
    box=np.s_[max(0,y-pad):y+h+pad,max(0,x-pad):x+w+pad]
    src=source[box]
    base=under[box]
    claimed=coverage[box]
    gap=(base[:,:,3]<245)&(src[:,:,3]>212)&(claimed<105)
    if not gap.any():
        return 0
    mask=(head[box]>134)&(claimed>134)
    opaque=base[:,:,3]>238
    max_gap=radius*6+1
    xx=np.arange(mask.shape[1],dtype=np.int32)[None,:]
    near=np.zeros_like(mask)
    paint=np.zeros_like(base[:,:,:3],np.float32)
    for s in (1,-1):
        def local(z):return z[:,::s]
        prior=np.maximum.accumulate(np.where(local(mask),xx,-max_gap),axis=1)
        blocked=np.maximum.accumulate(np.where(local(src[:,:,3])<132,xx,-1),axis=1)
        stop=np.minimum.accumulate(np.where(local(opaque),xx,xx.shape[1])[:,::-1],axis=1)[:,::-1]
        eligible=(local(gap)&(prior>=blocked)&(prior>=0)&(stop<xx.shape[1])&(stop-prior<=max_gap))
        if not eligible.any():continue
        py,px=np.nonzero(eligible)
        contact=stop[py,px]
        depth=contact-px
        guide=local(base)
        sample=np.minimum(xx.shape[1]-1,contact+np.clip(np.rint(depth*.19).astype(int)+1,1,7))
        ink=guide[py,sample,:3].astype(np.float32)
        original=local(src)[py,px,:3].astype(np.float32)
        diff=original-ink
        chroma=np.linalg.norm(diff-diff.mean(1,keepdims=True),axis=1)
        trust=np.clip((51.-chroma)/35.,0.,1.)*np.clip((68.-abs(diff.mean(1)))/31.,0.,1.)
        trust*=np.clip((px-prior[py,px]-1.)/3.,0.,1.)*.33
        paint_part=ink+diff*trust[:,None]
        # A slot can be open air inside a forked clip. Require evidence
        # that it continued the same strand before extending its pigment.
        select=(guide[py,sample,3]>186)&(chroma<48)&(abs(diff.mean(1))<72)
        py,px,paint_part=py[select],px[select],paint_part[select]
        local(near)[py,px]=True
        local(paint)[py,px]=paint_part
    if not near.any():
        return 0
    # Seal very small interruptions and antialias *inside* the hidden overlap.
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
    depth=cv2.distanceTransform((src[:,:,3]>175).astype("uint8"),cv2.DIST_L2,5)
    links=(near|opaque).astype("uint8")
    m=cv2.morphologyEx(links,cv2.MORPH_CLOSE,kernel,iterations=radius)
    join=cv2.dilate(near.astype("uint8"),kernel,iterations=4)>0
    m=((m>0)&~opaque&join&(depth>radius*.32)).astype("uint8")
    n,ids,stats,_=cv2.connectedComponentsWithStats(m)
    keep=stats[:,4]>max(4,radius**2*.38)
    keep[0]=False
    bridge=cv2.dilate(keep[ids].astype('uint8'),kernel,iterations=2)
    shape=cv2.GaussianBlur(bridge.astype(np.float32),(0,0),max(.8,radius*.77))
    ramp=np.clip((shape-.26)/.31,0.,1.)
    use=(ramp>.005)&(base[:,:,3]<251)&(src[:,:,3]>205)
    if not use.any():
        return 0
    _,ids=cv2.distanceTransformWithLabels((~near).astype("uint8"),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
    lut=np.zeros((ids.max()+1,3),np.float32)
    lut[ids[near]]=paint[near]
    # Restrict colour diffusion to the new strip, never to the actual cut.
    new=lut[ids].astype(np.uint8)
    tint=cv2.GaussianBlur(new,(3,7),1.,sigmaY=1.35)
    rgb=.82*tint[use]+.18*new[use]
    a=base[use,3].astype(np.float32)/255.
    correction=(1.-a)*ramp[use]
    u=(correction/np.maximum(.001,correction+a))[:,None]
    base[use,:3]=np.rint(base[use,:3]*(1.-u)+rgb*u)
    base[use,3]=np.rint((a+correction)*255.)
    return int(use.sum())


def protect_uncovered(source,under,coverage):
    """Keep distant edits off the exposed artwork, with a free bleed for ink.

    The editor must be able to paint through an antialiased outline. If
    the source is put back right at the cut it creates a stationary copy of
    that outline when the part moves. Do not shrink newly revealed surfaces
    or redraw over a hidden silhouette using the old cutout.
    """
    h,w=source.shape[:2]
    bleed=max(2.,min(18.,.007*min(h,w)))
    gap=cv2.distanceTransform((coverage<46).astype("uint8"),cv2.DIST_L2,5)
    touched=0
    for y in range(0,h,192):
        src=source[y:y+192]
        base=under[y:y+192]
        distance=gap[y:y+192]
        stable=(src[:,:,3]>231)&(base[:,:,3]>231)
        protect=(distance>bleed)&stable&np.any(src!=base,axis=2)
        if not protect.any():
            continue
        # The transition ends inside the unmasked drawing. No straight
        # rectangular crop of a hand or a ribbon is ever used.
        t=np.clip((distance[protect,None]-bleed)/bleed,0.,1.)
        t=t*t*(3.-2.*t)
        base[protect]=np.rint(base[protect]*(1.-t)+src[protect]*t).astype(np.uint8)
        touched+=int(protect.sum())
    return dict(protected_px=touched,bleed_px=round(bleed,2))


def saved_parts(folder,spec):
    """Older jobs keep the original cut, never edit it while upgrading."""
    if (not spec.get("automatic") or
            not any((p["anchor"] in ("autohead","autowear") and "rim_pixels" not in p) or
                    (p["anchor"]=="autohead" and "trimmed_px" not in p)
                    for p in spec["parts"])):
        return {}
    if not all((folder/(name+".png")).is_file() for name in ("dressed","underpaint")):
        return {}
    with Image.open(folder/"dressed.png") as art, Image.open(folder/"underpaint.png") as bare:
        return dict(restored_parts(folder,spec["parts"],np.asarray(art.convert("RGBA")),
                                   np.asarray(bare.convert("RGBA"))))
