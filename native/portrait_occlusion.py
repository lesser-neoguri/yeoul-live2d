"""Resolve layer crossings in source space before a mesh moves.

Pixel colour votes are good seeds but bad cut lines. A pale fold, a printed
button or an antialiased outline may agree with both plates. Estimate the
depth of the *region*, then move the concealed paint behind the occluder.
"""
import cv2
import numpy as np


def _disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))


def _islands(mask,minimum):
    _,lab,st,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),8)
    small=st[:,cv2.CC_STAT_AREA]<minimum
    small[0]=False
    return small[lab]


def _anchored_ornament(a,src,delta,best,specific,keep,r):
    """Remove faint copies of moving hair still attached to a valid ornament.

    An ordinary connected-component pass cannot separate a painted bow
    from a false continuation touching it. Use two scales of support before
    checking islands again. Filtering affects ownership only, never the RGB.
    A piece with no backing must be restored, even with a poor colour match.
    """
    ink=(a>65)&(src[:,:,3]>135)
    exclusive=ink&(best>255)
    disputed=ink&(best<42)&(best+3<delta)
    if disputed.sum()<max(16, .20*ink.sum()):
        return keep|exclusive

    def density(mask,sigma):
        return cv2.GaussianBlur(mask.astype("float32"),(0,0),sigma*r,
                                borderType=cv2.BORDER_CONSTANT)

    support=density(specific|exclusive,1.8)
    seeds=(specific|exclusive)&(support>.035)&(support>.22*density(ink,1.8))
    local=density(seeds,1)
    yes=density(seeds,2.5)
    no=density(disputed,2.5)
    anchored=(yes>.13*no)&(local>.045)&(~disputed|(yes>.30*no))
    # Preserve the penumbra of a real painted piece.
    anchored|=((a<=65)|(src[:,:,3]<=135))&(yes>.30*no)&(yes>.022)
    known=(keep&anchored)|exclusive
    # Color coincidences along a strand can still form a fine dashed line.
    # Evaluate the *new* fragments, including those previously part of a hat.
    n,ids=cv2.connectedComponents(known.astype('uint8'))
    confident=known&ink&(delta<24)&(delta+18<best)
    count=np.bincount(ids[known],minlength=n)
    strong=np.bincount(ids[confident|exclusive],minlength=n)
    accept=(strong>=np.maximum(np.minimum(count,3),.18*count))|(count>.065*ink.sum())
    accept[0]=False
    return known&(accept[ids]|exclusive)


def ornament_trim(images,reference,loss):
    """Resolve remnants of an accessory mask already contradicted by hair.

    A low pixelwise error alone selects islands of skin, nose glints and ear
    outlines through an overfilled hat. Retain connected ornaments for which
    the source contains detail their backing cannot explain. No colour key.
    """
    alpha=images["headwear"][:,:,3]
    trim=(alpha>0)&(loss>43)&(reference[:,:,3]>120)
    x,y,w,h=cv2.boundingRect((alpha>0).astype("uint8"))
    area=np.s_[y:y+h,x:x+w]
    a=alpha[area]
    visible=(a>65)&~trim[area]
    src=reference[area]
    if not a.size:
        return trim
    # Reserve 256 for genuinely unpainted backing. A black plate over
    # white hair (error 255) still has a visible surface underneath.
    best=np.full(a.shape,256,np.int16)
    for name,layer in images.items():
        if name=="headwear":
            continue
        part=layer[area]
        err=cv2.absdiff(part[:,:,:3],src[:,:,:3]).max(2)
        np.minimum(best,err,out=best,where=part[:,:,3]>128)
    delta=loss[area].astype(np.int16)
    specific=visible&(src[:,:,3]>135)&(delta<36)&(delta+8<best)
    # Group adjacent antialiasing islands at the source resolution.
    r=int(np.clip(round(np.sqrt(np.count_nonzero(a>90))*.011),1,4))
    footprint=cv2.dilate(visible.astype("uint8"),_disk(r))
    n,ids,stats,_=cv2.connectedComponentsWithStats(footprint)
    total=np.bincount(ids[visible],minlength=n)
    votes=np.bincount(ids[specific],minlength=n)
    explained=np.bincount(ids[visible&(best<39)],minlength=n)
    weak=(votes<.18*total)&(explained>=.70*total)
    fragments=(total<.58*stats[:,4])|(total<.05*total.max())
    accepted=~(weak&fragments)
    accepted[0]=False
    keep=accepted[ids]
    # Reattach the full translucent rim only to surviving components.
    halo=cv2.dilate(keep.astype("uint8"),_disk(r))>0
    retained=(a>0)&~trim[area]&(keep|(halo&(a<=65)))
    registered=_anchored_ornament(a,src,delta,best,specific,retained,r)
    trim[area]=(a>0)&~registered
    return trim


def chroma_crossing(front,other,reference,overlap):
    """Find a visible trouser front underneath an open, similarly toned coat.

    RGB error alone can favour a dark lining over black denim. Separate a
    small monochrome exposure shift from the direction of the pigment change.
    Only accept a coherent alternate reading with support on the original
    image. A nearby shadow on a solid skirt must not open a hole in it.
    """
    n=int(overlap.sum())
    if n<64:
        return
    x,y,w,h=cv2.boundingRect(overlap.astype("uint8"))
    if h<.46*w:
        return
    box=np.s_[y:y+h,x:x+w]
    visible=overlap[box]
    ref=reference[box][:,:,:3].astype(np.float32)
    def error(image):
        delta=image[box][:,:,:3]-ref
        return np.ptp(delta,axis=2)+.30*np.abs(delta.mean(axis=2))
    loss,alt=error(front),error(other)
    wins=visible&(alt+5<loss)&(alt<22)
    if wins.sum()<.57*n:
        return
    r=int(np.clip(round(.028*w),2,11))
    local=cv2.boxFilter(wins.astype(np.float32),-1,(2*r+1,2*r+1))
    if (local>.73).sum()<.32*n:
        return
    yes,no=(np.zeros(overlap.shape,np.int16) for _ in range(2))
    # Normalise confidence to the regional ownership estimator's scale.
    yes[box]=np.rint(loss*2.65)
    no[box]=np.rint(alt*2.65)
    mask=np.zeros_like(overlap)
    mask[box]=wins
    return yes,no,mask


def ownership(front,other,overlap,loss,alt,wins):
    """A local consensus field with a narrow, source-guided boundary.

    Neighbourhoods are normalized by observed coverage. This also assigns the
    half-transparent outer stroke to its parent rather than a stationary sliver
    on the cloth underneath. Preserve coherent opposing evidence at crossings.
    """
    span=max(1.,np.sqrt(np.count_nonzero(other[:,:,3]>130)))
    r=int(np.clip(round(.018*span),2,11))
    active=(front[:,:,3]>0)&(other[:,:,3]>10)
    box=cv2.boundingRect(active.astype('uint8'))
    x,y,w,h=box
    result=np.zeros_like(active)
    if not w or not h:
        return result
    sl=np.s_[y:y+h,x:x+w]
    a,witness,yes=active[sl],overlap[sl],wins[sl]
    weak=witness&(alt[sl]+6<loss[sl])&(alt[sl]<64)
    no=witness&(loss[sl]+12<alt[sl])&(loss[sl]<54)
    def avg(m,rad):
        return cv2.boxFilter(m.astype('float32'),-1,(2*rad+1,)*2,
                             borderType=cv2.BORDER_CONSTANT)
    pos=avg(yes,r)+.24*avg(weak,r)
    neg=avg(no,r)
    seen=avg(witness,r)
    confident=(pos>1.05*neg)&(pos>.145*seen)
    # Low-contrast enclosed cells inherit their neighbours. This is not a
    # blanket dilation: large same-colour patches with no evidence stay put.
    wide=avg(confident&witness,2*r)
    near=wide>.41*avg(witness,2*r)
    region=confident|(near&(neg<.3*seen+.004))
    shape=_disk(r)
    region=cv2.morphologyEx(region.astype('uint8'),cv2.MORPH_CLOSE,shape)>0
    region&=~((neg>.48*seen)&(neg>2.4*pos)&(seen>.22))
    # Remove only small components born at this boundary. An isolated, intended
    # brooch or tie outside the overlap must retain its own topology.
    region&=~_islands(region,max(5,r*r))
    covered=cv2.dilate(region.astype('uint8'),shape)>0
    unresolved=a&covered&~region
    region|=unresolved&((neg<.09*seen)&near|(seen<.04))
    result[sl]=region&a
    return result


def sleeve_crossing(cut,front,sleeve,wins):
    """Keep a small patch of lapel ink from opening a hole for the entire arm.

    Depth padding enlarges a cut all the way to the radius of a moving cuff.
    With a pale coat even one indistinct colour vote can then expose a large
    wedge of the *inside* of the sleeve. Test connected support first, while
    the original silhouette and unfilled colour witnesses are available.
    """
    span=np.sqrt(np.count_nonzero(sleeve[:,:,3]>128))
    if span<10 or not cut.any():
        return cut
    # Count the source pixels where this arm clearly explains the painting.
    n,idx,stats,_=cv2.connectedComponentsWithStats(cut.astype(np.uint8))
    area=stats[:,cv2.CC_STAT_AREA]
    extent=stats[:,2:4].max(axis=1)
    support=np.bincount(idx[wins],minlength=n)
    outline=(front[:,:,3]<180)|(sleeve[:,:,3]<180)
    contact=np.bincount(idx[outline&cut],minlength=n)
    substantial=(area>=.0016*span**2)|(extent>=.11*span)
    # Preserve fine fingers, buttons and lace at the real silhouette.
    strong=(support>=.76*area)&((contact>0)|(extent>=.045*span))
    rim=(contact>=.24*area)&(support>=.36*area)
    keep=substantial|strong|rim
    keep[0]=False
    proven=keep[idx]
    # Small broken votes just beside a confirmed crossing are part of it.
    if not (cut&~proven).any():
        return cut
    close=cv2.dilate(proven.astype(np.uint8),_disk(max(1,round(.018*span))))>0
    linked=np.bincount(idx[close&cut],minlength=n)>0
    return (keep|linked)[idx]&cut


def settle(original,remaining):
    """Discard crumbs created by depth assignment, never original details."""
    cut=(original>0)&(remaining==0)
    if not cut.any():
        return cut
    radius=int(np.clip(round(np.sqrt((original>120).sum())*.009),1,6))
    near=cv2.dilate(cut.astype('uint8'),_disk(radius))>0
    n,lab,stats,_=cv2.connectedComponentsWithStats((remaining>0).astype('uint8'))
    contact=np.bincount(lab[near&~cut],minlength=n)
    area=stats[:,cv2.CC_STAT_AREA]
    loose=(area<max(10,9*radius**2))&(contact>=.38*area)
    loose[0]=False
    cut|=loose[lab]
    return cut


def _rim_path(eligible,strength,d):
    """Find an unbroken path on a colour edge, limiting transverse motion."""
    h,w=eligible.shape
    step=int(np.clip(round(.048*d),2,8))
    rank=np.where(eligible,strength,-5.).astype(np.float32)
    prev=np.zeros(w,np.float32)
    jump=np.zeros((h,w),np.int16)
    offsets=np.arange(-step,step+1)
    travel=.16*np.abs(offsets)+.12*offsets**2
    for i in range(h):
        sample=np.pad(prev,step,constant_values=-1.e6)
        motion=np.lib.stride_tricks.sliding_window_view(sample,len(offsets))-travel
        index=np.argmax(motion,axis=1)
        jump[i]=offsets[index]
        prev=rank[i]+motion[np.arange(w),index]
    chosen=np.empty(h,np.int32)
    col=np.argmax(prev)
    for i in range(h-1,-1,-1):
        chosen[i]=col
        col+=jump[i,col]
    return chosen,rank[np.arange(h),chosen]


def _side_fold(cloth,rear,center,level,d):
    """Trace the inner edge of a hanging side fold down from the front hem."""
    cy0=max(0,round(level-.48*d))
    mask=cloth[cy0:,:center,3]>132
    x0,y0,w,h=cv2.boundingRect(mask.astype(np.uint8))
    if min(w,h)<.9*d:
        return None
    sl=np.s_[cy0:cy0+y0+h,x0:center]
    canvas=cloth[sl]
    mask=canvas[:,:,3]>135
    h,w=mask.shape
    xx=np.arange(w)
    start=mask.argmax(1)
    inside=cv2.distanceTransform(mask.astype(np.uint8),cv2.DIST_L2,5)
    eligible=(inside>.038*d)&(xx[None,:]>=start[:,None]+max(4,.094*d))
    eligible&=xx[None,:]<w-.65*d
    behind=rear[sl]
    limit=np.where(behind.any(1),behind.argmax(1),w)
    eligible&=xx[None,:]<limit[:,None]+.028*d
    palette=canvas[:,:,:3].astype(np.float32)
    blur=cv2.GaussianBlur(palette,(0,0),max(.48,.009*d))
    def contrast(r):
        return np.linalg.norm(np.roll(blur,r,axis=1)-np.roll(blur,-r,axis=1),axis=2)
    fine=np.minimum(3.,contrast(1)/68.)
    wide=np.minimum(2.,contrast(max(3,round(.081*d)))/63.)
    width=np.maximum(0,(xx[None,:]-start[:,None])/d)
    merit=fine+.84*wide-.78*np.maximum(0.,width-1.74)
    edge,score=_rim_path(eligible,merit,d)
    coherent=score>.96
    if coherent.sum()<.64*h:
        return None
    reliable=np.flatnonzero(coherent)
    if reliable[0]>.48*d or reliable[-1]<.76*h:
        return None
    # Use the first interior colour after the edge, preserving trim pigment.
    # When there is a second contrast with the opposite sign a few
    # pixels inward, the two edges belong to one ribbon of piping.
    # Keep the ribbon on the outside including its inked contour.
    row=np.arange(h)
    offsets=np.arange(max(2,round(.018*d)),max(6,round(.155*d)))
    tests=np.clip(edge[:,None]+offsets,1,w-2)
    change=np.roll(blur,-1,axis=1)-np.roll(blur,1,axis=1)
    along=change[row,edge]
    across=change[row[:,None],tests]
    response=-np.sum(across*along[:,None],axis=2)
    response/=np.maximum(18,np.linalg.norm(along,axis=1))[:,None]
    best=response.argmax(1)
    shift=np.where(response[row,best]>48,offsets[best],0)
    inside_edge=edge+shift
    inside_edge=cv2.medianBlur(inside_edge.astype(np.float32)[:,None],5).ravel()
    inside_edge[reliable[-1]+1:]=inside_edge[reliable[-1]]
    # A subpixel boundary prevents a one-pixel staircase from turning
    # into separate dark flecks when the cloth crosses skin.
    smooth=cv2.GaussianBlur(inside_edge[:,None],(1,0),max(.82,.034*d)).ravel()
    boundary=smooth+x0+max(2,.026*d)
    return cy0,boundary



def _hem_contour(paint,seam,d):
    """Keep the ink of the upper ruffle while removing column-to-column speckle."""
    h,w=paint.shape[:2]
    # Restrict the refinement to the few pixels beside the observed seam.
    reach=max(1,min(4,round(.041*d)))
    step=np.arange(-reach,reach+1)
    rows=np.rint(seam).astype(int)[:,None]
    y=(rows+step).clip(2,h-2)
    x=np.arange(w)[:,None]
    hi=paint[y-2,x,:3].astype(np.float32)
    lo=paint[y,x,:3].astype(np.float32)
    edge=np.linalg.norm(hi-lo,axis=2)
    # Select a coherent edge, preferring the last inked pixel where it
    # touches the rear colour. A large step in the data is a real pleat.
    reward=np.minimum(2.,edge/75.)-.23*np.abs(step[None,:])
    reward+=.16*(step>0)[None,:]
    target=np.take_along_axis(y,reward.argmax(1)[:,None],axis=1)[:,0]
    col=np.arange(w)
    amount=np.linalg.norm(paint[target,col,:3].astype(np.float32)-
                          paint[target+1,col,:3],axis=1)
    target=target+np.minimum(.55,amount/115.)
    distance=np.arange(-4,5)
    ids=(x+distance[None,:]).clip(0,w-1)
    sigma=max(.9,min(2.2,.025*d))
    weight=np.exp(-.5*(distance/sigma)**2)
    neighbours=target[ids]
    mask=weight[None,:]*(np.abs(neighbours-target[:,None])<=max(2,.056*d))
    return ((mask*neighbours).sum(1)/mask.sum(1)).astype(np.float32)


def continuous_drape(images,stance):
    """Keep the lining behind both legs throughout a turn.

    A colour vote can prove the *depth* of an overlap. Using that overlap
    as the cut itself leaves a stationary leg-shaped stencil in a moving
    skirt. Recover the continuous painting, locate the front hem where the
    legs become visible and split there instead. Use the same warp on both
    sides of this joint.
    """
    if (not getattr(stance,"free_panel",False) or
            not {"bottomwear","bottomwearBack","legwear"}<=images.keys()):
        return False
    front=images["bottomwear"]
    back=images["bottomwearBack"]
    leg=images["legwear"][:,:,3]>142
    d=stance.unit
    if (stance.waist is None or stance.hem is None or d<4 or
            min(front.shape[:2])<8):
        return False
    votes=leg&(back[:,:,3]>130)&(front[:,:,3]<88)
    # A sleeve, decoration or a small sliver in the original cut cannot
    # determine a whole hem. Look for a persistent leg-width transition.
    if votes.sum()<.85*d*d:
        return False
    run=max(3,round(.13*d))
    band=cv2.boxFilter(votes.astype(np.uint8),cv2.CV_32F,(1,run),
                       anchor=(0,0),borderType=cv2.BORDER_CONSTANT)
    stable=(band>.83)&votes
    x=np.flatnonzero(stable.sum(0)>.37*d)
    if len(x)<.62*d:
        return False
    y=stable.argmax(0)[x]
    median=np.median(y)
    use=(y>=median-.94*d)&(y<=median+.89*d)
    if (use.sum()<.60*d or median<stance.waist+.40*d or
            median>stance.hem-1.22*d):
        return False
    # A second overlapping front panel across the shins is a distinct fold.
    # Keep the original layering when the votes would cover such a panel.
    leg_band=leg&((front[:,:,3]>145)|(back[:,:,3]>145))
    lower=leg_band[round(median+.78*d):]
    if lower.sum()<.36*d*d or np.mean((front[round(median+.78*d):,:,3]>145)[lower])>.085:
        return False
    seam=np.interp(np.arange(front.shape[1]),x[use],y[use]).astype(np.float32)
    filtered=cv2.medianBlur(seam.reshape(1,-1),5)[0]
    seam=np.where(np.abs(filtered-seam)>.041*d,filtered,seam)
    # Keep the put-back region small so fine trim is not doubled on a
    # transparent background. Place the return at the current waist depth.
    whole=front.copy()
    restore=back[:,:,3]>front[:,:,3]
    whole[restore]=back[restore]
    seam=_hem_contour(whole,seam,d)
    height,width=whole.shape[:2]
    yy=np.arange(height)[:,None]
    foreground=np.clip(seam[None,:]-yy,0.,1.).astype(np.float32)
    # Let the lining pass behind the leg, but keep the facing on the
    # outside. Cutting *every* fold at the height of the first open leg
    # produces a square notch as soon as the skirt swings in front of it.
    center=int(np.clip(round(stance.center),0,width))
    for direction,stop in ((1,center),(-1,width-center)):
        if stop<d:
            continue
        fold=_side_fold(whole[:,::direction],votes[:,::direction],stop,median,d)
        if fold is None:
            continue
        row,boundary=fold
        # End the transverse edge where it meets the facing. The last
        # few leg votes can travel down a near-vertical leg silhouette.
        columns=np.rint(boundary).astype(int).clip(0,stop-1)
        heights=seam[::direction][columns]
        contact=np.flatnonzero(heights<=np.arange(len(boundary))+row+max(2.,.052*d))
        if len(contact):
            j=contact[0]
            foreground[round(heights[j])+1:,::direction][:,:columns[j]+1]=0.
        outer=foreground[row:row+len(boundary),::direction]
        facing=np.clip(boundary[:,None]-np.arange(stop)[None,:],0.,1.)
        np.maximum(outer[:,:stop],facing,out=outer[:,:stop])
    # Soften the *new* split only. The original outer alpha and the
    # painted line are retained, even at the narrow end of a pleat.
    keep=cv2.GaussianBlur(foreground,(0,0),.43)
    overlap=cv2.dilate((foreground<1.).astype(np.uint8),_disk(max(2,round(.11*d))))>0
    back[:]=0
    back[overlap]=whole[overlap]
    front[:]=whole
    front[:,:,3]=np.rint(whole[:,:,3]*keep).astype(np.uint8)
    front[front[:,:,3]==0,:]=0
    return True


def join_trousers(images,ref):
    """Reconnect a continuous fabric parsed as tiny shorts plus two legs.

    A true hem has overlapping plates, exposed skin, an outline, or a colour
    break. Only recover a shallow V-shaped join supported across both legs.
    """
    if "legwear" not in images or "bottomwear" not in images or "bottomwearBack" in images:
        return
    top=images["bottomwear"]
    leg=images["legwear"]
    a=top[:,:,3]>150
    b=leg[:,:,3]>150
    _,_,w,h=cv2.boundingRect(a.astype("uint8"))
    if w<30 or not h:
        return
    rows=np.arange(len(a))[:,None]
    hem=len(a)-1-np.argmax(a[::-1],0)
    hip=np.argmax(b,0)
    lap=hem-hip
    r=max(3,round(.037*w))
    valid=(a.any(0)&b.any(0)&(lap>=-1)&(hem>=r)&(hem+r<len(a)))
    x=np.flatnonzero(valid)
    if (len(x)<.69*w or np.median(lap[x])>.18*h or
            np.percentile(lap[x],80)>.29*h or
            np.ptp(hem[x])<.065*w or
            np.percentile(hem[x],90)>len(a)-.73*w):
        return
    y=hem[x]
    # Avoid colour transfer from a hand or overlapping long hair.
    free=ref[:,:,3]>206
    for key in ("handwear","handwear-r","handwear-l","front hair","topwear","objects"):
        if key in images:
            free&=images[key][:,:,3]<12
    visible=free[y-r,x]&free[y+r,x]&free[y,x]
    if visible.sum()<.42*w:
        return
    samples=ref[:,:,:3].astype(np.int16)
    color=np.abs(samples[y-r,x]-samples[y+r,x]).max(1)
    seam=samples[y,x].mean(1)
    ends=np.minimum(samples[y-r,x].mean(1),samples[y+r,x].mean(1))
    if np.median(color[visible])>46 or np.mean(seam[visible]<ends[visible]-34)>.38:
        return
    join=(np.abs(rows-hem)<=2.75*r)&valid&free
    # Keep the real silhouette, with exactly the same diffuse sample on
    # both sides of the internal edge. The hand stays on its own mesh.
    inside=cv2.erode(free.astype("uint8"),_disk(2))!=0
    region=join&inside
    coverage=cv2.distanceTransform(region.astype('uint8'),cv2.DIST_L2,5)
    mix=np.minimum(1.,coverage/max(2.,.86*r))
    for part in (top,leg):
        edit=region&(part[:,:,3]>0)
        weight=mix[edit,None]
        part[edit,:3]=np.rint(part[edit,:3]*(1-weight)+ref[edit,:3]*weight)
    return float(np.max(hem[valid]))


def _margin(cut,front,width):
    if not cut.any():
        return cut
    dist=cv2.distanceTransform((~cut).astype("uint8"),cv2.DIST_L2,5)
    # Require a coherent front witness. A lone dark fold is an unreliable
    # predictor, particularly near a cuff, a transparent hem, or a print.
    size=max(3,round(width*.22)|1)
    support=cv2.boxFilter(front.astype('float32'),-1,(size,size))
    near=cv2.distanceTransform((support<.44).astype('uint8'),cv2.DIST_L2,5)
    return cut|((dist<width)&(dist<near*.83))


def sleeve_margin(cut,shown,d,arm=None,origin=(0,0)):
    """Limit the sweep margin near a sewn shoulder, along its fitted bone.

    At the socket a full cuff-width margin can slice straight through a
    shoulder strap. Keep the observed crossing even there, but grow the
    hidden allowance with distance down the arm. A hand raised back over its
    own shoulder still needs the full moving allowance.
    """
    full=_margin(cut,shown,.94*d)
    if not arm or arm.get("linked") or not cut.any():
        return full
    sx,sy=arm["shoulder"]
    ex,ey=arm["elbow"]
    length=np.hypot(ex-sx,ey-sy)
    if length<.4*d:
        return full
    wx,wy=arm["wrist"]
    yy,xx=np.ogrid[:cut.shape[0],:cut.shape[1]]
    x=xx.astype(np.float32)+origin[0]
    y=yy.astype(np.float32)+origin[1]
    t=((x-sx)*(ex-sx)+(y-sy)*(ey-sy))/length
    radius=np.hypot(x-sx,y-sy)
    wrist=np.hypot(x-wx,y-wy)
    reach=np.maximum((t-.03*d)/min(1.48*d,.8*length),(radius/d-.87)/.82)
    reach=np.maximum(reach,1.-wrist/d+.94)
    reach=np.clip(reach,0.,1.)
    gap=cv2.distanceTransform((~cut).astype("uint8"),cv2.DIST_L2,5)
    limit=max(1.1,.032*d)+.94*d*reach**2*(3.-2.*reach)
    return full&(gap<=limit)


def _opening_edge(image,hidden,shown,unit):
    """Continue an open coat edge past the point where pants turn away.

    Track the original inside seam, not a dilated imprint of the leg. Use only
    sustained two-material evidence at adjacent, actually visible rows. Reflect
    the inputs for the opposite side. A closed skirt needs no inferred slit.
    """
    w=hidden.shape[1]
    first=hidden.argmax(1)
    y=np.flatnonzero(hidden.sum(1)>.49*unit)
    if len(y)<1.2*unit:
        return
    t=np.arange(w)
    near=shown[y]&(t<first[y,None])&(t+.65*unit>first[y,None])
    rows=y[(near.sum(1)>max(2,.066*unit))&(near&(t+.14*unit>first[y,None])).any(1)]
    if len(rows)<max(.44*len(y),.85*unit):
        return
    # A visible front with an abrupt change of depth is not this case.
    keep=np.diff(rows)==1
    if keep.mean()<.86 or np.percentile(np.abs(np.diff(first[rows]))[keep],94)>2:
        return
    start,end=rows[0],int(y[-1])+1
    extent=np.arange(start,end)
    vx,vy,x0,y0=cv2.fitLine(np.float32([first[rows],rows]).T,cv2.DIST_HUBER,0,.01,.01).ravel()
    if abs(vy)<.72:
        return
    slope=vx/vy
    prior=(extent-y0)*slope+x0
    if np.percentile(np.abs(prior[rows-start]-first[rows]),85)>.15*unit:
        return
    # Measure contrast on opposite sides rather than the centre of the ink.
    # A button or secondary fold should not attract the continuation.
    reach=max(3,round(.078*unit))
    left=max(0,int(prior.min()-.56*unit)-reach)
    right=min(w,int(prior.max()+.56*unit)+reach+1)
    if right-left<2*reach+3:
        return
    patch=image[start:end,left:right]
    rgb=cv2.GaussianBlur(patch[:,:,:3].astype(np.float32),(3,3),.65)
    delta=np.roll(rgb,reach,1)-np.roll(rgb,-reach,1)
    columns=np.arange(left,right)
    ref=first[rows]-left
    if np.any((ref<reach)|(ref>=right-left-reach)):
        return
    tone=np.median(delta[rows-start,ref],axis=0)
    strength=np.linalg.norm(tone)
    if strength<19:
        return
    agreement=np.clip(delta@(tone/strength)/strength,-.25,1.)
    valid=cv2.erode(patch[:,:,3],np.ones((1,2*reach+1),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)>160
    anchor=np.zeros(len(prior),bool)
    anchor[rows-start]=True
    prior[anchor]=first[rows]
    sigma=np.where(anchor,max(1.8,.053*unit),.24*unit)
    dist=(columns-prior[:,None])/sigma[:,None]
    strength_x=np.linalg.norm(cv2.Sobel(rgb,cv2.CV_32F,1,0),axis=2)
    merit=agreement+.56*np.minimum(strength_x/180,1.)-.36*dist**2
    merit[~valid]-=2
    # Dynamic programming keeps a continuous edge through anti-aliased turns.
    offsets=np.arange(-2,3)
    index=np.arange(right-left)+offsets[:,None]
    weight=.27*(offsets[:,None]+slope)**2
    weight=np.where((index<0)|(index>=right-left),np.inf,weight)
    index=np.clip(index,0,right-left-1)
    parents=np.empty(merit.shape,np.int8)
    score=merit[0]
    for i in range(1,len(merit)):
        candidates=score[index]-weight
        parents[i]=offsets[candidates.argmax(0)]
        score=merit[i]+candidates.max(0)
    path=np.empty(len(merit),np.int32)
    path[-1]=score.argmax()
    for i in range(len(merit)-1,0,-1):
        path[i-1]=path[i]+parents[i,path[i]]
    witness=valid[np.arange(len(path)),path]&(agreement[np.arange(len(path)),path]>.41)
    if witness.mean()<.76:
        return
    stop=int(np.flatnonzero(witness)[-1])+1
    if np.any(np.diff(np.r_[-1,np.flatnonzero(witness[:stop]),stop])>.50*unit):
        return
    return extent[:stop],path[:stop]+left


def follow_opening(image,hidden,shown,unit,rear):
    """Place lining behind pants and the two continuous lapels above them."""
    if hidden.sum()<unit**2 or shown.sum()<.4*unit**2:
        return
    box=cv2.boundingRect(hidden.astype('uint8'))
    if box[3]<max(1.5*unit,.8*box[2]):
        return
    for step in (1,-1):
        edge=_opening_edge(image[:,::step],hidden[:,::step],shown[:,::step],unit)
        if edge is None:
            continue
        rows,path=edge
        target=rear[:,::step]
        # Extend very slightly past the stroke into the lining. The back and
        # front share UVs. Avoid replacing the facing with a cutout of a hand.
        seam=path+max(1,round(.025*unit))
        end=hidden[:,::step].argmax(1)[rows]
        cols=np.arange(target.shape[1])
        band=(cols>=seam[:,None])&(cols<=np.maximum(end,seam+.44*unit)[:,None])
        target[rows]=(target[rows]&(cols>=seam[:,None]))|band


def seam_reference(ref,images):
    """Keep the body-frame artwork before the head and its occluders rotate."""
    view=ref.copy()
    for key in ("front hair","face","headwear","neckwear","objects","ears-l","ears-r","earwear"):
        if key in images:view[images[key][:,:,3]>21,3]=0
    rear=images.get("back hair")
    if rear is not None:
        # Fine tendrils can wrap in front of the shirt.
        error=cv2.absdiff(rear[:,:,:3],ref[:,:,:3]).max(axis=2)
        view[(rear[:,:,3]>164)&(error<14),3]=0
    return view


def shoulder_seams(pieces,arms,ref,unit):
    """Re-register ink at a sewn sleeve cap on its visible owner only.

    The arm and lapel are independently redrawn behind one another. At a
    sewn junction this can erase a few pixels of an epaulette or fold. Work
    on their original body grid before splitting loose sleeves. Do not use
    the reference at the wrist, at a held prop or under a moving lock.
    """
    if ref is None or not arms or unit<=0:return 0
    coat=next((p for p in pieces if p["name"]=="topwear"),None)
    if coat is None:return 0
    total=0
    for side,arm in arms.items():
        if arm.get('linked') or arm.get('raised'):continue
        limb=next((p for p in pieces if p.get("limb")==side and p["name"].startswith("handwear")),None)
        if limb is None:continue
        sx,sy=arm["shoulder"]
        ex,ey=arm["elbow"]
        length=np.hypot(ex-sx,ey-sy)
        if length<.64*unit:continue
        r=round(unit*1.06)
        x0,y0=max(0,round(sx)-r),max(0,round(sy)-r)
        x1,y1=min(ref.shape[1],round(sx)+r+1),min(ref.shape[0],round(sy)+r+1)
        if x0>=x1 or y0>=y1:continue
        src=ref[y0:y1,x0:x1]
        local=[]
        for p in pieces:
            if p is not limb and p is not coat and p["name"]!="CoatUnderSleeve":continue
            u,v=p["x"],p["y"]
            data=p["rgba"]
            l,t=max(x0,u),max(y0,v)
            h,w=data.shape[:2]
            i,j=min(x1,u+w),min(y1,v+h)
            if i<=l or j<=t:continue
            roi=np.s_[t-y0:j-y0,l-x0:i-x0]
            a=data[t-v:j-v,l-u:i-u]
            frame=np.zeros_like(src)
            frame[roi]=a
            local.append((p is limb,frame,a,roi))
        arm_alpha=next((frame[:,:,3] for sleeve,frame,_,_ in local if sleeve),None)
        shirt=[frame[:,:,3] for sleeve,frame,_,_ in local if not sleeve]
        if arm_alpha is None or not shirt:continue
        fabric=np.maximum.reduce(shirt)
        if np.count_nonzero((arm_alpha>72)&(fabric>72))<.006*unit**2:continue
        yy,xx=np.ogrid[y0:y1,x0:x1]
        dx,dy=xx-sx,yy-sy
        along=(dx*(ex-sx)+dy*(ey-sy))/length
        radius=np.hypot(dx,dy)
        allow=np.minimum((.39*unit-along)/(.18*unit),(.92*unit-radius)/(.20*unit))
        for bone in arms.values():
            wx,wy=bone["wrist"]
            allow=np.minimum(allow,(np.hypot(xx-wx,yy-wy)/unit-1.18)/.32)
        # An ink path can cross a narrow underlap, but must not extend
        # from the seam to the middle of the shirt or the chest mesh.
        inside=(arm_alpha>68).astype('uint8')
        seam=np.abs(cv2.distanceTransform(inside,cv2.DIST_L2,5)-
                    cv2.distanceTransform(1-inside,cv2.DIST_L2,5))
        gap=cv2.distanceTransform((fabric<50).astype('uint8'),cv2.DIST_L2,5)
        allow=np.minimum(allow,(.26*unit-np.maximum(seam,gap))/(.12*unit))
        outward=-1 if side=="L" else 1
        allow=np.minimum(allow,(dx*outward+.21*unit)/(.16*unit))
        # Exclude unregistered colours. Use neighbourhood evidence so the
        # actual line between two nearly matching pale parts can be darker.
        stack=np.zeros_like(src,dtype=np.float32)
        for _,frame,_,_ in local:
            alpha=frame[:,:,3:]/255.
            stack[:,:,:3]+=alpha*(frame[:,:,:3]-stack[:,:,:3])
            stack[:,:,3:]+=alpha*(255.-stack[:,:,3:])
        diff=np.max(np.abs(stack[:,:,:3]-src[:,:,:3]),axis=2)
        match=(diff<43.)&(src[:,:,3]>224)&(stack[:,:,3]>202)
        close=cv2.GaussianBlur(match.astype(np.float32),(0,0),max(1.,unit*.044))
        allow=np.minimum(allow,(close-.28)/.28)
        allow*=((stack[:,:,3]>194)&(src[:,:,3]>232))
        mix=np.clip(allow,0.,1.)
        mix=mix*mix*(3.-2.*mix)
        opacity=np.ones_like(mix)
        for _,frame,a,roi in reversed(local):
            weight=mix*opacity
            use=(weight[roi]>.002)&(a[:,:,3]>19)
            total+=int((use&(diff[roi]>4)).sum())
            rgb=a[use,:3].astype(np.float32)
            val=rgb+weight[roi][use,None]*(src[roi][use,:3]-rgb)
            a[use,:3]=np.rint(val).clip(0,255).astype(np.uint8)
            opacity*=1.-frame[:,:,3]/255.
    return total


def coat_lining(image, depth, hidden, shown, unit, rear):
    """Carry the *entire* back of an open coat behind the legs.

    A dilated imprint of a pair of legs leaves an island of lining in front
    between the knees. Use the measured, occluded fabric as a depth sample.
    Require two persistent nearer facings; an ordinary dress or a noisy
    depth pass must retain the colour-based order.
    """
    if depth is None or depth.shape != hidden.shape or unit < 5:
        return 0
    solid = image[:,:,3] > 160
    covered = hidden & solid
    rows = np.flatnonzero(covered.sum(1) > .65*unit)
    if len(rows) < 1.35*unit:
        return 0
    central = np.median(depth[covered])
    if central >= 250 or np.median(np.abs(depth[covered]-central)) > 8:
        return 0
    mid = np.median(np.nonzero(covered)[1])
    y,x = np.ogrid[:len(depth),:depth.shape[1]]
    lower = y >= rows[0]
    near = solid & lower & (depth < central-14)
    sides = []
    for side in (x < mid-.4*unit, x > mid+.4*unit):
        band = near & side
        if np.count_nonzero(band.sum(1) > .16*unit) < .65*len(rows):
            return 0
        sides.append(np.median(depth[band]))
    cutoff = (central+max(sides))*.5
    back = (depth > cutoff) & solid & lower
    if np.count_nonzero(back & covered) < .86*covered.sum():
        return 0
    # Only propagate depth along connected cloth, not through empty space
    # or to an unrelated accessory at the same distance.
    _,labels = cv2.connectedComponents(back.astype(np.uint8))
    votes = np.bincount(labels[covered],minlength=int(labels.max())+1)
    votes[0] = 0
    if votes.max() < .78*covered.sum():
        return 0
    lining = labels == votes.argmax()
    if (lining & shown).sum() > max(.15*unit**2, .18*(shown & lower).sum()):
        return 0
    # Preserve the rendered strokes where the lining turns into the two
    # front panels. Keep the old waistband order above the leg overlap.
    active = lower & (image[:,:,3] > 0)
    extended = cv2.dilate(lining.astype(np.uint8),_disk(2)) > 0
    target = lining | (extended & ~solid)
    if (target & ~rear).sum() < .20*unit**2:
        return 0
    rear[active] = target[active]
    return int(lining.sum())


def underlap(portrait,pieces):
    """Insert continuous backing *behind* pants and hands on the same UV grid."""
    mask=getattr(portrait,'coat_rear',None)
    extra=getattr(portrait,'strap_underlap',None)
    if extra is not None:
        mask=(mask if mask is not None else False)|(extra[:,:,3]>0)
    if mask is None or not mask.any():
        return
    plate=next((p for p in pieces if p['name']=='topwear'),None)
    if not plate or not plate.get('body_grid') or plate['params']:
        return
    x,y=plate['x'],plate['y']
    h,w=plate['rgba'].shape[:2]
    # Use the same lattice as the front even if one part is almost empty.
    # Expand by integral pixels if a whole end was hidden in the source.
    l,t,r,b=cv2.boundingRect(mask.astype('uint8'))
    x0,y0=min(x,l),min(y,t)
    x1,y1=max(x+w,l+r),max(y+h,t+b)
    sl=np.s_[y0:y1,x0:x1]
    raw=portrait.upper_backing[sl]
    cut=mask[sl]
    base=np.zeros_like(raw)
    base[y-y0:y+h-y0,x-x0:x+w-x0]=plate['rgba']
    source=base.copy()
    source[cut]=raw[cut]
    if extra is not None:
        strap=extra[sl][:,:,3]>0
        source[strap]=extra[sl][strap]
    visible=source[:,:,3]>0
    d=portrait.unit
    arms=np.zeros_like(cut)
    pants=np.zeros_like(cut)
    for name,(removed,shown) in portrait.depth_regions.items():
        # Move the seam inside the garment, beyond the swept silhouette.
        # Preserve lapels or trim where the photograph supports the inverse
        # ordering. A loose cuff travels farther than a held waistband.
        if name.startswith('handwear'):
            side={"handwear-r":"L","handwear-l":"R"}.get(name)
            arm=getattr(getattr(portrait,"skeleton",None),"arms",{}).get(side)
            arms|=sleeve_margin(removed[sl]&cut,shown[sl],d,arm,(x0,y0))
        else:
            pants|=_margin(removed[sl]&cut,shown[sl],.48*d)
    # Three-way overlap: hand > trousers > lining. The reference contains
    # only the hand here. Continue the confirmed lining through that shadow
    # so a bent elbow cannot leave its negative silhouette on the trousers.
    if pants.any() and arms.any():
        distance=cv2.distanceTransform((~pants).astype("uint8"),cv2.DIST_L2,5)
        for key in ("legwear","bottomwear"):
            if key not in portrait.depth_regions:
                continue
            hidden,front=portrait.depth_regions[key]
            if hidden.sum()<4*front.sum() or hidden.sum()<.22*d*d:
                continue
            start=np.min(np.nonzero(hidden)[0])-y0
            rows=np.arange(len(cut))[:,None]
            pants|=arms&(rows>start-.32*d)&(distance<1.48*d)
    if extra is not None:
        arms|=strap
        pants&=~strap
    pants|=cut&~arms
    if "legwear" in portrait.depth_regions:
        hidden,shown=portrait.depth_regions["legwear"]
        follow_opening(source,hidden[sl],shown[sl],d,pants)
        depth = getattr(portrait,"coat_depth",None)
        if depth is not None and getattr(portrait.skeleton,"coat_end",None) is not None:
            pixels = coat_lining(source,depth[sl],hidden[sl],shown[sl],d,pants)
            if pixels:
                portrait.skeleton.lining_pixels=pixels
    pants&=visible
    arms&=visible&~pants
    remaining=visible&~(arms|pants)
    if not (remaining&(source[:,:,3]>32)).any():
        return
    # Do not put the wrist's negative silhouette on a lapel. The sleeve
    # backing sits in front of trousers but below the arm it belongs to.
    # A plain fitted torso is the support for *all* garment depths. If it
    # covers the rear panel the training suit reappears as a horizontal
    # stripe across the shirt, even with no motion at all.
    floor=max((i+1 for i,p in enumerate(pieces) if p.get('group')==('Body','Foundation')),default=0)
    behind=next((i for i,p in enumerate(pieces) if i>=floor and p.get('body_grid')),pieces.index(plate))
    middle=next((i for i,p in enumerate(pieces) if i>=behind and p.get('limb')),behind)
    support=_disk(max(2,round(d*.073)))
    opaque=source[:,:,3]==255
    def add(key,region,index):
        if not np.any(region&(source[:,:,3]>32)):
            return
        panel=source.copy()
        lap=cv2.dilate(region.astype('uint8'),support)>0
        panel[~(region|(lap&opaque))]=0
        pieces.insert(index,dict(plate,name=key,rgba=panel,group=('Clothing','Rear')))
    # The detected inside edge can return a few ink pixels previously
    # attributed to a leg. They were transparent in the trimmed front.
    base[remaining&cut]=source[remaining&cut]
    base[~remaining]=0
    if (x0,y0,x1,y1)!=(x,y,x+w,y+h):
        # Chest returns, backing and seam reference share the original shirt
        # lattice. A component hidden all the way to an edge widens them too.
        def expand(a):
            out=np.zeros_like(base)
            out[y-y0:y+h-y0,x-x0:x+w-x0]=a
            return out
        for part in pieces:
            if (part is not plate and part["name"].startswith("topwear") and
                    part["x"]==x and part["y"]==y and part["rgba"].shape==(h,w,4)):
                part.update(x=x0,y=y0,rgba=expand(part["rgba"]))
                if "seam_source" in part:
                    part["seam_source"]=expand(part["seam_source"])
    plate.update(x=x0,y=y0,rgba=base)
    add('CoatUnderSleeve',arms,middle)
    add('CoatUnderlay',pants,behind)
    return int(np.count_nonzero(arms|pants))
