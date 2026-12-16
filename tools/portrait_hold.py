"""Complete a supported hand *before* PSD separation, in the original pose.

A single, reduced full-body clean pass can move a palm onto a cuff or
hair tie. Use a second, local masked edit only for a broad object actually
supported by an upturned arm. Keep the edited hand on the arm and use a
separate original-ink layer for the object in every visibility state.
"""
import cv2
import numpy as np
from PIL import Image


PROMPT="Remove the object and its contents from the outstretched hand. Show the entire empty hand in the same position. Draw the palm facing up and fingers together gently arched, extending naturally from the cuff. The original hand pose is presenting something, and nothing is on the palm. Keep the sleeve, hand details, pose, perspective, any overlapping hair following the existing smooth individual locks, the original delicate ink and crisp cel shading. Plain white background. No props."


def support(alpha,pose):
    x,y,w,h=cv2.boundingRect((alpha>20).astype('uint8'))
    if w<max(88,1.14*h) or h<.16*w or len(pose)<11:
        return None
    if np.count_nonzero(alpha>96)<.25*w*h:
        return None
    if min(pose[5:7,2])<.32:
        return None
    breadth=np.linalg.norm(pose[5,:2]-pose[6,:2])
    if not .45*breadth<w<2.15*breadth:
        return None
    found=[]
    for elbow,wrist,base in ((7,9,91),(8,10,112)):
        if min(pose[wrist,2],pose[elbow,2])<.38:
            continue
        u,v=pose[wrist,:2]
        if not x-.06*w<u<x+1.06*w or not -.05*w<v-(y+h)<.49*w:
            continue
        if v>pose[elbow,1]-.3*breadth:
            continue
        point=pose[wrist,:2]
        if (len(pose)>base and pose[base,2]>.35
                and np.linalg.norm(pose[base,:2]-point)<.24*w):
            point=pose[base,:2]
        # A sleeve, badge or pendant above a wrist is not by itself support.
        strip=alpha[y:y+h,max(0,int(u-.11*w)):int(u+.11*w)]
        if not strip.size or np.count_nonzero(strip>112)<.18*strip.size:
            continue
        found.append((point, bool(u<pose[5:7,0].mean())))
    if len(found)!=1:  # two-handed props require a different gesture
        return None
    return found[0]


def box_for(mask):
    x,y,r,b=mask.getbbox()
    span=max(r-x,b-y)
    size=min(round(1.54*span),*mask.size)
    if size<1.14*span:
        return None
    l=min(max(0,x-span//3),mask.width-size)
    t=min(max(0,y-round(span*.33)),mask.height-size)
    return (l,t,l+size,t+size),span


def distance(mask):
    return cv2.distanceTransform((~mask).astype('uint8'),cv2.DIST_L2,5)


def fade(gap,a,b):
    t=np.clip((gap-a)/(b-a),0.,1.)
    return 1.-t*t*(3.-2.*t)


def composite(before,after,weight):
    a=after[:,:,3]*weight
    opacity=a+before[:,:,3]*(1.-weight)
    ratio=(a/np.maximum(1.,opacity))[:,:,None]
    out=before.copy()
    out[:,:,:3]=np.rint(before[:,:,:3]*(1.-ratio)+after[:,:,:3]*ratio)
    out[:,:,3]=np.rint(opacity)
    return out


def assess(src,paint,mask,span,point):
    """Score the reassembled painting, including the empty-hand silhouette."""
    active=mask>84
    gap=distance(active)
    y,x=np.ogrid[:gap.shape[0],:gap.shape[1]]
    reach=(x-point[0])**2+(y-point[1])**2
    wrist=(reach<(.43*span)**2)&(gap>.012*span)&(gap<.18*span)&(src[:,:,3]>192)
    behind=(mask>150)&(reach<(.6*span)**2)
    if wrist.sum()<.023*span**2 or behind.sum()<.04*span**2:
        return None
    # Foreground connected through the contact to the restored palm.
    foreground=paint[:,:,3]>135
    _,ids=cv2.connectedComponents(foreground.astype('uint8'))
    counts=np.bincount(ids[wrist],minlength=2)
    i=1+counts[1:].argmax()
    retained=counts[i]/wrist.sum()
    if retained<.93 or (ids[behind]==i).mean()<.14:
        return None
    err=cv2.absdiff(src,paint).max(2)
    changed=(err[wrist]>45).mean()
    removed=(err[behind]>24).mean()
    near=(gap>.012*span)&(gap<.12*span)&(reach<(.84*span)**2)
    excess=(near&(src[:,:,3]<42)&foreground).sum()/span**2
    if changed>.29 or removed<.48 or excess>.048:
        return None
    cost=changed+1.5*(1.-retained)+4.*excess+.0009*float(err[wrist].mean())
    return dict(score=round(float(cost),5),wrist_retained=round(float(retained),4),
                visible_change=round(float(changed),4),excess=round(float(excess),5),
                object_removed=round(float(removed),4))


def clean_matte(paint):
    # Isolated decoder dots on flat backgrounds are not part of the fingers.
    matte=paint[:,:,3]
    _,labels,stats,_=cv2.connectedComponentsWithStats((matte>18).astype("uint8"))
    keep=stats[:,-1]>max(6,int(matte.size*.00003))
    keep[0]=False
    solid=cv2.dilate(keep[labels].astype("uint8"),np.ones((3,3),np.uint8))
    matte[solid==0]=0


def reopen_gaps(src,paint):
    """Recover white holes when the background visible below a hand becomes enclosed."""
    near_white=paint[:,:,:3].min(2)>242
    _,ids,stats,_=cv2.connectedComponentsWithStats(near_white.astype('uint8'))
    known=np.bincount(ids[(src[:,:,3]<48)&near_white],minlength=len(stats))
    use=(known>8)&(known>.097*stats[:,-1])
    use[0]=False
    if use.any():
        outside=use[ids]
        rim=fade(distance(outside),0.,1.6)
        light=np.clip((paint[:,:,:3].min(2).astype('float32')-222.)/20.,0.,1.)
        paint[:,:,3]=np.rint(paint[:,:,3]*(1.-light*rim)).astype('uint8')


def small_detail(src,accessory):
    """Use the coloured accessory core to recover a missing rim on a cuff."""
    core=accessory>96
    x,y,w,h=cv2.boundingRect(core.astype('uint8'))
    pad=max(w,h)
    region=np.s_[max(0,y-pad):y+h+pad,max(0,x-pad):x+w+pad]
    seed=core[region]
    evidence=src[region]
    gap=distance(seed)
    flags=np.full(seed.shape,cv2.GC_BGD,np.uint8)
    flags[gap<.5*pad]=cv2.GC_PR_BGD
    flags[seed]=cv2.GC_PR_FGD
    flags[distance(~seed)>max(.8,.08*pad)]=cv2.GC_FGD
    if (flags==cv2.GC_FGD).sum()<4 or (flags==cv2.GC_BGD).sum()<7:
        return
    cv2.grabCut(evidence[:,:,:3].copy(),flags,None,None,None,4,cv2.GC_INIT_WITH_MASK)
    nc,ids=cv2.connectedComponents((flags&1).astype('uint8'))
    retained=np.unique(ids[seed&(ids>0)])
    expand=np.isin(ids,retained)
    if not (1.075*seed.sum()<expand.sum()<1.89*seed.sum() and
            (expand&seed).sum()>.80*seed.sum()):
        return
    high=cv2.GaussianBlur(expand.astype('float32'),(0,0),.53)
    patch=accessory[region]
    np.maximum(patch,np.rint(evidence[:,:,3]*high).astype('uint8'),out=patch)


def _decoration_region(mask,others,span):
    hi=np.where(mask>128)[0].max()
    y=np.arange(mask.shape[0])[:,None]
    # Large neighbouring ornaments behind the prop, e.g. a hanging ribbon.
    refine=np.zeros(mask.shape,'float32')
    for other in others:
        if np.count_nonzero(other>45)<.035*span**2:
            continue
        close=distance(other>45)
        if close[mask>110].min()<.10*span:
            w=fade(close,.24*span,.33*span)*fade(y,hi-.13*span,hi-.06*span)
            refine=np.maximum(refine,w)
    return refine


def _removed_decorations(mask,others,span):
    return _decoration_region(mask,others,span)*(1.-fade(distance(mask>40),0.,3.))


def reference(src,mask,bare,others,span):
    return composite(src,bare,_removed_decorations(mask,others,span))


def combine(src,paint,bare,mask,others,span,removed=None):
    gap=distance(mask>84)
    # Discard the old, misplaced hand silhouette in the same neighbourhood.
    # Do not let the new crop reintroduce a ribbon removed by another cut.
    amount=fade(gap,.098*span,.152*span)
    corrected=composite(src,paint,amount)
    restore=fade(gap,.53*span,.63*span)
    yy=np.arange(gap.shape[0])[:,None]
    y=np.where(mask>84)[0]
    restore*=1.-fade(yy,y.min(),y.min()+.11*span)
    for accessory in others:
        x,y,w,h=cv2.boundingRect((accessory>40).astype("uint8"))
        if not w or not h:
            continue
        other_gap=distance(accessory>40)
        if min(w,h)>=7 and max(w,h)<.14*span and min(x,y,src.shape[0]-y-h,src.shape[1]-x-w)>.02*span:
            # A small button on a cuff can have a wildly different colour
            # in the coarse clean plate. Continue only its surrounding fabric.
            reach=max(2,min(6,round(.17*min(w,h))))
            patch=other_gap<=reach
            if (src[patch,3]>225).mean()>.985 and gap[patch].min()>.16*span:
                small_detail(src,accessory)
                patch=distance(accessory>35)<=max(2,reach-1)
                corrected[:,:,:3]=cv2.inpaint(corrected[:,:,:3],patch.astype('uint8'),reach,cv2.INPAINT_TELEA)
                continue
        protect=fade(other_gap,.026*span,.066*span)
        if removed is not None:
            # The hand pass sees the bare lock here. Cutting its fresh
            # contour a second time leaves the shape of the old ribbon
            # engraved in the hair when the prop is hidden.
            replace=fade(gap,.094*span,.145*span)*removed
            protect*=1.-replace
        restore*=1.-protect
    return composite(bare,corrected,restore)


def fit_prop(part,src,span):
    """Snap a low-resolution prop mask to a continuous painted contour."""
    alpha=part[:,:,3]
    core=alpha>97
    if min(alpha.shape)<32 or not core.any() or core.all():
        return 0
    r=max(2.,min(.013*span,11.))
    def smooth(a,sigma):
        return cv2.GaussianBlur(a,(0,0),sigma)
    def distance(mask):
        return cv2.distanceTransform(mask.astype('uint8'),cv2.DIST_L2,5)
    inside=distance(core)-distance(~core)
    phi=smooth(inside-.48*np.sign(inside),max(1.,.38*r))
    gray=cv2.cvtColor(src,cv2.COLOR_RGBA2GRAY).astype('float32')
    opacity=src[:,:,3].astype('float32')/255.
    light=gray*opacity+255.*(1-opacity)
    # Prefer ink inside the figure, or a source silhouette on the outside.
    valley=np.maximum(0.,smooth(light,1.7)-light)
    def grad(a):
        return (cv2.Sobel(a,cv2.CV_32F,1,0),cv2.Sobel(a,cv2.CV_32F,0,1))
    nx,ny=grad(phi)
    norm=np.maximum(1.,np.hypot(nx,ny))
    nx,ny=nx/norm,ny/norm
    gx,gy=grad(smooth(light,.84))
    along=smooth((nx*gx+ny*gy)**2,1.8)
    across=smooth((ny*gx-nx*gy)**2,1.8)
    coherence=along/(along+across+35.)
    ax,ay=grad(smooth(opacity,.8))
    outer=np.clip((ax*nx+ay*ny)*.58,0.,1.)
    valley*=coherence**2
    evidence=np.maximum(np.clip((valley-6.)/32.,0.,1.),outer)
    weight=(evidence**2)*np.exp(-1.9*(phi/r)**2)
    mass=smooth(weight,r*.92)
    offset=smooth(weight*phi,r*.92)/(mass+.0009)
    edge=phi-offset+.88
    # Keep the original fine antialiasing at the outer silhouette.
    target=np.clip(.5+edge/1.27,0.,1.)
    layer=np.rint(target*src[:,:,3]).astype('uint8')
    changed=(abs(phi)<1.8*r+1.)
    count=np.count_nonzero(changed&(layer!=alpha))
    alpha[changed]=layer[changed]
    alpha[:]=np.minimum(src[:,:,3],cv2.morphologyEx(alpha,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8)))
    return int(count)


def recover(folder,dressed,parts,pose,render,seed,prepare,solid):
    attempts=[]
    for part in parts:
        if part.get('role')!='held' or part.get("completed_support"):
            continue
        path=folder/(part['name']+'.png')
        with Image.open(path) as im:
            item=im.convert('RGBA')
        alpha=item.getchannel('A')
        info=support(np.asarray(alpha),pose)
        if info is None:
            continue
        crop=box_for(alpha)
        if crop is None:
            continue
        box,span=crop
        origin,mirror=info
        work=folder/('support-'+part['name'])
        work.mkdir(exist_ok=True)
        local=dressed.crop(box)
        src=np.asarray(local)
        obj=np.array(item.crop(box))
        mask=obj[:,:,3]
        def orient(img):
            return img.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if mirror else img
        size=(896,896)
        others=[]
        for p in parts:
            if p is not part:
                with Image.open(folder/(p['name']+'.png')) as img:
                    others.append(np.array(img.crop(box).getchannel('A')))
        with Image.open(folder/'underpaint.png') as img:
            bare=img.convert('RGBA')
        original=np.asarray(bare.crop(box))
        hidden=_decoration_region(mask,others,span)
        ref=composite(src,original,hidden*(1.-fade(distance(mask>40),0.,3.)))
        solid(orient(Image.fromarray(ref))).resize(size,Image.Resampling.LANCZOS).save(work/'reference.png')
        ink=np.asarray(orient(alpha.crop(box)).resize(size,Image.Resampling.LANCZOS))
        gap=distance(ink>=84)
        free=np.clip(1.-(gap-77.)/11.,0.,1.)
        Image.fromarray((255.*free).astype('uint8')).save(work/'edit.png')
        print('Checking occluded support',part['name'],flush=True)
        tasks=[dict(source='reference.png',reference='reference.png',mask='edit.png',
                    seed=int(seed+delta)%2147483647,output=f'hand{i}.png',prompt=PROMPT)
               for i,delta in enumerate((1606,2857))]
        render(work,tasks)
        best=None
        trial=dict(part=part['name'],crop=box,proposals=[])
        attempts.append(trial)
        for task in tasks:
            with Image.open(work/task['output']) as img:
                redraw=orient(img.convert('RGB')).resize(local.size,Image.Resampling.LANCZOS)
            try:
                pixels=np.array(prepare(redraw,'auto')[0])
            except ValueError:
                trial['proposals'].append(dict(rejected='matte'))
                continue
            clean_matte(pixels)
            reopen_gaps(ref,pixels)
            verdict=assess(src,pixels,mask,span,origin-box[:2])
            trial['proposals'].append(verdict or dict(rejected='contact'))
            if verdict and (best is None or verdict['score']<best[0]):
                best=(verdict['score'],pixels,task['seed'])
        if best is None:
            continue
        new=combine(ref,best[1],original,mask,others,span,removed=hidden)
        for p,matte in zip((p for p in parts if p is not part),others):
            file=folder/(p['name']+'.png')
            with Image.open(file) as img:
                if np.array_equal(np.asarray(img.crop(box).getchannel('A')),matte):
                    continue
                cut=img.convert('RGBA')
            region=cut.crop(box)
            region.putalpha(Image.fromarray(matte))
            cut.paste(region,box)
            cut.save(file)
        n=fit_prop(obj,src,span)
        bare.paste(Image.fromarray(new),box)
        item.paste(Image.fromarray(obj),box)
        bare.save(folder/'underpaint.png')
        item.save(path)
        trial.update(selected_seed=best[2],contour_px=n)
        part['completed_support']=True
    return attempts
