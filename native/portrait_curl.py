"""Separate a protruding curl which crosses in front of a band or hat."""
import cv2
import numpy as np

from export import smooth
import hair_dynamics as hd


def find(front,gear,ref,p):

    # A narrow arc outside the dome has two sides. A comb-shaped cut
    # through the hair divides those sides among unrelated root deformers.
    d=p.unit
    m=(front[:,:,3]>95)
    a=(gear[:,:,3]>107)
    h=m.shape[0]
    y=np.arange(h)[:,None]
    top=y<(p.cy-.52*d)
    overlap=m&a&top
    if overlap.sum()<max(20.,.012*d*d):
        return []
    ins=cv2.distanceTransform(m.astype(np.uint8),cv2.DIST_L2,5)
    k=max(2.,.12*d)
    reach=cv2.distanceTransform((ins<k).astype(np.uint8),cv2.DIST_L2,5)-k
    ridge=m&(reach>max(.45,.003*d))&top
    n,ids,stats,_=cv2.connectedComponentsWithStats(ridge.astype(np.uint8))
    fits=[]
    for i,(x0,y0,l,r,size) in enumerate(stats[1:],1):
        if size<max(.008*d*d,15) or size>.48*d*d or max(l,r)<.15*d:continue
        pts=ids==i
        length=reach[pts].max()
        if length<.115*d:continue
        join=pts&overlap&(ref[:,:,3]>150)
        if join.sum()<max(.006*d*d,.25*size):continue
        if y0+.5*r>p.cy-.81*d:continue
        hole=cv2.distanceTransform((~pts).astype(np.uint8),cv2.DIST_L2,5)
        near=(hole>0)&(hole<1.5)&(reach<.52)&m
        if not np.any(near):continue
        root=np.array(np.unravel_index(np.argmax(ins*near),ins.shape))
        radius=ins[tuple(root)]
        if radius<max(1.1,.017*d):continue
        fc=front[join,:3].astype(float)
        gc=gear[join,:3].astype(float)
        target=ref[join,:3].astype(float)
        ef=np.linalg.norm(fc-target,axis=1)
        eg=np.linalg.norm(gc-target,axis=1)
        vote=(ef+6<eg)&(ef<57)
        loss=(eg+8<ef)&(eg<40)
        if vote.mean()<.18 or loss.mean()>.45 or np.median(ef)>44 or (ef<50).mean()<.56:continue
        # Keep only a near lock confirmed by the original drawing. Redrawn
        # highlights alone cannot change the order of an accessory.
        fits.append((pts,hole,root,radius))
    return fits


def matte(curl,front,gear,ref,p):
    island,dist,base,radius=curl
    h,w=island.shape
    iy,ix=base
    y,x=np.ogrid[:h,:w]
    # Continue along the measured tangent across the band, with the socket
    # ending a short distance inside the full volume of hair.
    near=island&((x-ix)**2+(y-iy)**2<=(2.3*radius)**2)
    ry,rx=np.nonzero(near)
    v=base-[ry.mean(),rx.mean()]
    v=v/max(.1,np.linalg.norm(v))
    span=v[1]*(x-ix)+v[0]*(y-iy)
    perp=v[0]*(x-ix)-v[1]*(y-iy)
    width=1.015*radius+.026*span
    edge=smooth((width+.95-np.abs(perp))/1.65)
    growth=edge*smooth((span+2*radius)/radius)*smooth((3.05*radius-span)/(1.96*radius))
    alpha=np.maximum(growth,smooth(max(2.,.012*p.unit)-dist))
    out=front.copy()
    alpha*=(dist<=.1)|((span>-.5*radius)&(np.abs(perp)<1.64*radius))|(front[:,:,3]<100)
    out[:,:,3]=np.rint(out[:,:,3]*alpha)
    receive=(out[:,:,3]>0)&(ref[:,:,3]>163)
    original=ref[receive,:3].astype(np.float32)
    pigment=out[receive,:3].astype(np.float32)
    delta=np.linalg.norm(original-pigment,axis=1)
    agree=1.-smooth((delta-56.)/46.)
    # Don't take any of the darker hat onto the moving root.
    # Fade the local illumination back into the hair under the attachment.
    # Keep the foot free of any horizontal fabric edge.
    agree*=1.-smooth((span[receive]/radius-.63)/1.37)
    out[receive,:3]=np.rint(pigment+(original-pigment)*agree[:,None])
    hidden=(span<1.15*radius)&(np.abs(perp)<1.06*radius)&(span>-.35*radius)
    return out,island|hidden


def _restore_band(layer,repair,d):
    """Continue a narrow hem along the contour under the lock.

    Near the edge sample the same distance inside this accessory, so a
    dark band doesn't pick up the light cloth from further inside.
    """
    from scipy.spatial import cKDTree
    mask=repair|(layer[:,:,3]<155)
    if (~mask).sum()<12:return
    fill=cv2.inpaint(layer[:,:,:3],mask.astype(np.uint8),max(1,.012*d),cv2.INPAINT_TELEA)
    depth=cv2.distanceTransform((layer[:,:,3]>124).astype(np.uint8),cv2.DIST_L2,5)
    rim=repair&(depth<max(4.,.125*d))
    if np.any(rim):
        def coords(m):
            y,x=np.nonzero(m)
            return np.column_stack([x,y,3.25*depth[m]])
        distance,nearest=cKDTree(coords(~mask)).query(coords(rim),k=6)
        weights=np.maximum(distance,1.)**-2
        weights/=weights.sum(1)[:,None]
        candidate=(layer[~mask,:3][nearest]*weights[:,:,None]).sum(1)
        tie=1.-smooth((depth[rim]-.06*d)/(.065*d))
        fill[rim]=np.rint(fill[rim]*(1.-tie[:,None])+candidate*tie[:,None])
    layer[repair,:3]=fill[repair]


def separate(images,p,ref,crown):
    """Lift a single continuous lock above the accessory, keeping its base."""
    if ref is None or "headwear" not in images:
        return []
    source=p.registered_front
    front=images["front hair"]
    gear=images["headwear"]
    curls=find(source,gear,ref,p)
    pieces=[]
    for curl in curls:
        out,peel=matte(curl,source,gear,ref,p)
        island,distance,root,radius=curl
        # Mend the underpainting before per-piece enhancement. Preserve both
        # the silhouette of the hat and high-frequency detail away from it.
        near=cv2.distanceTransform((~peel).astype(np.uint8),cv2.DIST_L2,5)
        outer=(near<max(.024*p.unit,2.0))&(gear[:,:,3]>30)
        x,y,w,h=cv2.boundingRect(outer.astype(np.uint8))
        pad=max(8,round(.15*p.unit))
        box=np.s_[max(y-pad,0):y+h+pad,max(x-pad,0):x+w+pad]
        layer=gear[box]
        mask=outer[box]|(layer[:,:,3]<155)
        if (~mask).sum()<max(12.,.3*island.sum()):
            continue
        _restore_band(layer,outer[box],p.unit)
        # Release this stroke from all other hair owners, including a
        # registered re-draw. The short root margin belongs to both layers.
        weight=smooth((distance-1.55)/max(1.4,.010*p.unit))
        front[:,:,3]=np.rint(front[:,:,3]*weight)
        x,y,w,h=cv2.boundingRect(out[:,:,3])
        pivot=root[::-1].copy()
        channel=hd.CHANNELS[False][1]
        def wave(xy,values,anchor=pivot,r=radius,d=p.unit):
            free=smooth((np.linalg.norm(xy-anchor,axis=1)-r)/max(2.,.30*d))
            angle=free*.103*values[channel]*(.36+values[hd.POWER]/100.)
            delta=xy-anchor
            return xy+np.column_stack((-delta[:,1]*angle,delta[:,0]*angle)),1.
        pieces.append(dict(name=f"CrownCurl{len(pieces)+1:02d}",x=x,y=y,
            rgba=out[y:y+h,x:x+w].copy(),group=("Hair","Crown"),cell=5,
            params=[channel,hd.POWER],parent=crown,deform=wave))
    return pieces
