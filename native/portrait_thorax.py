"""Register the moving front of a garment to the posed torso in source pixels."""
import cv2
import numpy as np

from export import smooth


def _crest(z, valid, prior):
    """A local depth maximum must have support on BOTH slopes, even on a crop."""
    rows=np.arange(len(z))
    seen=np.flatnonzero(valid.sum(1)>=max(3,.26*valid.shape[1]))
    if len(seen)<20:
        return prior,0.
    samples=[np.median(z[i,valid[i]]) for i in seen]
    profile=np.interp(rows,seen,samples)
    profile=cv2.GaussianBlur(profile[:,None],(1,11),1.65).ravel()
    # Remove the effect of a broad brightness/depth ramp on a loose garment.
    # Missing data above or below a crest must not act as a depth cliff.
    peaks=seen[(seen>=14)&(seen<=41)]
    if not peaks.size:
        return prior,0.
    left=profile[np.maximum(0,peaks-17)]
    right=profile[np.minimum(len(z)-1,peaks+17)]
    rise=np.minimum(profile[peaks]-left,profile[peaks]-right)
    score=np.maximum(rise,0.)*np.exp(-.5*((peaks-prior)/12.)**2)
    score*=np.array([np.mean(np.abs(seen-i)<=14)*len(seen)/29 for i in peaks])
    best=np.argmax(score)
    if score[best]<=.008:
        return prior,0.
    # Average a broad summit rather than snapping to the nearest single pixel.
    i=peaks[best]
    summit=np.maximum(0,score-.7*score[best])*(abs(peaks-i)<=6)
    return float(np.average(peaks,weights=summit)),float(smooth((score[best]-.008)/.072))


def _panel(rgb,cloth,across,offset,r):
    """Find a sustained colour change on either side of the centre cloth.

    The median across rows rejects thin horizontal folds. Only a persistent
    transition qualifies, so a narrow button or a line of trim is not a seam.
    """
    colour=np.median(rgb.astype(float),axis=0)
    inner=abs(across-offset)<.27*r
    ref=np.median(colour[inner],axis=0)
    distance=np.linalg.norm(colour-ref,axis=1)
    threshold=max(85.,3.*np.median(distance[inner]))
    limits=[]
    for sign in (-1,1):
        outward=sign*(across-offset)/r
        ix=np.flatnonzero((outward>.31)&(outward<1.35))[::sign]
        different=(distance[ix]>threshold)&(cloth[:,ix].mean(axis=0)>.65)
        sustained=np.flatnonzero(np.convolve(different,np.ones(6),"valid")>=5)
        limits.append(across[ix[sustained[0]]] if len(sustained) else None)
    return limits


def locate(fit,plate,cover,stance,structure):
    """Use registered shoulders and hips, not the garment's first/last opaque row.

    Sample at 1% torso intervals along the spine. Horizontal cross sections
    follow shoulder roll. The hand mask excludes nearer arms from the depth
    evidence. A missing pelvis permits a conservative shoulder-only estimate.
    """
    points=getattr(structure,"points",{})
    if not all("shoulder" in points.get(k,{}) for k in "LR"):
        return
    pair=np.array([points[k]["shoulder"] for k in "LR"])
    sx,sy=pair.mean(0)
    dx,dy=pair[1]-pair[0]
    unit=stance.unit
    if (not 1.15*unit<dx<6*unit or abs(dy)>.65*dx or
            abs(sx-fit["x"])>1.4*unit or abs(sy-stance.neck)>2.*unit):
        return
    r=.5*dx
    pelvis=getattr(structure,"pelvis_used",False)
    length=stance.hip-sy if pelvis else 1.64*dx
    if not 1.1*dx<length<2.85*dx:
        return
    drift=(stance.center-sx)/length if pelvis else 0.
    if abs(drift)>.62:
        return
    slope=dy/dx
    h,w=plate.shape[:2]
    rows=np.arange(63)[:,None]*length*.01
    across=np.linspace(-1.65,1.65,133)[None,:]*r
    x=np.rint(sx+drift*rows+across).astype(int)
    y=np.rint(sy+rows+slope*across).astype(int)
    inside=(x>=0)&(x<w)&(y>=0)&(y<h)
    x=x.clip(0,w-1)
    y=y.clip(0,h-1)
    cloth=inside&(plate[y,x,3]>125)
    visible=cloth&~cover[y,x]
    # Find the actual projected centre, including off-axis/three-quarter poses.
    # Use the silhouette for centering and the uncovered width for falloff.
    def bounds(mask,start,end):
        edges=[]
        for row in mask[start:end]:
            cols=across[0,row]
            if len(cols)>=30:
                edges.append(np.percentile(cols,[2,98]))
        if len(edges)<.4*(end-start):
            return None
        return np.median(edges,axis=0)
    edges=bounds(cloth,16,40)
    if edges is None:
        return False
    offset=np.clip(edges.mean(),-.5*r,.5*r)
    prior=float(np.clip(100*.46*dx/length,22,32))
    peaks=[]
    depth=getattr(structure,"depth",None)
    if depth is not None and depth.shape==(h,w) and structure.conf.shape==(h,w):
        reliable=visible&(structure.conf[y,x]>.25)&np.isfinite(depth[y,x])
        for sign in (-1,1):
            u=sign*(across[0]-offset)/r
            band=(u>.09)&(u<.76)
            peaks.append(_crest(depth[y,x][:,band],reliable[:,band],prior))
    if not peaks:
        peaks=[(prior,0.)]*2
    (a,ca),(b,cb)=peaks
    confidence=max(ca,cb)*(.65+.35*min(ca,cb))
    if abs(a-b)>12 and min(ca,cb)>.25:
        confidence*=.25
    center=prior+confidence*((a-prior)*ca+(b-prior)*cb)/max(.01,ca+cb)
    i=round(center)
    exposed=bounds(visible,i-7,i+8)
    if exposed is None:
        # A fully occluded front is not a reliable source of independent motion.
        return False
    offset+=np.clip(exposed.mean()-offset,-.14*r,.14*r)*.55
    band=slice(i-7,i+8)
    seams=_panel(plate[y[band],x[band],:3],cloth[band],across[0],offset,r)
    if any(k is not None for k in seams):
        bounds_x=np.array([v if v is not None else e for v,e in zip(seams,edges)])
        if .92*r<np.ptp(bounds_x)<2.6*r:
            offset=bounds_x.mean()
            edges=bounds_x
    radius=min(r*1.08,(exposed[1]-exposed[0])*.55,(edges[1]-edges[0])*.51)
    height=min(.70*radius,.22*length,(center-3)*.01*length)
    if radius<.6*unit or height<.35*unit:
        return False
    cy=sy+.01*length*center+slope*offset
    cx=sx+.01*length*center*drift+offset
    slope+=np.clip((b-a)*.01*length/(.85*r),-.18,.18)*min(ca,cb)*confidence
    # Keep the split seams beyond the entire tilted patch. This is a carrier
    # interval, not the moving mask. Do not cut it at a provisional waist.
    extent=1.30*height+abs(slope)*radius
    if not 0<cy<h or not 0<cx<w:
        return False
    fit.update(x=float(cx),top=float(cy-extent),bottom=float(cy+extent),
               radius=float(radius),scale=float(min(unit,height*.91,radius*.65)),
               region=dict(y=float(cy),half_height=float(height),slope=float(slope),
                           drift=float(drift),confidence=float(confidence),
                           pelvis=bool(pelvis),seams=sum(v is not None for v in seams),
                           peaks=[float(sy+p*.01*length+slope*offset)
                                                     if c>0 else None for p,c in peaks]))


def coordinates(x,y,fit):
    region=fit["region"]
    cx=fit["x"]+region["drift"]*(y-region["y"])
    u=(x-cx)/fit["radius"]
    v=(y-region["y"]-region["slope"]*(x-fit["x"]))/region["half_height"]
    return u,v,cx


def field(x,y,fit,*,spring=False):
    """Shared material coordinates for depth projection, breathing and springs."""
    u,v,cx=coordinates(x,y,fit)
    # Blend the outline into the carrier without shearing the lapels or belt.
    # Two nested spring grids and the breath warp resample the material.
    # Reserve part of a cell inside the seam to keep the response off the
    # collar without reducing travel at the centre of either side.
    dx,dy=fit.get("spring_step",(0.,0.)) if spring else (0.,0.)
    edge_x=min(.16,.52*dx/fit["radius"])
    edge_y=min(.22,.79*dy/fit["region"]["half_height"])
    side=1.-smooth((abs(u)-.49)/(.51-edge_x))
    vertical=1.-smooth((abs(v)-.18)/(.82-edge_y))
    return u,side*vertical,cx
