"""Measure aperture, pupil and separate reflections on one painted eye."""
import cv2
import numpy as np


def register_shading(images,ref):
    """Keep small facial ink and shadows separate from a cutout's skin rim.

    A source-coloured wedge below the moving fringe is often skin borrowed
    for the isolated nose. Use the registered feature on exposed skin, fade
    only low-contrast matte paint, and retain independent ink under a lock.
    Work before per-piece SR to avoid sharpening a false alpha boundary.
    """
    if ref is None or not {"face","nose"}<=images.keys():
        return
    nose=images["nose"]
    x,y,w,h=cv2.boundingRect(nose[:,:,3])
    if min(w,h)<3:
        return
    area=np.s_[max(0,y-4):y+h+4,max(0,x-4):x+w+4]
    plate=nose[area]
    skin=images["face"][area]
    orig=ref[area]
    a=plate[:,:,3]
    valid=(a>0)&(skin[:,:,3]>220)&(orig[:,:,3]>220)
    if valid.sum()<6:
        return
    occ=np.zeros_like(a)
    for key in ("front hair","headwear","eyewear","irides-l","irides-r","handwear"):
        if key in images:
            occ=np.maximum(occ,images[key][area][:,:,3])
    shadow=cv2.dilate(occ,np.ones((3,3),np.uint8))
    rgb=plate[:,:,:3].astype(np.float32)
    delta=np.max(np.abs(orig[:,:,:3]-rgb),2)
    contrast=np.max(np.abs(rgb-skin[:,:,:3]),2)
    # A genuine hidden feature has its own pigment. Only copied boundary
    # strokes and uncorroborated light skin should follow the fringe matte.
    protected=(contrast>23)&(delta>16)&(occ>42)
    exposed=valid&(occ<8)&(shadow<74)
    trust=exposed*np.clip((a.astype(np.float32)-50)/94,0.,1.)
    rgb+=trust[:,:,None]*(orig[:,:,:3]-rgb)
    paint=np.max(np.abs(rgb-skin[:,:,:3]),2)
    ink=np.clip((paint-8.)/17.,0.,1.)
    dist=cv2.distanceTransform(np.pad((a>=128).astype(np.uint8),1),cv2.DIST_L2,5)[1:-1,1:-1]
    rim=np.clip(dist/max(2.,.26*min(w,h)),0.,1.)
    soft=(.14+.86*rim)*np.clip(paint/14.,.12,1.)
    light=soft+(1.-soft)*ink
    light*=1.-np.clip((occ.astype(np.float32)-5.)/46.,0.,1.)
    light*=1.-np.clip(shadow.astype(np.float32)/230.,0.,1.)*.76*(1.-ink)
    light[protected|~valid]=1.
    adj=np.rint(a*light).astype(np.uint8)
    if adj.max()<min(56,a.max()) or np.count_nonzero(adj>12)<2:
        return
    plate[:,:,:3]=np.rint(rgb).clip(0,255).astype(np.uint8)
    a[:]=adj


def _bounds(layer):
    mask=layer["rgba"][:,:,3]
    x,y,w,h=cv2.boundingRect((mask>100).astype(np.uint8))
    return np.array([layer["x"]+x,layer["y"]+y],float),np.maximum([w,h],1.)


def gaze_limits(white,iris,strength):
    """Directional gains relative to the draft eye's unit travel.

    The pupil may be deliberately off-centre, or exposed on only one side.
    Respect that starting gaze. Limit further outward travel using the actual
    pupil clearance from the four sclera edges. The eyelid handles clipping.
    """
    origin,size=_bounds(white)
    corner,diameter=_bounds(iris)
    center=(corner+.5*diameter-origin)/size
    inside=np.stack([center,1.-center])
    clearance=inside-.30*np.minimum(1.,diameter/size)
    requested=np.array([.183,.162])*strength/100.
    motion=np.minimum(requested,np.maximum(.0,.72*clearance))
    return motion/.105


def register_irises(images,ref,visibility):
    """Recover the visible interior before separating glints and pupils.

    A low resolution PSD can retain bars of the original fringe in the iris.
    If just one eye is covered, compare pigments in both eyes and borrow only
    its hidden *interior*. Screen gaze, silhouette and exposed pixels stay put.
    """
    if ref is None or "front hair" not in images:
        return None
    records={}
    for side,tag in (("L","r"),("R","l")):
        key="irides-"+tag
        if key not in images or "iris"+side not in visibility:
            continue
        layer=images[key]
        x,y,w,h=cv2.boundingRect((layer[:,:,3]>140).astype(np.uint8))
        if min(w,h)<6:
            continue
        box=np.s_[y:y+h,x:x+w]
        art=layer[box]
        iris=art[:,:,3]>200
        if iris.sum()<12:
            continue
        y0,x0=np.indices((h,w),dtype=np.float32)
        radius=np.hypot((x0+.5)/w-.5,(y0+.5)/h-.5)
        clear=visibility["iris"+side][box].astype(np.float32)*iris*(ref[box][:,:,3]>195)
        hair=images["front hair"][box][:,:,3].astype(np.float32)/255.
        src=ref[box][:,:,:3]
        delta=src.astype(np.float32)-art[:,:,:3]
        trust=np.clip((122.-abs(delta).mean(2))/55.,0.,1.)*clear
        trust*=.86*np.clip((.49-radius)/.17,0.,1.)
        art[:,:,:3]=np.rint(art[:,:,:3]+trust[:,:,None]*delta).clip(0,255)
        tone=np.median(art[iris,:3],0)
        records[side]=(art,radius,hair,tone,float(np.mean(hair[iris]>.51)),float(clear[iris].mean()))
    if len(records)!=2:
        return None
    dst,src=sorted(records,key=lambda s:records[s][4],reverse=True)
    art,radius,hair,tone,cover,_=records[dst]
    donor,_,_,match,occluded,clear=records[src]
    if cover<.42 or occluded>.16 or clear<.25:
        return None
    h,w=art.shape[:2]
    rh,rw=donor.shape[:2]
    delta=tone-match
    if (not .65<w/rw<1.52 or not .6<h/rh<1.65 or
            np.linalg.norm(delta-delta.mean())>18 or abs(delta.mean())>37):
        return None
    aligned=cv2.resize(donor,(w,h),interpolation=cv2.INTER_CUBIC)
    # Translation and scale within each eye, never a mirror of the catchlight.
    amount=np.clip((.495-radius)/.14,0.,1.)*np.clip((hair-.04)/.52,0.,1.)
    amount*=(art[:,:,3]>170)&(aligned[:,:,3]>210)
    if amount.sum()<4:
        return None
    target=np.clip(aligned[:,:,:3]+delta*.38,0,255)
    art[:,:,:3]=np.rint(art[:,:,:3]+(target-art[:,:,:3])*amount[:,:,None])
    return dst


def _soft_fill(rgb,mask,opaque,sigma):
    """Recover the local gradient across a reflection, not a hard stamp."""
    keep=(opaque & ~mask).astype(np.float32)
    blur=lambda a:cv2.GaussianBlur(a,(0,0),sigma,sigmaY=sigma*.66)
    den=blur(keep)
    field=blur(keep[:,:,None]*rgb)/np.maximum(.0001,den[:,:,None])
    out=rgb.copy()
    use=mask&(den>1.e-4)
    out[use]=np.rint(field[use]).clip(0,255)
    return out


def reflections(rgba):
    """Matte compact highlights against the reconstructed iris.

    Dilated threshold masks are unsuitable as light textures. They pick up
    opaque, rectangular patches of the underlying iris. Solve the colour
    mixture inside the restored cut and leave the surrounding pixels clear.
    """
    rgb=rgba[:,:,:3].copy()
    a=rgba[:,:,3]
    x0,y0,w,h=cv2.boundingRect((a>145).astype(np.uint8))
    if min(w,h)<7:
        return rgb,None
    y,x=np.indices(a.shape)
    u=(x+.5-x0)/w
    v=(y+.5-y0)/h
    y8=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    opaque=a>193
    # No fixed iris colour, no assumption that both eyes have the same hue.
    seeds=opaque & (v<.63) & (u>.035) & (u<.965) & (rgb.min(2)>154) & (y8>179)
    if not seeds.any():
        return rgb,None
    n,cc,stats,_=cv2.connectedComponentsWithStats(seeds.astype(np.uint8))
    components=[]
    r=max(1,round(min(w,h)*.025))
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,)*2)
    for i in range(1,n):
        _,_,cw,ch,area=stats[i]
        if area>.104*w*h or max(cw/w,ch/h)>.43 or area<.00035*w*h:
            continue
        mark=cc==i
        grown=cv2.dilate(mark.astype(np.uint8),kernel,iterations=2)>0
        border=grown & opaque & ~seeds
        if not border.any() or np.percentile(y8[mark],90) < np.median(y8[border])+36.:
            continue
        components.append(mark)
    if not components:
        return rgb,None
    core=np.logical_or.reduce(components)
    halo=(cv2.dilate(core.astype(np.uint8),kernel)>0) & opaque
    if not (opaque & ~halo).any():
        return rgb,None
    restored=_soft_fill(rgb,halo,opaque,max(1.1,.12*w))
    shine=np.zeros_like(rgba)
    delta=rgb.astype(np.float32)-restored
    for mark in components:
        ring=(cv2.dilate(mark.astype(np.uint8),kernel)>0)&halo
        colour=np.minimum(255.,np.percentile(rgb[mark],95,axis=0)+5.)
        direction=colour-restored
        blend=(delta*direction).sum(2)/np.maximum(450.,np.sum(direction**2,axis=2))
        blend=np.minimum(1.,np.maximum(0.,blend))
        # Preserve a tinted or multi-lobed catchlight but don't move the
        # contrasting dark line just beyond its edge when the gaze changes.
        blend*=mark | ((delta.mean(2)>14)&(rgb.min(2)>99))
        use=ring & (blend*255>shine[:,:,3])
        shine[use,:3]=np.rint(colour)
        shine[use,3]=np.rint(blend[use]*255)
    mask=(shine[:,:,3]>0)
    if not mask.any():
        return rgb,None
    rgb[halo]=restored[halo]
    return rgb,shine


def pupil_fit(rgb,alpha):
    """Robust first and second moments of the interior dark feature."""
    x0,y0,w,h=cv2.boundingRect((alpha>145).astype(np.uint8))
    if min(w,h)<7:
        return None
    y,x=np.indices(alpha.shape,dtype=np.float32)+.5
    u=(x-x0)/w
    v=(y-y0)/h
    active=(alpha>210) & (abs(u-.5)<.235) & (abs(v-.52)<.206)
    if active.sum()<5:
        return None
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype(np.float32)
    # Compare against a local horizontal surround. The upper half of an
    # iris is commonly darker throughout and should not become the pupil.
    sigma=max(.75,.16*w)
    baseline=cv2.GaussianBlur(gray,(0,0),sigma,sigmaY=max(.5,.04*h))
    contrast=(.26*np.percentile(gray[active],62)+.74*baseline)-gray
    weight=np.clip(contrast-2.,0,92)*active
    if weight.sum()<max(18.,.7*active.sum()):
        return None
    weight/=weight.sum()
    cx=x0+w*np.clip((weight*u).sum(),.37,.63)
    cy=y0+h*np.clip((weight*v).sum(),.40,.62)
    rx=np.clip(2.05*np.sqrt((weight*(x-cx)**2).sum()),w*.11,w*.21)
    ry=np.clip(2.20*np.sqrt((weight*(y-cy)**2).sum()),h*.155,h*.25)
    return float(cx),float(cy),float(rx),float(ry)


def refine_light(layer,high):
    """Reconstruct each tiny catchlight at its own subpixel centre and colour."""
    a=layer["rgba"][:,:,3].astype(np.float32)/255.
    n,labels,stats,_=cv2.connectedComponentsWithStats((a>.035).astype(np.uint8))
    if n<2:
        return
    # Do not replace large, intentionally painted shaped highlights.
    components=[]
    y,x=np.indices(a.shape)
    for i in range(1,n):
        mark=labels==i
        strength=a[mark]
        if strength.sum()>6.2 or max(stats[i,2:4])>5:
            return
        if strength.sum()<.19:
            continue
        u=np.column_stack((x[mark]+.5,y[mark]+.5))
        center=np.average(u,axis=0,weights=strength)
        m=(u-center)
        covariance=(m.T*strength)@m/strength.sum()+np.eye(2)*.22
        vals,vec=np.linalg.eigh(covariance)
        stretch=np.clip((vals[1]/vals[0])**.25,1,1.24)
        r=np.sqrt(strength.sum()/np.pi)
        tone=np.average(layer["rgba"][mark,:3],axis=0,weights=strength**2)
        components.append((center,vec,[r/stretch,r*stretch],tone))
    if not components:
        return
    h,w=high.shape[:2]
    sy,sx=h/a.shape[0],w/a.shape[1]
    y,x=np.indices((h,w),dtype=np.float32)
    high[:,:,3]=0
    for (cx,cy),vec,radii,tone in components:
        space=np.stack(((x+.5)/sx-cx,(y+.5)/sy-cy),2)@vec
        dist=np.linalg.norm(space/radii,axis=2)
        edge=max(.12,.77/min(sx,sy))/max(.33,min(radii))
        disk=np.clip(.5+(1.-dist)/(2*edge),0.,1.)
        alpha=255.*disk*disk*(3.-2.*disk)
        take=alpha>high[:,:,3]
        high[take,:3]=tone
        high[take,3]=alpha[take]


def refine_pupil(layer,high):
    """Resolve a few measured source pixels without turning them into a box."""
    match=layer.get("optical_fit")
    if not match:
        return
    cx,cy,rx,ry=match
    if min(rx,ry)<.5 or min(rx,ry)>5.:
        return
    original=layer["rgba"]
    h,w=high.shape[:2]
    sy,sx=h/original.shape[0],w/original.shape[1]
    y,x=np.indices((h,w),dtype=np.float32)
    u=((x+.5)/sx-cx)/rx
    v=((y+.5)/sy-cy)/ry
    distance=np.hypot(u,v)
    rgb=high[:,:,:3]
    field=distance<.71
    if field.sum()<5:
        return
    core=np.percentile(rgb[field],30,axis=0)
    # Blend in the observed hue and preserve the vertical iris gradient.
    # Remove bright background fragments along the rim of a very small cut.
    narrower=(min(rx,ry)<3.65)
    edge=max(.075,.76/(min(rx*sx,ry*sy)))
    alpha=np.clip(.5+(.88-distance)/(2*edge),0.,1.)
    amount=np.clip((5.-min(rx,ry))/1.65,0.,1.)
    high[:,:,3]+=amount*(255.*alpha*alpha*(3.-2.*alpha)-high[:,:,3])
    rolloff=np.clip((distance-.5)*2.3,0.,1.)
    limit=np.minimum(rgb-core,20.+np.clip(v[:,:,None],-1.,1.)*11.)
    target=core+limit*(.58-.32*rolloff[:,:,None] if narrower else .72)
    rgb+=amount*(target-rgb)
