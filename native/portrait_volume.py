"""Fit a clothed thoracic surface in XYZ and bake its yaw into Live2D ArtMeshes."""
import cv2
import numpy as np

from export import smooth
from portrait_thorax import field, coordinates


def section(x,y,fit):
    if fit.get("region"):
        return field(x,y,fit)
    surface=fit["surface"]
    t=(y-fit["top"])/(fit["bottom"]-fit["top"])
    # Both seams are flat over a band wider than the mesh filter footprint.
    envelope=smooth((t-.17)/.26)*smooth((.85-t)/.28)
    cx=fit["x"]+fit["offset"]*(t-.5)
    u=(x-cx)/surface["half_width"]
    return u,envelope,cx


def rest_xyz(xy,fit,side=0):
    """Depth is in source pixels. Negative z wraps behind the visible rim."""
    x,y=xy.T
    u,w,cx=section(x,y,fit)
    spec=fit["surface"]
    r=spec["half_width"]
    if side:
        # The inner edge is tucked behind the front. As yaw increases, the
        # outer edge turns into view before the inner one, with a stable seam.
        z=-r*(.075+.13*smooth((side*u-.60)/.48))
    else:
        # A rounded cap with two local convex patches fitted to the measured
        # left/right depth contrast. The centre seam spans both patches.
        z=r*(.225+.462*np.exp(-1.48*u*u))
        for sign,tag in ((-1,"L"),(1,"R")):
            z+=r*spec["crown"][tag]*np.exp(-((u-sign*.43)/.43)**2)
    return np.column_stack((x,y,z*w))


def project(xyz,fit,turn):
    x,y,z=xyz.T
    _,w,cx=section(x,y,fit)
    yaw=turn*np.deg2rad(fit["surface"]["yaw_deg"])
    dx=(x-cx)*(np.cos(yaw)-1.)*w+z*np.sin(yaw)
    return np.column_stack((x+dx,y))


def panel_mask(u,v,rgba,cell):
    """Follow the measured slope and side drift without a straight cut at the waist.

    The inner envelope contains the active part of the two depth lobes. In the
    stationary margin, prefer seams supported by the underlying illustration.
    """
    radius=(np.abs(u)**4+np.abs(v)**4)**.25
    low,high=1.085,1.19
    inner=radius<low
    outer=radius<high
    gray=cv2.cvtColor(rgba,cv2.COLOR_RGBA2GRAY)
    gx=cv2.Sobel(gray,cv2.CV_32F,1,0,scale=.125)
    gy=cv2.Sobel(gray,cv2.CV_32F,0,1,scale=.125)
    ink=cv2.magnitude(gx,gy)
    # Grow from the inside until a continuous crease or the outside limit.
    barrier=(ink>13)&(rgba[:,:,3]>200)&~inner&outer
    k=max(1,cell//2)
    barrier=cv2.morphologyEx(barrier.astype(np.uint8),cv2.MORPH_CLOSE,
                             np.ones((2*k+1,2*k+1),np.uint8))
    field=radius<1.14
    if barrier.any():
        # Limit attraction to about one cell on either side of the cut.
        _,indices=cv2.distanceTransformWithLabels(1-barrier,cv2.DIST_L2,5,
                                                  labelType=cv2.DIST_LABEL_PIXEL)
        lut=np.full(indices.max()+1,1.14,np.float32)
        on=barrier>0
        lut[indices[on]]=radius[on]
        distance=cv2.distanceTransform(1-barrier,cv2.DIST_L2,5)
        target=1.14+(lut[indices]-1.14)*smooth(1.-distance/(2*cell))
        target=cv2.GaussianBlur(target,(0,0),max(.6,.45*cell))
        field=radius<target
    return inner|(outer&field)


def align_seam(pieces):
    """Make both sides sample the original continuous ink at the shared border.

    Each isolated upscale and edit is retained away from the seam. Neither the
    lining nor the separately lit return participates in the surface blend.
    """
    base=next((p for p in pieces if p["name"]=="topwear"),None)
    front=next((p for p in pieces if p["name"]=="topwearVolume"),None)
    if base is None or front is None or "seam_source" not in front:
        return 0
    source=front.pop("seam_source")
    both=(base["rgba"][:,:,3]==255)&(front["rgba"][:,:,3]==255)
    if not both.any():
        return 0
    dist=cv2.distanceTransform((~both).astype(np.uint8),cv2.DIST_L2,5)
    width=max(2.,float(base["cell"]))
    strength=smooth(1.-np.maximum(dist-1.,0.)/width)
    strength*=source[:,:,3]>200
    for piece in (base,front):
        tex=piece.get("texels",piece["rgba"])
        size=tex.shape[1::-1]
        mask=cv2.resize(strength.astype(np.float32),size,interpolation=cv2.INTER_LINEAR)
        # Linear filtering alone fades a subpixel row at the very edge.
        mask[cv2.resize(both.astype(np.uint8),size,interpolation=cv2.INTER_NEAREST)>0]=1.
        active=(mask>0)&(tex[:,:,3]>0)
        # Do not interpolate transparent RGB into a visible sleeve boundary.
        from portrait_detail import pigment
        ink=cv2.resize(pigment(source),size,interpolation=cv2.INTER_CUBIC)
        mix=mask[active,None]
        tex[active,:3]=np.rint(tex[active,:3]*(1.-mix)+ink[active]*mix)
    return int(both.sum())


def split(rig,pieces,params,backing=None):
    """Keep the neutral UVs. Only the new front and returns get chest inertia."""
    fit=rig.chest
    plate=next((p for p in pieces if p["name"]=="topwear"),None)
    if not fit or not plate or plate.get("body_grid")!="Chest" or plate["params"]:
        return
    rgba=plate["rgba"]
    h,b=rgba.shape[:2]
    span=fit["bottom"]-fit["top"]
    if span<1.18*rig.s.unit or fit["radius"]<.76*rig.s.unit:
        return
    y=np.arange(h)+plate["y"]
    t=(y-fit["top"])/span
    band=(t>.11)&(t<.92)
    solid=rgba[:,:,3]>125
    left=np.argmax(solid,axis=1)
    right=b-1-np.argmax(solid[:,::-1],axis=1)
    widths=right+1-left
    core=(t>.25)&(t<.75)
    if (not core.any() or not band.any() or solid[band].any(axis=1).mean()<.99 or
            np.median(solid[core].sum(axis=1)/np.maximum(1,widths[core]))<.83):
        return
    # Avoid folding a whole coat, arm, or an occluding hand into the cap.
    r=float(np.median(widths[core])*.5)
    region=fit.get("region")
    if region and region["confidence"]<.08:
        # A flat or unobserved front still follows the spine and breath,
        # without inventing a deep projection over the outer garment.
        return
    if not .77*fit["radius"]<r<1.48*fit["radius"] or max(widths[band])>3.15*r:
        return
    spec=dict(front="topwearVolume",returns=["topwearReturnL","topwearReturnR"],
              half_width=r,yaw_deg=round(17.+6.*fit["shape"],2),
              crown={k:round(.18+.17*v["relief"],4) for k,v in fit["sides"].items()})
    if region:
        spec["half_width"]=fit["radius"]
        spec["yaw_deg"]=round((5.+6.*region["confidence"])*fit.get("relief_gain",1.),2)
    fit["surface"]=spec
    # The return is fully opaque by the time its tucked edge clears the
    # front. Extra keys also retain the arc through small tracking turns.
    params["ParamBodyAngleX"]=([-10.,-1.15,0.,1.15,10.],0.)
    # Give all pieces the same grid origin and a small hidden overlap on
    # opaque pixels. Alpha edges are never composited twice in the rest pose.
    cell=max(3,round(min(.083*rig.s.unit,.036*span)))
    if region:
        # Cut an inset tilted panel, never a full-width stripe through a coat.
        # Both layers have a stationary opaque overlap beyond the falloff.
        u,v,_=coordinates(np.arange(b)[None,:]+plate["x"],y[:,None],fit)
        panel=panel_mask(u,v,rgba,cell)
        spec["contour"]="fitted"
        overlap=cv2.dilate(panel.astype("uint8"),np.ones((2*cell+1,)*2,np.uint8))>0
    else:
        panel=np.broadcast_to(band[:,None],(h,b))
        overlap=((t>.085)&(t<.945))[:,None]
    body=rgba.copy()
    body[panel]=0
    front=rgba.copy()
    front[~(panel|(overlap&(rgba[:,:,3]==255)))]=0
    plate["cell"]=cell
    def layer(name,pixels,side):
        def bend(xy,v):
            turn=v["ParamBodyAngleX"]/10.
            visible=1. if not side else np.clip(-side*turn/.115,0.,1.)
            result=project(rest_xyz(xy,fit,side),fit,turn)
            if side:
                inset_weight=section(*xy.T,fit)[1] if region else 1.
                result[:,0]-=side*.057*r*inset_weight
            return result,visible
        return dict(plate,name=name,rgba=pixels,deform=bend,params=["ParamBodyAngleX"],
                    hidden=bool(side),group=("Clothing","Volume"))
    parts=[]
    for name,sign in zip(spec["returns"],(-1,1)):
        # Reuse the unoccluded edge texture for the returning surface. It
        # wraps towards the back with a slight falloff in reflected light.
        cols=np.arange(b)[None,:]
        dist=cols-left[:,None] if sign<0 else right[:,None]-cols
        inset=dist/float(r)
        rim=front.copy()
        rim[:,:,3]=np.rint(rim[:,:,3]*(1.-smooth((inset-.31)/.16))).astype(np.uint8)
        # Continue the material between trim lines. Duplicating the front
        # texture here prints a second seam on the newly visible side.
        edge=left if sign<0 else right
        samples=np.arange(max(2,round(.095*r)),max(4,round(.19*r)))
        gather=np.clip(edge[:,None]-sign*samples,0,b-1)
        dye=np.median(rgba[np.arange(h)[:,None],gather,:3],axis=1)
        dye=np.pad(dye,((2,2),(0,0)),mode="edge")
        dye=sum(dye[i:i+h] for i in range(5))/5
        shade=(.57+.28*smooth(inset/.22)+.13*smooth(inset/.035))
        rim[:,:,:3]=np.rint(shade[:,:,None]*dye[:,None,:]).astype(np.uint8)
        parts.append(layer(name,rim,sign))
    parts.append(layer(spec["front"],front,0))
    parts[-1]["seam_source"]=rgba
    index=pieces.index(plate)
    pieces[index+1:index+1]=parts
    parent=getattr(rig,"garment_grid",None)
    if parent is None:
        parent=rig.start+next(i for i,g in enumerate(rig.grids) if g[0]=="BodySpine")
    plate.update(rgba=body,body_grid=rig.grids[parent-rig.start][0],parent=parent)

    # A continuous inset foundation follows the spine, not the front's
    # springs. Restore original underarm coverage behind the sleeve draw
    # order, never in front of the hand. Keep the source silhouette at rest.
    px,py=plate["x"],plate["y"]
    full=None if backing is None else backing[py:py+h,px:px+b]
    if full is None or full.shape!=rgba.shape:
        full=rgba
    inner=cv2.distanceTransform(solid.astype("uint8"),cv2.DIST_L2,3)
    foundation=full.copy()
    protected=(inner>.14*r)&band[:,None]
    shoulder=(t[:,None]>.09)&(t[:,None]<.43)
    near=cv2.dilate(solid.astype("uint8"),np.ones((3,2*round(.20*r)+1),np.uint8))
    restored=shoulder&(near>0)&(full[:,:,3]>180)
    foundation[~(protected|restored)]=0
    if np.any(foundation[:,:,3]):
        spec["backing"]="topwearLining"
        lining=dict(plate,name=spec["backing"],rgba=foundation,group=("Body","Base"))
        first=next((i for i,p in enumerate(pieces[:index]) if p.get("limb")),index)
        pieces.insert(first,lining)
