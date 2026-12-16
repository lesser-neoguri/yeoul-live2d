"""Infer depth groups and hidden underlaps from registered hair and skin mattes."""
import cv2
import numpy as np
from export import smooth


def band_locks(locks,p,back):
    """Estimate the depth of a family once, before parenting secondary branches."""
    levels={}
    lift=getattr(getattr(p,"options",None),"hair_layers",68)/100.
    count=1+round(4*lift)
    field=getattr(p,"reliefs",{}).get("back hair" if back else "front hair")
    families={}
    for lock in locks:
        if lock["fixed"]:
            lock.update(band="Crown",tier=0,offset=0.)
            continue
        parent=levels.get(lock.get("branch_of"))
        families[lock["name"]]=families.get(lock.get("branch_of"),lock["name"])
        if parent is None:
            # Use local relief only where the layer is exposed. Very flat
            # portraits still have a usable silhouette and semantic zones.
            x,y=np.asarray(lock["trace"],float).T if lock.get("trace") is not None else np.array([lock["root"],lock["tip"]]).T
            z=float(np.median(field(x,y))) if field is not None else 0.
            outer=np.median(np.abs(x-p.cx))/p.unit
            if back:
                if lock["zone"]=="nape" or (outer<.87 and lock["exposure"]<.12):
                    band,offset="Nape",-.095
                elif lock["interior"] or z<-.035:
                    band,offset="RearInner",-.048
                else:
                    band,offset="RearOuter",.036
            elif lock["zone"]=="bangs":
                band,offset=("FringeInner",.033) if lock["interior"] or z<-.025 else ("FringeOuter",.124)
            elif lock["zone"]=="temple" or lock["interior"]:
                band,offset="SideInner",-.045
            else:
                band,offset="SideOuter",.075
            # Relief, exposure and the presence of a genuinely free end
            # decide the sublayer. Never alternate by label number or split
            # a support and its child between two different depth planes.
            evidence=.52*np.tanh(z/.07)+.32*(2*lock["exposure"]-1.)
            evidence+=.16*(-1 if lock["interior"] else 1)
            tier=min(count-1,max(0,int(count*(.5+.5*evidence))))
            parallax=lift*(tier/max(1,count-1)-.5)*.12 if count>1 else 0.
            parent=(band,float(offset+np.clip(z,-.04,.04)+parallax),tier)
        levels[lock["name"]]=parent
        lock.update(band=parent[0],offset=parent[1],tier=parent[2])
    if not back:
        _couple_roots(locks,p,families)
    order=["Crown","Nape","RearInner","RearOuter","SideInner","SideOuter","FringeInner","FringeOuter"]
    # All descendants stay in the same depth group as their root.
    locks.sort(key=lambda q:(order.index(q["band"]),q["tier"]))


def _couple_roots(locks,p,families):
    """Fit depth continuously across families sharing a painted surface.

    Independent offsets remain at loose tips. Interior guides on contiguous
    fabric-like sheets of hair must not shear off halfway through a line.
    """
    if not hasattr(p,"unit") or not all("_owner" in a for a in locks):
        return
    roots={r:i for i,r in enumerate(dict.fromkeys(families.values()))}
    if len(roots)<2:
        return
    patches=np.zeros((p.h,p.w),np.int32)
    offsets=np.zeros(len(roots))
    for lock in locks:
        if lock["fixed"]:
            continue
        owner=lock["_owner"]
        i=roots[families[lock["name"]]]
        offsets[i]=lock["offset"]
        x,y=lock["x"],lock["y"]
        h,w=owner.shape
        patches[y:y+h,x:x+w][owner]=i+1
    neighbors=np.zeros((len(roots),len(roots)))
    for a,b in ((patches[:-1],patches[1:]),(patches[:,:-1],patches[:,1:])):
        edge=(a!=b)&(a>0)&(b>0)
        np.add.at(neighbors,(a[edge]-1,b[edge]-1),1.)
    neighbors=neighbors+neighbors.T
    # Solve weighted least squares on shared edges. A pair touching at a
    # single tip does not constrain the entire length of either strand.
    strength=np.clip((neighbors/p.unit-.09)*1.36,0.,2.4)
    fitted=np.linalg.solve(np.eye(len(roots))+np.diag(strength.sum(1))-strength,offsets)
    for lock in locks:
        if not lock["fixed"]:
            lock["offset"]=float(fitted[roots[families[lock["name"]]]])


def underpaint(locks,unit,source):
    """Keep the line on its moving owner, with hidden paint on deeper locks.

    Blurring every cut independently puts the same ink on both sides of a
    moving seam. Partition visible coverage first and solve source-over alpha
    front to back. Only a fully hidden layer may extend beneath its neighbour.
    Do this separately for each tied tail, which has its own crown.
    """
    # Never spread across the outer ink. At a pointed end the margin must
    # taper all the way to zero, otherwise several locks carry the same tip.
    inside=cv2.distanceTransform(np.pad((source[:,:,3]>130).astype(np.uint8),1),
                                 cv2.DIST_L2,5)[1:-1,1:-1]
    taper=smooth((inside-.84)/max(1.55,.062*unit))
    for tail in {q.get("tail") for q in locks if "_owner" in q}:
        group=[q for q in locks if "_owner" in q and q.get("tail")==tail]
        total=np.zeros(source.shape[:2],np.float32)
        above=np.zeros_like(total)
        hidden=np.zeros_like(total,dtype=bool)
        items=[]
        for part in reversed(group):
            x,y=part["x"],part["y"]
            owner=part.pop("_owner")
            h,w=owner.shape
            box=np.s_[y:y+h,x:x+w]
            # Blur only the split between painted pixels. The original
            # subpixel coverage remains the sole silhouette of the whole layer.
            weight=cv2.GaussianBlur(owner.astype(np.float32),(3,3),.53)
            weight*=part["rgba"][:,:,3]>0
            total[box]+=weight
            items.append((part,owner,box,weight))
        for part,owner,box,weight in items:
            image=part["rgba"]
            a=image[:,:,3]
            src=source[box][:,:,3]
            target=src.astype(np.float32)/255.
            exposed=target*weight/np.maximum(total[box],1.e-7)
            remaining=1.-above[box]
            visible=np.minimum(1.,exposed/np.maximum(remaining,1.e-6))
            # The lower stroke can appear when its neighbour lifts. Its
            # underside should continue its own colour, never a second copy
            # of its neighbour's edge, lash, ornament or highlight.
            behind=hidden[box] & (src>=254) & (a>0) & ~owner
            extension=np.rint(np.where(behind,a*taper[box],0))
            a[:]=np.maximum(np.rint(255.*visible),extension)
            above[box]+=exposed
            hidden[box]|=owner
            part["underlap_px"]=int(behind.sum())
            if not behind.any():
                continue
            # Resample the interior, leaving a one-pixel transition at the
            # stroke. This is restricted to the hidden side, never the tips.
            core=(owner & (src>190)).astype(np.float32)
            if not core.any():
                continue
            radius=float(np.clip(.038*unit,.85,6.))
            blur=lambda v:cv2.GaussianBlur(v,(0,0),radius)
            den=blur(core)
            rgb=blur(image[:,:,:3]*core[:,:,None])/np.maximum(.0001,den[:,:,None])
            distance,index=cv2.distanceTransformWithLabels(1-core.astype(np.uint8),
                          cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
            lut=np.zeros((int(index.max())+1,3),np.float32)
            lut[index[core>0]]=rgb[core>0]
            paint=.7*lut[index]+.3*np.where((den>.01)[:,:,None],rgb,lut[index])
            fade=smooth((distance-.68)/1.54)*behind*taper[box]
            part["_seam"]=np.rint(255*fade).astype(np.uint8)
            image[behind,:3]=np.rint(np.clip(image[behind,:3]*(1.-fade[behind,None])+
                                               paint[behind]*fade[behind,None],0,255))
            part["_seam_origin"]=(part["x"],part["y"])
            part["_extension"]=image[part["_seam"]>0,:3]


def restore_underlaps(pieces):
    """A registered source or regenerated high-resolution plate can carry
    the neighbouring stroke back into an extension during texture sampling."""
    pixels=0
    for piece in pieces:
        seam=piece.pop("_seam",None)
        if seam is None:
            continue
        # Restored wisps can expand the lock on any side after SR. Carry
        # the hidden samples in canvas space, never resize the seam to fit.
        base=piece["rgba"][:,:,:3]
        ox,oy=piece.pop("_seam_origin",(piece["x"],piece["y"]))
        y,x=np.nonzero(seam)
        a=seam[y,x]
        y+=oy-piece["y"]
        x+=ox-piece["x"]
        keep=(x>=0)&(y>=0)&(x<base.shape[1])&(y<base.shape[0])
        y,x=y[keep],x[keep]
        base[y,x]=piece.pop("_extension")[keep]
        pixels+=len(x)
        seam=np.zeros(base.shape[:2],np.uint8)
        seam[y,x]=a[keep]
        tex=piece.get("texels")
        if tex is None:
            continue
        h,w=tex.shape[:2]
        def up(array):
            return cv2.resize(array,(w,h),interpolation=cv2.INTER_LINEAR)
        fade=up(seam).astype(np.float32)/255.
        mask=(fade>0)&(tex[:,:,3]>0)
        paint=up(base)[mask].astype(np.float32)
        rgb=tex[mask,:3].astype(np.float32)
        tex[mask,:3]=np.rint(rgb+(paint-rgb)*fade[mask,None])
    return pixels


def plate(name,fg,alpha,parent,band,cell,**kw):
    a=np.rint(np.clip(alpha,0,1)*255).astype(np.uint8)
    x,y,w,h=cv2.boundingRect(a)
    cut=np.s_[y:y+h,x:x+w]
    art=np.zeros((h,w,4),np.uint8)
    art[:,:,:3]=fg[cut] if isinstance(fg,np.ndarray) else fg
    art[:,:,3]=a[cut]
    return dict(name=name,x=x,y=y,rgba=art,group=("Hair",band),band=band,
                parent=parent,cell=cell,**kw)


def lock_coverage(hair,skin,ref,unit):
    """Protect solid paint verified by the original, including pale reflections.

    Estimate colour error locally. A global hair colour is a poor predictor on
    multicoloured locks and specular bands. Never add support outside the cut.
    """
    a=hair[:,:,3].astype(np.float32)/255.
    mask=(a>.72)&(skin[:,:,3]>140)&(ref[:,:,3]>180)
    if not mask.any():
        return np.zeros_like(a)
    x=ref[:,:,:3].astype(np.float32)
    error=np.linalg.norm(x-hair[:,:,:3],axis=2)
    skin_error=np.linalg.norm(x-skin[:,:,:3],axis=2)
    # Only a close colour match away from an ambiguous skin rim may seed it.
    solid=smooth((a-.76)/.21)
    match=(1.-smooth((error-20.)/21.))*smooth((skin_error-error+3.)/15.)*solid*mask
    blur=max(.75,min(4.,.019*unit))
    field=cv2.GaussianBlur(match,(0,0),blur)
    # Extend across the small, noisy differences introduced by resizing.
    local=smooth((field-.26)/.34)
    conflict=smooth((error-skin_error-3.)/21.)
    rim=cv2.distanceTransform((a>.74).astype(np.uint8),cv2.DIST_L2,5)
    inside=smooth((rim-.5)/max(1.3,min(.018*unit,3.)))
    # When the two readings coincide in RGB the cut wins inside a solid
    # strand. Do not make a new opening to explain a pale reflection.
    ambiguous=inside*(1.-smooth((error-21.)/18.))*(1.-smooth((error-skin_error-11.)/14.))
    return np.minimum(solid,np.maximum(np.maximum(match,local*(1.-conflict)),ambiguous))*mask


def clean_fringe(images,p,ref):
    """Unmix skin-coloured fragments and eyelashes from front-hair edges."""
    if ref is None:
        return
    l,t,r,b=p.face_box
    region=np.s_[t:b,l:r]
    src=ref[region][:,:,:3].astype(float)
    skin=images["face"][region]
    front=images["front hair"][region]
    a=front[:,:,3].astype(float)/255.
    rgb=front[:,:,:3].astype(float)
    inside=(skin[:,:,3]>180)&(a>.02)
    solid=inside&(a>.96)
    if solid.sum()<16:
        return
    # Estimate this portrait's pigment axis. When the colours coincide
    # (e.g. silver bangs over pale skin), retain the source transparency.
    hair=np.median(rgb[solid],axis=0)
    dermis=skin[:,:,:3].astype(float)
    direction=dermis-hair
    length=np.linalg.norm(direction,axis=2)
    weight=smooth((length-64)/88)*inside
    def fraction(pixels):
        return np.sum((dermis-pixels)*direction,axis=2)/np.maximum(1,length*length)
    observed=fraction(src)
    paint=fraction(rgb)
    # A true highlight remains embedded in a lock. Restrict the cleanup to
    # the narrow border of the facial cut, including incorrectly opaque rims.
    dist=cv2.distanceTransform((a>.72).astype(np.uint8),cv2.DIST_L2,5)
    width=max(2.,.14*p.unit)
    edge=1.-smooth((dist-width*.42)/width)
    mix=weight*edge
    confidence=lock_coverage(front,skin,ref[region],p.unit)
    mix*=1.-confidence
    p.front_support=np.zeros(ref.shape[:2],np.float32)
    p.front_support[region]=confidence
    eye=np.maximum(images["eyewhite-r"][region][:,:,3],images["eyewhite-l"][region][:,:,3])
    # Require both an underlying eye mask and a weak connection to the
    # opaque lock. Preserve hair painted continuously across a hidden eye.
    eye_edge=smooth((eye.astype(float)-68.)/122.)*edge
    # Do not confuse a dense fringe over the iris with loose eyelash
    # fragments. A dark opaque lock also has to cover the eye at rest.
    for suffix in ("r","l"):
        lid=images["eyewhite-"+suffix][region][:,:,3]>96
        if lid.any() and (a[lid]>.8).mean()>.42:
            eye_edge[lid]*=1.-smooth((a[lid]-.53)/.35)
    matte=smooth((observed-.23)/.56)
    matte*=1.-eye_edge
    cleaned=a*(1-mix)+mix*np.minimum(a,matte)
    front[:,:,3]=np.rint(255*cleaned)
    tint=mix*smooth((.88-paint)/.56)
    front[:,:,:3]=np.rint(rgb+(hair-rgb)*tint[:,:,None])


def supported_roots(images,p):
    """Underpaint only the hair-to-hair span hidden by a side ornament or cheek.

    The two free lengths may part in opposite directions. A construction
    based on the rear silhouette alone cannot tell whether the empty wedge
    at the join is open sky or sits directly behind a moving ear or ribbon.
    """
    d=p.unit
    back=images["back hair"]
    front=images["front hair"][:,:,3]
    face=images["face"][:,:,3]
    yy,xx=np.ogrid[:p.h,:p.w]
    block=np.maximum(front,face)
    for key in ("ears-l","ears-r","headwear"):
        if key in images:
            block=np.maximum(block,images[key][:,:,3])
    opaque=back[:,:,3]>106
    if not np.any(opaque&(block>129)):
        return None
    # Connect the two sides of a gap only behind a real occluder. Keep
    # sky between flying locks, hanging ribbons and looped ornaments.
    width=max(2,round(.27*d))
    joined=cv2.morphologyEx(opaque.astype(np.uint8),cv2.MORPH_CLOSE,
                             np.ones((1,2*width+1),np.uint8))>0
    y=(yy-p.cy)/d
    x=abs((xx-p.cx)/d)
    reach=(x>.44)&(x<1.84)&(y> -1.45)&(y<1.19)
    hidden=(block>129)&(~opaque)&joined&reach
    n,ids,stats,_=cv2.connectedComponentsWithStats(hidden.astype(np.uint8))
    keep=(stats[:,4]>max(6.,.004*d*d))&(stats[:,3]>.12*d)
    keep[0]=False
    if not keep.any():return None
    r=max(2,round(.105*d))
    a=cv2.dilate(keep[ids].astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,)*2))>0
    safe=opaque|(block>126)
    under=a&safe
    core=(back[:,:,3]>194)
    if not core.any():return None
    _,idx=cv2.distanceTransformWithLabels((~core).astype(np.uint8),cv2.DIST_L2,5,
                                           labelType=cv2.DIST_LABEL_PIXEL)
    color=np.zeros((idx.max()+1,3),np.float32)
    color[idx[core]]=back[core,:3]
    rgb=cv2.GaussianBlur(color[idx],(0,0),max(.6,.016*d))*.90
    # The temporary occluder is a binary test, not an alpha contour. Copying
    # its exact staircase back after smoothing prints a sawtooth beside an
    # ear whenever a pin swings aside. Fit the curve along the tangent and
    # restrict the falloff to the original subpixel silhouette.
    from portrait_fringe import fair_curve
    x0,y0,w,h=cv2.boundingRect(a.astype(np.uint8))
    r=max(4,round(.15*d))
    window=np.s_[max(y0-r,0):y0+h+r,max(x0-r,0):x0+w+r]
    sigma=max(.85,min(.016*d,4.5))
    matte=fair_curve(under[window].astype(np.float32),sigma)
    alpha=np.zeros_like(under,dtype=np.float32)
    # Leave at most one native pixel of coverage beyond the half-alpha
    # contour. A genuine open loop has no support away from its edges.
    support=np.maximum(block[window],back[window][:,:,3]).astype(np.float32)/255.
    falloff=cv2.GaussianBlur(support,(0,0),max(.68,.45*sigma))
    alpha[window]=smooth((matte-.30)/.41)*smooth(falloff/.44)
    return np.clip(rgb,0.,255.).astype(np.uint8),alpha


def turn_lining(images, p, ref, parent):
    """Continue the observed hair shell into the space swept by a turning head.

    A split may leave a U-shaped opening exactly the size of the *resting*
    face. The face and the hair have different projected travel, so the
    backing must extend under the cheeks. Keep the source's open loops.
    """
    if ref is None:
        return
    d = p.unit
    x0, x1 = max(0, int(p.cx-2*d)), min(p.w, int(p.cx+2*d))
    y0, y1 = max(0, int(p.cy-2.45*d)), min(p.h, int(p.cy+1.8*d))
    box = np.s_[y0:y1, x0:x1]
    back = images["back hair"][box]
    fore = images["front hair"][box]
    face = images["face"][box][:,:,3] > 110
    visible = ref[box][:,:,3] > 144
    if not np.any(visible & face):
        return
    # Use only opaque hair as the colour source. Prefer rear pigment where
    # available. The nearest visible face, eye, clothing or hat cannot leak in.
    rear = back[:,:,3] > 180
    hair = (fore[:,:,3] > 190) | rear
    if (rear & visible).sum() < .30*d*d or not np.any(hair):
        return
    v = (np.arange(y0,y1)[:,None]-p.cy)/d
    def unit(mask):
        return cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)/d
    near_head = unit(~face)
    # Preserve the input silhouette even when long flyaways almost touch it.
    coverage = unit(visible)
    near_hair = unit(~hair)
    # Face width varies with the projected eye spacing. Restrict the shell
    # by the measured face silhouette even on a foreshortened three-quarter view.
    interior = (near_head < .33) & (near_hair < .49)
    behind = (v < 1.39) & (v > -2.22)
    support = interior & behind & visible
    if not support.any():
        return
    core = (rear | (hair & (unit(~rear) > .28))) & visible
    _, nearest = cv2.distanceTransformWithLabels((~core).astype(np.uint8), cv2.DIST_L2,
                                                 5, labelType=cv2.DIST_LABEL_PIXEL)
    paint = np.zeros((nearest.max()+1, 3), np.float32)
    paint[nearest[core]] = np.where(rear[core,None],back[core,:3],fore[core,:3])
    # No second strand outline appears when the lock uncovers the roots.
    pigment = cv2.GaussianBlur(paint[nearest],(0,0),max(.85, .028*d))*.94
    fill = smooth((coverage-.014)/.033) * smooth(unit(support)/.052)
    if not (fill > .5).any():
        return
    layer = plate("HairLiningTurn", np.clip(np.rint(pigment),0,255), fill, parent,
                  "RearLining", 8, params=[])
    layer["x"] += x0
    layer["y"] += y0
    return layer


def release_temple(images, p, ref):
    """Remove a side lobe of the generated skin plate over a painted ear.

    A cutout sometimes groups the swept-back tuft above the ear with the
    cheek. Look for a sudden horizontal step on an otherwise continuous
    vertical rim and require a hair/ear backing across the whole wedge.
    Coordinates are levelled and both flanks use the same distance field.
    """
    if ref is None:
        return 0
    d=p.unit
    h,w=ref.shape[:2]
    top=max(0,int(p.cy-.86*d))
    stop=min(h,int(p.cy+.48*d))
    count=0
    for side,name in ((-1,"ears-r"),(1,"ears-l")):
        if name not in images:
            continue
        # Work outwards from the eye midpoint.
        roi=np.s_[top:stop,int(p.cx)::side]
        jaw=images["face"][roi]
        ear=images[name][roi]
        back=images["back hair"][roi]
        front=images["front hair"][roi]
        dst=ref[roi]
        face=jaw[:,:,3]>128
        dist=np.arange(face.shape[1])[None,:]
        edge=np.max(np.where(face,dist,0),axis=1).astype(float)
        if len(edge)<12:
            continue
        span=max(2,round(.065*d))
        drop=edge[:-span]-edge[span:]
        start=int(np.argmax(drop))
        end=start+span
        if drop[start]<.22*d or not .87*d<edge[end]<1.46*d:
            continue
        if not p.cy-.13*d<top+end<p.cy+.39*d:
            continue
        if len(edge)-end<span or np.max(edge[end:end+span])>edge[end]+.06*d:
            continue
        # Continue the cheek towards the upper skull. Keep the skin intact
        # below the corner, and do not cross the eye or the brow.
        reach=(end-np.arange(len(edge))[:,None])/d
        contour=edge[end]+1.+d*(.09*reach+.70*reach**2)
        trim=smooth((dist-contour)/max(1.,.03*d))*(reach>0)
        area=face&(trim>.45)
        if area.sum()<.035*d*d or area.sum()>.73*d*d:
            continue
        if (ear[:,:,3][area]>128).sum()<max(3,.008*d*d):
            continue
        covered=np.maximum(back[:,:,3],ear[:,:,3])
        if (covered[area]>180).mean()<.97:
            continue
        observed=dst[area,:3].astype(np.float32)
        def error(layer):
            return np.where(layer[area,3]>136,np.linalg.norm(
                layer[area,:3]-observed,axis=1),np.inf)
        support=np.minimum.reduce([error(front),error(back),error(ear)])
        if (support+5<error(jaw)).mean()<.55:
            continue
        jaw[:,:,3]=np.rint(jaw[:,:,3]*(1.-trim))
        count+=int(area.sum())
    return count


def behind_hair(ear, jaw, rear, ref, p, side):
    """Find an inferred far ear that was occluded in the actual painting.

    Keep its mesh, but put it behind the hair that covers the ear in the
    source. Do not touch animal ears, the near ear or uncertain evidence.
    """
    if ref is None or p.surface.profile_blend(side)<.5:
        return False
    x,y,w,h=cv2.boundingRect((ear[:,:,3]>128).astype(np.uint8))
    if not w or h>1.10*p.unit or abs(y+.5*h-p.cy)>.57*p.unit:
        return False
    roi=np.s_[y:y+h,x:x+w]
    sample=(ear[roi][:,:,3]>128)&(jaw[roi][:,:,3]<128)&(ref[roi][:,:,3]>128)
    if sample.sum()<max(10,.012*p.unit**2):
        return False
    painted=ref[roi][sample,:3].astype(np.float32)
    de=np.linalg.norm(ear[roi][sample,:3]-painted,axis=1)
    dr=np.linalg.norm(rear[roi][sample,:3]-painted,axis=1)
    covered=(rear[roi][sample,3]>155)&(dr+12<de)&(dr<58)
    return bool((de<35).mean()<.19 and covered.mean()>.48)


def layers(images,p,ref,face_parent,rear_parent):
    """Recover contours that belong in front of the skin, behind the loose locks."""
    rear,front=[],[]
    d=p.unit
    yy,xx=np.ogrid[:p.h,:p.w]
    u,v=(xx-p.cx)/d,(yy-p.cy)/d
    back=images["back hair"]
    crown=images["front hair"]
    jaw=images["face"]
    # A second skin of hair behind the head fills inter-strand undercuts.
    # Erode its exposed rim so the original flyaways retain their silhouette.
    inside=cv2.distanceTransform((back[:,:,3]>160).astype(np.uint8),cv2.DIST_L2,5)
    lining=smooth((inside-.028*d)/(.10*d))*smooth((2.45-v)/.97)
    if np.any(lining>.2) and not p.tails:
        rgb=cv2.GaussianBlur(back[:,:,:3],(0,0),max(.72,.026*d))
        rear.append(plate("HairLining",np.rint(rgb*.89),lining,rear_parent,
                          "RearLining",9,params=[]))
    turn = turn_lining(images, p, ref, rear_parent)
    if turn is not None:
        rear.insert(0, turn)
    support=supported_roots(images,p)
    if support is not None:
        pigment,coverage=support
        for sign,suffix in ((-1,"L"),(1,"R")):
            opacity=coverage*(sign*u>0)
            if np.any(opacity>.5):
                rear.append(plate("SideRoot"+suffix,pigment,opacity,rear_parent,
                                  "RearLining",6,params=[]))
    # Leave the forehead clear when the fringe lifts. A duplicate fringe
    # attached to the jaw stays visible behind the moving locks.
    if ref is None:
        return rear,front
    # Fit the material using the local observation, not a fixed skin colour.
    # Keep both reference masks in the same space and at the same revision.
    # A regenerated hair plate may have a perfectly valid *hidden* cut,
    # which becomes a bare stripe if it is also used as a temple matte.
    back=getattr(p,"registered_back",back)
    crown=getattr(p,"registered_front",crown)
    observed=ref[:,:,:3].astype(np.float32)
    skin=jaw[:,:,:3].astype(np.float32)
    hair=back[:,:,:3].astype(np.float32)
    err_skin=np.linalg.norm(observed-skin,axis=2)
    err_hair=np.linalg.norm(observed-hair,axis=2)
    # A released tuft still supplies colour evidence for the temple above
    # it. Infer the arc on the original contour, then clip to the new jaw.
    skin_alpha=getattr(p,"original_skin",jaw[:,:,3])
    support=(skin_alpha>65)&(back[:,:,3]>100)&(ref[:,:,3]>160)
    support&=(np.abs(u)>.58)&(v<.42)&(v>-1.42)
    # Keep eyes, brows and jewellery off the temple plate.
    for name,img in images.items():
        if name.startswith(("eyewhite-","eyebrow-","eyelash-","irides-","earwear","eyewear","headwear")):
            support&=img[:,:,3]<90
    margin=max(1,round(.065*d))
    # Signed lateral distance, measured in the levelled head frame. Follow
    # each portrait's cheek silhouette, including an asymmetric near temple.
    rim=skin_alpha>48
    outer=np.where(rim,xx,-1).max(axis=1)[:,None]
    inner=np.where(rim,xx,p.w).min(axis=1)[:,None]
    evidence=support&(crown[:,:,3]<186)&(err_skin>46)&(err_skin-err_hair>22)
    for sign,side in ((-1,"L"),(1,"R")):
        mark=(evidence&(sign*u>0)).astype(np.uint8)
        num,labels,stats,_=cv2.connectedComponentsWithStats(mark)
        keep=[i for i in range(1,num) if stats[i,4]>=max(3,.002*d*d) and stats[i,3]>=.1*d]
        # A patch confined to the ear or lower cheek is not a temple.
        keep=[i for i in keep if stats[i,1]<p.cy-.085*d]
        if not keep:
            continue
        # Interior dark pixels between the bang tips can be brows. Only
        # recover clusters that reach the lateral outline of the face.
        lateral=outer-xx if sign>0 else xx-inner
        keep=[i for i in keep if np.any((labels==i)&(lateral<.14*d))]
        if not keep:
            continue
        mask=np.isin(labels,keep).astype(np.uint8)
        # Estimate a continuous sideburn across missing and occluded rows.
        # Feather the inner boundary only. The outside overlaps the cheek
        # mask, so even a large turn cannot expose a stepped rectangular cut.
        depth=(outer-xx if sign>0 else xx-inner).astype(np.float32)
        extent=np.where(mask,depth+1,0).max(axis=1).reshape(-1,1)
        extent=cv2.dilate(extent,np.ones((2*margin+1,1),np.uint8))
        extent=cv2.GaussianBlur(extent,(1,0),max(.85,.046*d))
        # Taper down the side of the skull instead of ending in a blunt
        # horizontal edge. Keep visible skin between the lock and the ear.
        tail=(int(np.nonzero(mask)[0].max())-yy)/d
        # A wide temple at three-quarter view may cross the nominal strip.
        # Follow the observed hair only where the outer band is already
        # supported, above the ear and well clear of the nearer eye.
        observed_side=support&(sign*u>.97)&(v<-.08)&(err_hair+6<err_skin)&(err_hair<38)
        wide=observed_side&(depth>=0)&(depth<.69*d)&(extent>.10*d)
        reach=np.where(wide,depth+1,0).max(axis=1).astype(np.float32)[:,None]
        reach=cv2.GaussianBlur(reach,(1,0),max(1.,.064*d))
        width=np.maximum(np.minimum(.27*d,extent+smooth(extent/2)*.054*d),reach)
        width*=.46+.54*smooth((tail+.10)/.26)
        hidden=smooth((crown[:,:,3].astype(float)-42)/143)
        width=width+hidden*.12*d*smooth(extent/2)
        feather=max(1.,.038*d)
        a=smooth((width-depth+.55*feather)/(1.35*feather))*smooth(width/feather)
        a*=smooth((depth+3)/2)*smooth((sign*u-.53)/.14)*(back[:,:,3]>100)
        a=cv2.GaussianBlur(a,(0,0),max(.68,.017*d))
        if hasattr(p,"original_skin"):
            a*=jaw[:,:,3]>0
            mask*=jaw[:,:,3]>65
            if not mask.any():
                continue
        # Use the reconstructed hair for the underside and only use original
        # colours where they agree, so no sliver of skin is baked onto it.
        confidence=smooth((err_skin-err_hair-8.)/40.)*(err_hair<60.)
        rgb=hair+confidence[:,:,None]*(observed-hair)
        rgb=cv2.bilateralFilter(rgb.astype(np.float32),5,38,1.6)
        if not (a>.5).any():
            continue
        # Use the same cheek deformer and key range as the underlying jaw.
        # This keeps the seam attached even when fringe inertia is maximal.
        layer=plate("TempleCover"+side,rgb,a,face_parent,"Temple",3,
                    params=["ParamAngleX","ParamMouthOpenY"],deform=p.jaw,mask="jaw")
        layer["restored_px"]=int(mask.sum())
        sy,sx=np.nonzero(mask)
        step=max(1,int(np.ceil(len(sx)/400)))
        layer["samples"]=np.column_stack((sx+.5,sy+.5))[::step].tolist()
        front.append(layer)
    return rear,front


def under_ornament(rgb, alpha, skin, ornament, unit):
    """Continue a root behind a pin. Never bridge a path to the forehead.

    Hat and ribbon cutouts are often visible only when the two depths diverge
    on a turn. Work on the final backing alpha, since both its visibility ramp
    and the colour confidence can leave a small hole in a supported root.
    """
    if ornament is None or not (ornament[:,:,3]>170).any():
        return
    n,ids,stats,_=cv2.connectedComponentsWithStats((alpha<.53).astype(np.uint8))
    h,w=alpha.shape
    for i,(x,y,a,b,size) in enumerate(stats[1:],1):
        if (min(x,y)<1 or x+a>=w or y+b>=h or size>.075*unit**2
                or max(a,b)>.40*unit):
            continue
        zone=ids==i
        if ((ornament[:,:,3][zone]>170).mean()<.72 or
                (skin[:,:,3][zone]>170).mean()<.95):
            continue
        # Continue only the local backing pigment. Sampling the ornament
        # itself would leave a second dark outline when the pin moves away.
        core=zone | ((alpha<.84)&cv2.dilate(zone.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool))
        src=np.rint(rgb).clip(0,255).astype(np.uint8)
        rgb[core]=cv2.inpaint(src,core.astype(np.uint8),3,cv2.INPAINT_NS)[core]
        alpha[core]=np.maximum(alpha[core],skin[:,:,3][core]/255.)


def cover_painted_roots(rgb, alpha, observed, jaw, d):
    """Seal enclosed gaps in the underpaint only with source evidence.

    White and grey bangs can be assigned to skin by the split. A fine
    highlight must stay with the turning hair, not become a patch of skin.
    Open partings and real holes between strands are never candidates.
    """
    h, w = alpha.shape
    n, ids, stats, _ = cv2.connectedComponentsWithStats((alpha < .5).astype(np.uint8))
    fixed = 0
    for k, (x, y, width, height, size) in enumerate(stats[1:], 1):
        if x == 0 or y == 0 or x+width >= w or y+height >= h:
            continue
        if size > .055*d*d or max(width, height) > .36*d:
            continue
        hole = ids == k
        if (observed[hole, 3] < 180).any() or (jaw[hole, 3] < 90).any():
            continue
        band = cv2.dilate(hole.astype(np.uint8), np.ones((5, 5),np.uint8)).astype(bool)
        rim = band & (alpha > .83) & (observed[:,:,3] > 180)
        if rim.sum() < max(4, .25*size):
            continue
        # The remnant has to continue the colour of nearby visible locks
        # and the underpaint. A skin-coloured spot gets neither test free.
        ink = observed[hole, :3].astype(np.float32)
        on_rim = np.median(observed[rim, :3], axis=0)
        below = np.median(rgb[rim], axis=0)
        if (np.max(abs(ink-on_rim),axis=1) < 24).mean() < .73:
            continue
        if np.max(abs(np.median(ink, axis=0)-below)) > 32:
            continue
        # Reuse the measured colours of the original lines, with just the
        # local brightness offset of this particular hidden hair material.
        rgb[hole] = np.clip(ink + np.clip(below-on_rim,-12,12),0,255)
        alpha[hole] = 1.
        fixed += int(size)
    return fixed


def scalp_cap(images,p,ref,face_parent,original_front=None):
    """Cover only the hair-bearing upper skull in the registered eye frame.

    A complete face is deliberately painted under moving locks. The rear hair
    sits behind that face, so it cannot by itself close a gap above the hairline.
    Keep a thin interior layer at the face depth, clipped to its silhouette.
    """
    l,t,r,b=p.face_box
    height=p.cy-t
    if height<.5*p.unit or r-l<8:
        return
    box=np.s_[t:min(b,int(np.ceil(p.cy))),l:r]
    skin=images["face"][box]
    back=images["back hair"][box]
    front=(images["front hair"] if original_front is None else original_front)[box]
    h,w=skin.shape[:2]
    y,x=np.ogrid[:h,:w]
    edge=np.clip(abs(x+l-p.cx)/max(1,.5*w),0.,1.)
    # Extend further down at the temples. Never inherit the ends of the
    # bangs, eyebrow ink, a hat or a highlight from a moving accessory.
    limit=height*(.44+.27*smooth((edge-.55)/.37))
    # On a turned face the temple outline can recede far inside the
    # bounding box. Follow each scanline of the jaw. Only extend a root
    # that was continuously covered by hair across the upper temple.
    # The arc ends beside the eye and never copies loose fringe artwork.
    if ref is not None:
        face=skin[:,:,3]>50
        left=np.where(face,x,w).min(axis=1,keepdims=True)
        right=np.where(face,x,-1).max(axis=1,keepdims=True)
        inset=np.minimum(x-left,right-x)
        d=p.unit
        near=(inset>=0)&(inset<.16*d)&(edge>.50)
        dense=(front[:,:,3]>164)&(back[:,:,3]>130)&(ref[box][:,:,3]>166)
        # On a rolled head, the outer temple can be painted entirely on
        # the rear plate until it meets a swept-back lock. Require a
        # continuous overlap below and positive colour evidence above it.
        # A skin-coloured parting must remain open even over dense back hair.
        painted = ref[box][:,:,:3].astype(np.float32)
        ds = np.linalg.norm(painted-skin[:,:,:3],axis=2)
        db = np.linalg.norm(painted-back[:,:,:3],axis=2)
        behind = (back[:,:,3]>186)&(ref[box][:,:,3]>180)&(db<28)&(ds>11)&(db+4<ds)
        for flank in (x+l<p.cx,x+l>=p.cx):
            strip=flank&near
            window=strip&(y>height-.81*d)&(y<height-.13*d)
            if window.sum()<max(6,.025*d*d):
                continue
            if dense[window].mean()<.78:
                lower = window & (y>height-.40*d)
                upper = window & (y<=height-.40*d)
                if (not lower.any() or not upper.any() or dense[lower].mean()<.88
                        or behind[upper].mean()<.44 or (dense | behind)[window].mean()<.71):
                    continue
            # The stationary underside stops before the first exposed
            # skin. Roll off at the hairline and leave the inner part clear.
            covered=(dense&strip).sum(axis=1)>=.68*np.maximum(1,strip.sum(axis=1))
            rows=np.flatnonzero(covered)
            if not len(rows):
                continue
            end=min(height-.045*d,rows[-1]+1.)
            arc=end-.67*d*smooth((inset-.065*d)/(.24*d))
            limit=np.where(flank&(edge>.50),np.maximum(limit,arc),limit)
    eligible=(y<limit)&(skin[:,:,3]>16)
    supported=front[:,:,3]>152
    rear=back[:,:,3]>172
    if ref is not None:
        observed=ref[box][:,:,:3].astype(np.float32)
        to_skin=np.linalg.norm(observed-skin[:,:,:3],axis=2)
        to_rear=np.linalg.norm(observed-back[:,:,:3],axis=2)
        supported|=rear&(to_rear+5<to_skin)&(ref[box][:,:,3]>175)
        # Keep intentionally exposed forehead and partings, including bald
        # portraits with a rear hair mass and no bangs over the forehead.
        supported&=~((to_skin<9)&(to_skin+6<to_rear)&(front[:,:,3]<70))
        # The layer splitter sometimes paints a lock into both the upper
        # face and the rear hair. A colour match to that part of the face
        # then cuts a skin-shaped window in the cap. Check against an
        # independent cheek sample, only along an established side root.
        lower=images["face"][int(np.ceil(p.cy)):b,l:r]
        cheeks=lower[lower[:,:,3]>192,:3]
        if len(cheeks)>.25*d*d:
            tone=np.median(cheeks,axis=0)
            contrast=np.linalg.norm(observed-tone,axis=2)
            likely=eligible&(edge>.64)&rear&(ref[box][:,:,3]>192)&(
                to_rear<26)&(contrast>to_rear+30)
            n,labels=cv2.connectedComponents(likely.astype(np.uint8))
            known=np.bincount(labels[supported],minlength=n)
            missing=np.bincount(labels[~supported],minlength=n)
            bridge=(missing>.02*d*d)&(known>.35*missing)
            bridge[0]=False
            supported|=bridge[labels]
    support=eligible&supported
    if np.count_nonzero(support)<max(8,.10*eligible.sum()):
        return
    pad=max(1,round(.045*p.unit))
    # Close sampling pinholes only. Large uncovered skin stays uncovered.
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(pad*2+1,)*2)
    fill=cv2.morphologyEx(support.astype(np.uint8),cv2.MORPH_CLOSE,kernel)
    # Reserve the path of the exposed parting during head turns. Looking at
    # the static fringe alone leaves a rectangular swatch on the forehead.
    # Only cut away from an opening connected to the face. Do not erode the
    # outside of the skull or create new islands of scalp at the crown.
    opening=(~supported)&(skin[:,:,3]>172)
    seed=opening&(y>.75*height)&(edge<.73)
    if seed.any():
        labels_count,labels=cv2.connectedComponents(opening.astype(np.uint8))
        linked=np.zeros(labels_count,bool)
        linked[labels[seed]]=True
        forehead=linked[labels]
        # Expand more horizontally than vertically. A parting reveals more
        # skin on yaw than on pitch. Retain a continuous margin at temples.
        clearance=cv2.distanceTransform((~forehead).astype(np.uint8),cv2.DIST_L2,5)
        inset=(1.-smooth((edge-.58)/.30))*min(.24*p.unit,.24*height)
        safe=smooth((clearance-inset)/max(1.,.095*p.unit))
    else:
        safe=1.
    alpha=(fill>0)*safe*smooth((limit-y)/max(1.,.09*p.unit))
    alpha*=skin[:,:,3]>8
    # The underside must not duplicate an outline at the free end of a lock.
    # Continue local hair pigment across tiny gaps in the rear matte.
    paint=np.where(rear[:,:,None],back[:,:,:3],front[:,:,:3])
    ink=(rear|(front[:,:,3]>155)).astype(np.float32)
    blur=lambda a:cv2.GaussianBlur(a,(0,0),max(.75,.022*p.unit))
    weight=blur(ink)
    rgb=blur(paint*ink[:,:,None])/np.maximum(.001,weight[:,:,None])
    alpha*=smooth(weight/.34)
    if ref is not None:
        cover_painted_roots(rgb,alpha,ref[box],skin,p.unit)
    if "headwear" in images:
        under_ornament(rgb,alpha,skin,images["headwear"][box],p.unit)
    if not (alpha>.5).any():
        return
    part=plate("ScalpCap",np.rint(rgb).clip(0,255),alpha,face_parent,"Scalp",
               int(np.clip(.075*p.unit,2,7)),params=["ParamAngleX","ParamMouthOpenY"],
               deform=p.jaw,mask="jaw")
    part["x"]+=l
    part["y"]+=t
    return part


def cheek_light(p,images,face_parent):
    """Turn a soft terminator around the painted cheek, clipped by the face."""
    yy,xx=np.ogrid[:p.h,:p.w]
    d=p.unit
    v=(yy-p.cy)/d
    surface=p.surface
    mesh=surface.mesh
    center,radius=surface.x,surface.rx
    if mesh is not None and surface.cheeks is not None:
        rows,left,right=surface.cheeks
        # Smooth the cross sections in eye space. An ellipse alone would
        # shade the entire narrow half of a three-quarter portrait.
        sides=np.column_stack([np.interp(yy.ravel(),rows,r) for r in (left,right)])
        sides=cv2.GaussianBlur(sides,(1,0),sigmaX=0.,sigmaY=max(1.,.085*d))
        center=sides.mean(axis=1,keepdims=True)
        radius=np.maximum(.38*d,.5*(sides[:,1:]-sides[:,:1]))
    for sign,side in ((-1,"L"),(1,"R")):
        u=sign*(xx-center)/radius
        a=smooth((u-.26)/.71)*smooth((v+1.2)/.85)*smooth((1.24-v)/.5)
        a*=images["face"][:,:,3]/255.
        if a.max()<.1:
            continue
        def shade(xy,values,s=sign):
            q,_=p.jaw(xy,values)
            turn=values["ParamAngleX"]/30
            if mesh is None:
                return q,.16*max(0.,s*turn)
            # The painting already includes lighting at rest. Fade the
            # added shade on a return to frontal instead of swapping it
            # to the opposite cheek prematurely.
            view=surface.rotation(turn,0.)@mesh.rest
            incidence=max(0.,s*view[0,2])-max(0.,s*mesh.rest[0,2])
            return q,min(.22,.40*max(0.,incidence))
        item=plate("PlaneShade"+side,(109,55,76),a,face_parent,"Lighting",6,
                   params=["ParamAngleX","ParamMouthOpenY"],deform=shade,mask="jaw",hidden=True)
        item["group"]=("Face","Lighting")
        item.pop("band")
        yield item
