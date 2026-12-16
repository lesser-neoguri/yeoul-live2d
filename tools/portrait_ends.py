"""Trace a side lock incorrectly baked into the collar of a separate garment.

A second segmentation cue is useful for dipped or shaded ends where the
colour changes at the shoulder. The marker is only a proposal. Keep the
registered paint, and require contact with the hair and independent proof
that restoring fabric actually erases the proposed extension.
"""

import json

import numpy as np
import cv2
from PIL import Image


MARK="Recolor every single strand of the character's hair in solid saturated neon green, including long side locks draped over the shoulders and the ends of curls over the clothes, whatever their original color. Keep the rest of the original image perfectly unchanged. No green on the face, eyes, ears, clothes, ribbons or cords. Preserve the exact hair outlines, size and position."
CLEAN="Repair this single isolated clothing layer from a layered anime drawing. Erase all the stray hair and curls left on the clothes, including any discolored ends. Continue the clean fabric and zipper behind them preserving the existing collar design, outlines, shading and perspective. Keep the same cropped garment on a pure white background. Do not add a person, skin, hair, face, letters or accessories."
LOCKS="Keep just the hair of the character without the person or clothing, cut out both side locks with the complete curls and wisps, preserve the exact silhouette and original strand color and detail. Fill the missing hair at the level of the collar. Perfect continuous anime locks. Remove all other objects, no clothing, no wires, no face, white background."


def placement(parts,size):
    if not {"face","front hair","topwear"}<=parts.keys():
        return None
    x,y,r,b=parts["face"]["xyxy"]
    fx,fy,fr,fb=parts["front hair"]["xyxy"]
    tx,ty,tr,tb=parts["topwear"]["xyxy"]
    unit=.5*(r-x)
    # Only an overlap at the shoulders can indicate a missing continuation.
    if (unit<39 or fb<ty-.04*unit or fb<b-.35*unit or
            tr<fx or tx>fr or tb<b+.58*unit or fb>b+3.05*unit):
        return None
    length=min(*size,int(round(unit*5.12)))
    left=int(np.clip(round((x+r-length)*.5),0,size[0]-length))
    top=int(np.clip(round(b-1.81*unit),0,size[1]-length))
    return dict(box=(left,top,left+length,top+length),
                unit=unit,mid=((x+r)*.5-left),jaw=b-top)


def stage(work,ref):
    work.mkdir(parents=True,exist_ok=True)
    ref=Image.fromarray(ref)
    rgb=Image.new("RGB",ref.size,"white")
    rgb.paste(ref,mask=ref.getchannel("A"))
    rgb.resize((1024,1024),Image.Resampling.LANCZOS).save(work/"ref.png")
    return [dict(source="ref.png",output="marked.png",prompt=MARK,seed=311)]


def read_tile(q,key,place):
    with Image.open(q/(key+".png")) as im:
        return np.array(im.convert("RGBA").crop(place["box"]))

def distance(mask):
    return cv2.distanceTransform((~mask).astype("uint8"),cv2.DIST_L2,5)


def marker_rgba(src,mark):
    # Select pixels changed by the query. Unedited green clothing is
    # neither an extension of a lock nor a reason to change its paint.
    def lime(rgb):
        r,g,b=cv2.split(rgb[:,:,:3].astype("float32"))
        return np.minimum(g-r,g-b)
    original=lime(src)
    after=lime(mark)
    return (after>53)&(after-original>40)&(src[:,:,3]>95)


def proposals(src,hair,shirt,mark,place):
    """Require a sizeable continuation touching a real tip on a visible lapel."""
    unit=place["unit"]
    yy,xx=np.indices(hair.shape[:2])
    known=hair[:,:,3]>128
    cloth=shirt[:,:,3]>146
    marker=marker_rgba(src,mark)
    overlap=(known&marker).sum()/max(1,known.sum())
    if overlap<.57 or marker.sum()>known.sum()*3.1:
        return []
    near=distance(known)
    garment=cloth|(distance(cloth)<.11*unit)
    novel=marker&~known&garment&(yy>=place["jaw"]-.13*unit)
    # Erosion breaks thin cords joining a lock. Reconstruct their
    # neighbourhood from the original outline only on the relevant side.
    peak=distance(~novel)
    count,ids,stats,_=cv2.connectedComponentsWithStats((peak>.026*unit).astype("uint8"))
    result=[]
    for k in range(1,count):
        x,y,w,h,n=stats[k]
        if n<.052*unit**2 or h<.36*unit or max(w,h)>2.4*unit:
            continue
        bulk=ids==k
        if peak[bulk].max()<.055*unit:
            continue
        region=(distance(bulk)<.06*unit)&novel
        if np.min(near[region])>.38*unit or (region&cloth).sum()<.60*region.sum():
            continue
        if np.median(near[region])<.15*unit or np.max(near[region])<.36*unit:
            continue
        # A lock below the painted collar can be misassigned to a
        # garment, but distant loose rear hair behind the arm stays rear.
        if abs(x+.5*w-place["mid"])>1.62*unit or y>place["jaw"]+1.45*unit:
            continue
        shared=region&cloth
        discrepancy=np.mean(abs(src[shared,:3].astype(float)-shirt[shared,:3]),axis=1)
        evidence=float(np.mean(discrepancy<16))
        if evidence<.55:
            continue
        result.append((region,dict(box=list(map(int,(x,y,w,h))),pixels=int(region.sum()),
                    same_paint=round(evidence,4),coverage=round(float(overlap),4),
                    gap=round(float(np.min(near[region])),2))))
    return result


def _outline(guide,seed,area,unit):
    """Snap to the actual paint at strand scale. The marker never contributes RGB."""
    halo=max(2.3,.048*unit)
    gap=distance(seed)
    inside=distance(~seed)
    marks=np.where(seed,cv2.GC_PR_FGD,cv2.GC_PR_BGD).astype("uint8")
    marks[(gap>halo)|~area]=cv2.GC_BGD
    marks[(inside>.57*halo)&area]=cv2.GC_FGD
    if not (marks==cv2.GC_FGD).any():
        return seed
    model=np.zeros((1,65),np.float64)
    background=model.copy()
    cv2.setRNGSeed(256)
    cv2.grabCut(guide.copy(),marks,None,background,model,3,cv2.GC_INIT_WITH_MASK)
    outline=(marks&1).astype(bool)
    n,ids=cv2.connectedComponents(outline.astype("uint8"))
    keep=np.unique(ids[outline&(inside>.57*halo)])
    return np.isin(ids,keep)


def _isolated(standalone,known,unit):
    """Read the editor's background from unoccupied image margins."""
    edge=distance(known)
    bg=standalone[(edge>.61*unit)&(np.arange(len(edge))[:,None]>.67*len(edge)),:3]
    if len(bg)<300:
        return None
    key=np.median(bg,axis=0)
    if np.mean(abs(bg.astype(float)-key).max(1)<18)<.58:
        return None
    diff=abs(standalone[:,:,:3].astype(float)-key).max(2)
    if not known.any():
        return None
    # A saturated editor backdrop may be close to the actual hair colour.
    # Estimate its separation using the registered roots.
    cutoff=np.clip(.49*np.median(diff[known]),28.,48.)
    marked=diff>cutoff
    if (marked&known).sum()<.77*known.sum() or marked.sum()>known.sum()*3.:
        return None
    return marked


def _link(known,tip,unit):
    """Find nearby painted interiors. A flyaway isn't a substantial root."""
    radius=max(1.25,.028*unit)
    thick=distance(~known)>radius
    tail=distance(~tip)>radius
    if not thick.any() or not tail.any():
        return None
    ys,xs=np.nonzero(tail)
    ys0,xs0=np.nonzero(thick)
    ok=ys0<np.median(ys)
    if not ok.any():
        return None
    yy,xx=ys0[ok],xs0[ok]
    i=np.argmin(distance(tail)[yy,xx])
    a=np.array([xx[i],yy[i]])
    i=np.argmin((xs-a[0])**2+(ys-a[1])**2)
    b=np.array([xs[i],ys[i]])
    if np.linalg.norm(a-b)>.43*unit or b[1]+.065*unit<a[1]:
        return None
    return a,b


def _cleanup(mask,nearby,unit):
    count,ids,stats,_=cv2.connectedComponentsWithStats(mask.astype("uint8"))
    keep=[i for i in range(1,count) if stats[i,4]>=.004*unit*unit and np.any(nearby[ids==i])]
    return np.isin(ids,keep)


def _recover_lock(mark,part,known,coverage,src,unit):
    # Allow wisps and sharp points to continue past the thick interior.
    search=distance(part)<.235*unit
    seed=coverage&search
    seed=_cleanup(seed,part,unit)
    if seed.sum()<.6*part.sum():
        return None
    ends=_link(known,part,unit)
    if not ends:
        return None
    a,b=ends
    connected=distance(seed)<.055*unit
    region=connected&(src[:,:,3]>145)&search
    shape=_outline(src[:,:,:3],seed,region,unit)
    # A narrow hole inside a loop is easy to absorb. Recover the marker's
    # outline only when the independent plate agrees.
    keep=mark&seed
    shape=(shape&(mark|seed))|keep
    shape&=~(distance(seed)>.022*unit)
    shape=_cleanup(shape,part,unit)
    overlap=(shape&part).sum()/max(1,(shape|part).sum())
    if overlap<.50:
        return None
    # The model may have painted a collar over part of a curl. Limit new
    # artwork to the short join, keeping the source texture on either side.
    gap_top=distance(known)
    gap_bottom=distance(part)
    radius=max(.18*unit,np.linalg.norm(a-b)*1.7)
    yy,xx=np.indices(known.shape)
    center=(a+b)*.5
    join=(np.hypot(xx-center[0],yy-center[1])<radius)&mark
    join&=(gap_bottom+gap_top<.53*unit)
    old=known|shape
    if np.linalg.norm(a-b)<.12*unit:
        join&=False
    joined=old|join
    _,index=cv2.connectedComponents((distance(~joined)>.013*unit).astype("uint8"))
    shared=np.intersect1d(index[known],index[part&shape])
    if not np.any(shared>0):
        return None
    join=_cleanup(join,shape|known,unit)
    return shape,join,ends,overlap


def _over(base,rgb,alpha):
    added=alpha.astype(float)
    under=base[:,:,3]/255.*(1.-added)
    total=under+added
    colour=(base[:,:,:3]*under[:,:,None]+rgb*added[:,:,None])/np.maximum(1e-8,total[:,:,None])
    use=added>0
    base[use,:3]=np.rint(colour[use]).clip(0,255).astype("uint8")
    base[use,3]=np.rint(255.*total[use]).astype("uint8")


def _join_paint(layer,mask,join,unit):
    """Suppress traces of the editor backdrop on translucent replacement tips.

    Project against a locally observed solid colour. Don't suppress a real
    coloured outline merely because its brightness differs from the fill.
    """
    rgb=layer[:,:,:3].astype(np.float32)
    interior=distance(~mask)
    far=distance(mask)>.12*unit
    if not far.any():
        return None
    key=np.median(rgb[far],axis=0)
    depth=max(1.8,.032*unit)
    core=(interior>depth)&(distance(join)<.24*unit)
    if not core.any():
        return None
    # Deep notches can contain blended key even inside the matte. Find a
    # robust pigment range from the centre of the replacement.
    samples=np.linalg.norm(rgb[core]-key,axis=1)
    separation=float(np.percentile(samples,65))
    solid=core&(np.linalg.norm(rgb-key,axis=2)>.79*separation)
    if not solid.any():
        return None
    local=_nearest(rgb,solid)
    axis=key-local
    delta=rgb-local
    mix=np.sum(axis*delta,axis=2)/np.maximum(1.,np.sum(axis**2,axis=2))
    residual=np.linalg.norm(delta-axis*mix[:,:,None],axis=2)
    spill=(residual<29)&(mix>.14)&(mix<1.12)
    edge=(interior<1.6)&(mix>.22)
    replace=join&(spill|edge)
    rgb[replace]=local[replace]
    return rgb


def _lock_matte(editor,mask,unit,detail=None):
    """Estimate subpixel alpha on the isolated hair plate, before resizing.

    The local editor can return a saturated key even when prompted for a
    white background. Sample both the backdrop and the closest opaque
    strands. Work in premultiplied colour while reducing to layer scale.
    """
    h,w=mask.shape
    kh,kw=editor.shape[:2]
    guide=cv2.resize(mask.astype("uint8"),(kw,kh),interpolation=cv2.INTER_NEAREST)>0
    u=unit*kw/w
    rgb=editor[:,:,:3].astype("float32")
    off=distance(guide)
    far=off>.25*u
    if far.sum()<240:
        return None
    key=np.median(rgb[far],axis=0)
    if np.mean(np.max(abs(rgb[far]-key),axis=1)<11)<.84:
        return None
    delta=rgb-key
    depth=distance(~guide)
    norm=np.linalg.norm(delta,axis=2)
    core=depth>max(.027*u,1.86)
    if not core.any():
        return None
    separation=float(np.percentile(norm[core],62))
    if separation<52:
        return None
    opaque=core&(norm>.82*separation)
    if not opaque.any():
        return None
    near=_nearest(rgb,opaque)
    axis=near-key
    scale=np.maximum(1,np.sum(axis**2,axis=2))
    t=np.sum(axis*delta,axis=2)/scale
    diff=np.linalg.norm(delta-axis*t[:,:,None],axis=2)
    edge=(depth<max(2.,.05*u))|(t<.80)
    # Opaque pigment, including fine dark ink, may be a different colour
    # than its nearest interior. Preserve orthogonal colour differences.
    alpha=np.clip(t+.62*diff/np.sqrt(scale),0,1)
    alpha[~edge]=1.
    alpha[(off>max(1.6,.016*u))|(norm<11)]=0.
    alpha=np.clip((alpha-.055)/.917,0,1)
    pigment=key+delta/np.maximum(.15,alpha[:,:,None])
    residual=diff/np.maximum(.18,alpha)
    spill=(residual<32)&(t<.86)
    pigment[spill]=near[spill]
    # A one-pixel dash of mixed key can occur inside an otherwise opaque
    # strand. Repair only the mixed area bracketed by solid paint. A real
    # opening in a curl has the backdrop colour and remains transparent.
    enclosed=cv2.morphologyEx((alpha>.95).astype("uint8"),cv2.MORPH_CLOSE,np.ones((3,3),"uint8"))
    alpha[spill&(alpha>.24)&(enclosed!=0)]=1.
    # A partially saturated key can leave its complementary colour in
    # the antialiased line. Preserve the edge lightness, using the local
    # strand chroma only where the foreground is not observable.
    shade=np.sum((pigment-near)*np.array([.24,.67,.09],np.float32),axis=2)
    pigment_error=np.max(np.abs(pigment-near-shade[:,:,None]),axis=2)
    soften=np.clip((.989-alpha)/.235,0.,1.)*np.clip((pigment_error-5.)/14.,0.,1.)
    bounded=near+np.clip(shade,-38.*alpha,18.*alpha)[:,:,None]
    pigment+=(bounded-pigment)*soften[:,:,None]
    if detail is not None:
        detail["paint"]=np.rint(np.dstack((pigment,alpha*255.))).clip(0,255).astype(np.uint8)
    rgb=np.clip(pigment,0,255)*alpha[:,:,None]
    alpha=cv2.resize(alpha,(w,h),interpolation=cv2.INTER_AREA)
    rgb=cv2.resize(rgb,(w,h),interpolation=cv2.INTER_AREA)/np.maximum(.001,alpha[:,:,None])
    return rgb,alpha


def _continuation(plate,region,known,coverage,src,unit):
    """Follow a confirmed lock around the occluder, including negative space."""
    if plate is None:
        return None
    rgb,alpha=plate
    support=distance(region)
    zone=support<.42*unit
    solid=alpha>.55
    roots=zone&known
    # Only use an editor plate registered at both ends. An independently
    # painted curl can have the right colour but sit on the wrong shoulder.
    if (roots.sum()<.014*unit**2 or solid[roots].mean()<.82
            or solid[region].mean()<.78):
        return None
    error=np.max(abs(rgb-src[:,:,:3].astype(float)),axis=2)
    for evidence in (roots,region):
        overlap=evidence&(alpha>.92)
        if (overlap.sum()<.58*evidence.sum() or np.median(error[overlap])>16
                or np.mean(error[overlap]>36.)>.24):
            return None
    # Limit the edit to the component that spans both visible ends. The
    # marker cannot see the section behind the collar or the loop at a pin.
    _,ids=cv2.connectedComponents((zone&solid).astype("uint8"))
    k=np.bincount(ids[region&solid]).argmax()
    body=ids==k
    if ((body&roots).sum()<.012*unit**2 or body[region].mean()<.73 or
            (body&~known).sum()>2.45*region.sum()):
        return None
    # Don't truncate a neighbouring long tail just because it crosses
    # the search window. The only open boundary should be at the roots.
    rim=body&(support>.38*unit)
    if np.count_nonzero(rim&(distance(known)>.04*unit))>.01*unit**2:
        return None
    # Reject unrelated pieces and keep subpixel fringe around this outline.
    use=(distance(body)<1.8)&(alpha>0.)
    alpha=alpha*use
    fade=np.clip((.42*unit-support)/max(2.,.126*unit),0,1)
    fade*=np.clip((.089*unit-distance(body))/max(.055*unit,1.5),0.,1.)
    match=np.clip((35.-error)/17.,0.,1.)*np.clip((alpha-.68)/.26,0.,1.)
    match*=coverage&~known
    # Retain actual source paint on the visible tip. Never sample the
    # occluder just because it is close to the recovered lock.
    rgb=rgb+(src[:,:,:3]-rgb)*match[:,:,None]
    return rgb,alpha,fade


def complete(src,hair,shirt,mark,clean,isolated,place,proposed,*,full_locks=None,detail=None):
    known=hair[:,:,3]>120
    unit=place["unit"]
    coverage=marker_rgba(src,mark)
    mask=_isolated(isolated,known,unit)
    accepted=[]
    result=hair.copy()
    fabric=shirt.copy()
    if mask is None:
        return result,fabric,[]
    plate=_lock_matte(isolated if full_locks is None else full_locks,mask,unit,detail)
    for region,summary in proposed:
        # Only restore the shirt under a confirmed curl. Reject an editor
        # pass that left the coloured tip or changed the surrounding folds.
        common=region&(shirt[:,:,3]>150)&(src[:,:,3]>190)
        mae=abs(shirt[:,:,:3].astype(np.int16)-clean[:,:,:3]).mean(axis=2)
        if not common.any() or np.mean(mae[common]>17.)<.45:
            continue
        solved=_recover_lock(mask,region,known,coverage,src,unit)
        if solved is None:
            continue
        shape,join,(a,b),match=solved
        # A semantic marker can bridge *over* a piece of clothing. Using
        # the unmodified source there would move a chip of collar with the
        # lock. Check the independent clean garment and the guide together.
        under=np.max(abs(clean[:,:,:3].astype(np.int16)-src[:,:,:3]),axis=2)
        mismatch=np.max(abs(isolated[:,:,:3].astype(np.int16)-src[:,:,:3]),axis=2)
        lapel=(mae<12.)&(under<29)&(shirt[:,:,3]>180)&(mismatch>40)&~known&shape
        hidden=lapel&mask
        join|=hidden
        shape&=~lapel
        restore=shape|join|region
        gap=distance(restore)
        pad=max(3.,.106*unit)
        weight=np.clip((1.55*pad-gap)/(.69*pad),0.,1.)
        ring=(gap>pad)&(gap<1.7*pad)&(shirt[:,:,3]>208)&~coverage&~known
        if not ring.any():
            continue
        rim=float(np.median(mae[ring]))
        if rim>18. or np.mean(mae[ring]>35.)>.20:
            continue
        original=shirt[:,:,:3]
        blend=np.rint(original*(1.-weight[:,:,None])+clean[:,:,:3]*weight[:,:,None])
        def soften(matte):
            blur=cv2.GaussianBlur(matte.astype("float32"),(5,5),.72)
            return np.clip((blur-.135)/.725,0.,1.)
        use=shape|join
        matte=soften(use)*src[:,:,3]/255.
        # Keep new paint out of the visible portions of the original lock.
        border=distance(~shape)
        mix=(join*np.clip(1.-border/(.043*unit),0.,1.))[:,:,None]
        source=src[:,:,:3]
        if join.any():
            paint=_join_paint(isolated,mask,join,unit)
            if paint is None:
                continue
            colour=source*(1-mix)+paint*mix
        else:
            colour=source
        matte[lapel&~mask]=0.
        continuation=_continuation(plate,region,known,coverage,src,unit)
        if continuation is not None:
            colour,matte,fade=continuation
            matte=matte*src[:,:,3]/255.
            if detail is not None:
                detail["weight"]=np.maximum(detail.get("weight",0.),fade)
        fabric[:,:,:3]=np.where((weight>0)[:,:,None],blend,fabric[:,:,:3])
        if continuation is not None:
            alpha0=(result[:,:,3]/255.)*(1.-fade)
            total=matte*fade+alpha0
            rgb=colour*(matte*fade)[:,:,None]+result[:,:,:3]*alpha0[:,:,None]
            replace=fade>0.
            result[replace,:3]=np.rint(rgb[replace]/np.maximum(1e-8,total[replace,None])).clip(0,255)
            result[replace,3]=np.rint(total[replace]*255.).clip(0,255)
        else:
            _over(result,colour,matte)
        accepted.append(dict(summary,intersection=round(float(match),3),rim=round(rim,3),
                             root=a.tolist(),tip=b.tolist(),continuation=continuation is not None,
                             recovered=int(((result[:,:,3]>127)&~shape&~known&(matte>.50)).sum())))
    return result,fabric,accepted


def _nearest(image,seed):
    if not seed.any():
        raise ValueError("Cannot carry paint from an empty plate")
    _,idx=cv2.distanceTransformWithLabels((~seed).astype("uint8"),cv2.DIST_L2,5,
                                        labelType=cv2.DIST_LABEL_PIXEL)
    colors=np.zeros((idx.max()+1,*image.shape[2:]),image.dtype)
    colors[idx[seed]]=image[seed]
    return colors[idx]


def save_pair(run,work,place,meta,newhair,newshirt,detail=None):
    save_plates(run,work,place["box"],meta,{"front hair":newhair,"topwear":newshirt},
                "shoulder_lock",detail=detail)


def _save_retouch(target,part,key,full,area,new,box,detail):
    """Record where the visible illustration no longer owns the paint.

    A later SR pass or a PSD rebuild must not sample the original sleeve
    back onto a cleaned lock. Keep edits in unrotated canvas coordinates.
    """
    stem={"front hair":"FrontHair","back hair":"BackHair"}.get(key)
    if stem is None:
        return
    old=full[area]
    changed=(np.max(abs(new.astype(np.int16)-old),axis=2)>2)&(np.maximum(new[:,:,3],old[:,:,3])>3)
    if not changed.any():
        return
    directory=target/"retouch"
    directory.mkdir(exist_ok=True)
    path=directory/(stem+".png")
    mask=np.zeros(full.shape[:2],"uint8")
    if path.is_file():
        with Image.open(path) as im:
            if im.size!=full.shape[1::-1]:
                raise ValueError("Inconsistent retouch mask registration")
            mask[:]=np.asarray(im.convert("L"))
    mask[area][changed]=255
    Image.fromarray(mask).save(path)
    part["isolated_pixels"]=int(np.count_nonzero(mask))
    if stem=="FrontHair" and detail and "weight" in detail:
        paint=detail["paint"].copy()
        weight=cv2.resize(detail["weight"],paint.shape[1::-1],interpolation=cv2.INTER_LINEAR)
        paint[:,:,3]=np.rint(paint[:,:,3]*weight).clip(0,255)
        Image.fromarray(paint).save(directory/(stem+"-detail.png"))
        part["isolated_crop"]=list(map(int,box))


def save_plates(run,work,box,meta,edits,reason,*,detail=None):
    """Publish registered colour, alpha, depth and editor metadata together."""
    from psd_tools import PSDImage
    from portrait_publish import install
    import shutil
    stage=work/"candidate"
    stage.mkdir()
    q=run/"portrait"
    target=stage/"portrait"
    shutil.copytree(q,target)
    area=np.s_[box[1]:box[3],box[0]:box[2]]
    docs=[PSDImage.open(run/key) for key in ("portrait.psd","portrait_depth.psd")]
    for key,new in edits.items():
        with Image.open(q/(key+".png")) as im:
            full=np.array(im.convert("RGBA"))
        old=full[area][:,:,3].copy()
        _save_retouch(target,meta["parts"][key],key,full,area,new,box,detail)
        full[area]=new
        with Image.open(q/(key+"_depth.png")) as im:
            depth=np.array(im.convert("L"))
        added=(old<80)&(new[:,:,3]>10)
        if added.any():
            # Newly uncovered paint must inherit this same plate's depth.
            if not (old>160).any():
                raise ValueError("Missing original depth support")
            depth[area][added]=_nearest(depth[area],old>160)[added]
        Image.fromarray(depth).save(target/(key+"_depth.png"))
        Image.fromarray(full).save(target/(key+".png"))
        x,y,w,h=cv2.boundingRect((full[:,:,3]>10).astype("uint8"))
        if key=="headwear" and not w*h and reason=="pigment_repaired":
            # A complete duplicate has no bounding box. Leave transparent
            # registered PNGs for tools that expect a fixed set of plates.
            for doc in docs:
                layers=[v for v in doc if v.name==key and v.kind=="pixel"]
                if (doc.size!=full.shape[1::-1] or len(layers)!=1 or
                        not layers[0].visible or layers[0].opacity!=255):
                    raise ValueError("Expected a single registered paint layer")
                doc.remove(layers[0])
            Image.new("L",full.shape[1::-1],0).save(target/(key+"_depth.png"))
            del meta["parts"][key]
            continue
        roi=np.s_[y:y+h,x:x+w]
        plate=Image.fromarray(full[roi])
        depth_image=Image.fromarray(depth[roi])
        depth_image.putalpha(plate.getchannel("A"))
        for doc,pixels in zip(docs,(plate,depth_image)):
            layers=[(i,v) for i,v in enumerate(doc) if v.name==key and v.kind=="pixel"]
            if (doc.size!=full.shape[1::-1] or len(layers)!=1 or
                    not layers[0][1].visible or layers[0][1].opacity!=255):
                raise ValueError("Expected a single registered paint layer")
            index,old_layer=layers[0]
            layer=doc.create_pixel_layer(pixels,name=key,left=x,top=y)
            doc.remove(layer)
            doc.remove(old_layer)
            doc.insert(index,layer)
        meta["parts"][key][reason]=True
        meta["parts"][key].update(xyxy=[x,y,x+w,y+h],
                                  pixels=int((full[:,:,3]>128).sum()))
    outputs=["portrait.psd","portrait_depth.psd"]
    for key,doc in zip(outputs,docs):
        doc.save(stage/key)
        check=PSDImage.open(stage/key)
        if [(i.name,i.bbox) for i in doc]!=[(i.name,i.bbox) for i in check]:
            raise ValueError("Layer alignment changed on save")
    (stage/"portrait.psd.json").write_text(json.dumps(meta,ensure_ascii=False),encoding="utf8")
    install(run,stage,work/"baseline",[*outputs,"portrait.psd.json","portrait"])


def _patches(work,shirt,proposed,unit):
    layer=Image.fromarray(shirt)
    bg=Image.new("RGB",layer.size,"white")
    bg.paste(layer,mask=layer.getchannel("A"))
    bg.resize((1024,1024),Image.Resampling.LANCZOS).save(work/"shirt.png")
    mask=np.zeros(shirt.shape[:2],np.uint8)
    for region,_ in proposed:
        mask[region]=255
    r=max(2,round(.20*unit))
    mask=cv2.dilate(mask,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,)*2))
    mask=cv2.GaussianBlur(mask,(11,11),2)
    Image.fromarray(mask).resize((1024,1024),Image.Resampling.LANCZOS).save(work/"recover.png")
    return [dict(source="shirt.png",reference="shirt.png",mask="recover.png",
                 prompt=CLEAN,output="fabric.png",seed=192),
            dict(source="ref.png",prompt=LOCKS,output="locks.png",seed=940)]


def restore(run,editor):
    meta=json.loads((run/"portrait.psd.json").read_text(encoding="utf8"))
    q=run/"portrait"
    with Image.open(q/"src_img.png") as im:
        place=placement(meta["parts"],im.size)
    if not place:
        return {"status":"not-overlapping"}
    work=run/"shoulder-locks"
    src,hair,shirt=[read_tile(q,key,place) for key in ("src_img","front hair","topwear")]
    def get(name):
        with Image.open(work/name) as im:
            return cv2.resize(np.asarray(im.convert("RGB")),src.shape[1::-1],interpolation=cv2.INTER_AREA)
    tasks=stage(work,src)
    with editor(0) as generate:
        generate(work,tasks)
        marker=get("marked.png")
        proposed=proposals(src,hair,shirt,marker,place)
        if not proposed:
            return dict(status="no-confirmed-overlap")
        generate(work,_patches(work,shirt,proposed,place["unit"]))
    with Image.open(work/"locks.png") as im:
        full=np.array(im.convert("RGB"))
    detail={}
    fresh,base,accepted=complete(src,hair,shirt,marker,get("fabric.png"),
                                 get("locks.png"),place,proposed,full_locks=full,detail=detail)
    review=dict(status="accepted" if accepted else "rejected",
                proposed=len(proposed),crop=place["box"],confirmed=accepted)
    (work/"review.json").write_text(json.dumps(review,indent=2),encoding="utf8")
    if accepted:
        save_pair(run,work,place,meta,fresh,base,detail)
    return review


def review(run):
    """Optional local pass. Never replace an unconfirmed shirt or lock."""
    from portrait_feedback import LocalEditor
    print("Checking shoulder locks against garment",flush=True)
    try:
        checked=restore(run,LocalEditor)
    except (RuntimeError,OSError,ValueError,KeyError,cv2.error) as exc:
        # publish.install rolls back its own changes. A corrupt or missing
        # primary PSD remains fatal to normal validation, never suppressed.
        if not all((run/f).is_file() for f in ("portrait.psd","portrait_depth.psd",
                                              "portrait.psd.json","portrait/src_img.png")):
            raise
        print("Could not verify shoulder locks:",str(exc)[:200],flush=True)
        return dict(status="unavailable",reason=type(exc).__name__)
    count=len(checked.get("confirmed",[]))
    print(f"Shoulder locks: {checked['status']} ({count})",flush=True)
    return dict(status=checked["status"],checked=checked.get("proposed",0),completed=count)
