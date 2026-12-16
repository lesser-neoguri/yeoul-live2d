"""Redraw isolated hair groups from an existing export, keeping the original run intact."""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from hair_matte import remove_flecks
import portrait_hair_plate as rear
import portrait_hair_edge as forelocks

FRONT = ("Restore this animation cel of front hair. Retain the original openings between "
         "locks. Keep the soft, detailed shaded strands and the original palette. Trace the "
         "fine existing lines to sharp delicate curved ends without redesigning the shapes, "
         "keeping the asymmetric spacing, sheen, length, placement and original flat "
         "background. Professional hand painted Japanese anime artwork, preserve all dark "
         "shadows. Only the isolated front bangs as supplied, no eyes, no face or head, "
         "no body or new elements.")
BACK = ("Restore this isolated anime back hair layer. Repaint the muddy erased patches and "
        "remaining pieces of clothing inside the hair as continuous fine silky locks, "
        "following the flow and the dark fine curved linework around them. Keep the same "
        "palette, outer silhouette, crop, position, highlights, shadows, length, pointed "
        "wispy ends and flat background. Keep the interior behind the head shaded, with "
        "continuous strands and softly painted cel shadows. Only the original back hair "
        "cutout. No face or body or clothes. Do not draw bangs, ornaments or text.")


def plates(art,rig,out,groups):
    out.mkdir(exist_ok=True,parents=True)
    info=json.loads(rig.read_text(encoding="utf8"))
    data={"source_sha256":info["source_sha256"],"groups":{}}
    for group in groups:
        stack=[]
        for layer in info["layers"]:
            name=layer["name"]
            if not name.startswith(group):
                continue
            d=layer["density"]
            path=art/(name+(".hd.png" if d>1 else ".png"))
            with Image.open(path) as frame:
                im=frame.convert("RGBA")
            x,y=layer["origin"]
            stack.append((x,y,im.width//d,im.height//d,im))
        if not stack:
            continue
        l,t=min(p[0] for p in stack),min(p[1] for p in stack)
        r,b=max(p[0]+p[2] for p in stack),max(p[1]+p[3] for p in stack)
        limit=min(1430/max(b-t,r-l),1040/math.sqrt((b-t)*(r-l)))
        scale=next(d for d in (8,4,2,1) if d<=max(1,limit))
        w,h=[max(512,math.ceil((v*scale+64)/32)*32) for v in (r-l,b-t)]
        l-=(w//scale-(r-l))//2
        t-=(h//scale-(b-t))//2
        plate=Image.new("RGBA",(w,h))
        for x,y,width,height,im in stack:
            resized=im.resize((width*scale,height*scale),Image.Resampling.LANCZOS)
            plate.alpha_composite(resized,((x-l)*scale,(y-t)*scale))
        pixels=np.array(plate)
        if remove_flecks(pixels):
            plate=Image.fromarray(pixels)
        solid=pixels[:,:,3]>127
        if not solid.any():
            continue
        layout=dict(origin=[l,t],size=[w,h],scale=scale)
        if group=="BackHair":
            body=rear.covering_layers(art,info,[l,t],scale,pixels.shape)
            covered=rear.occluded(pixels,body)
            pixels=rear.underpaint(pixels,covered)
            plate=Image.fromarray(pixels)
            layout.update(guided_edge=True,covered_px=int(covered.sum()))
            rear.guided(pixels[:,:,3],covered).save(out/(group+"-guide.png"))
            Image.fromarray(covered.astype("uint8")*255).save(out/(group+"-covered.png"))
        # Use a contrasting matte for warm and cool hair. The model may
        # slightly change it, so recover() measures it again from the border.
        r0,g0,b0=np.median(pixels[solid,:3],axis=0)
        bg=(255,240,219) if b0>r0 else (201,232,255)
        base=Image.new("RGB",plate.size,bg)
        base.paste(plate,mask=plate.getchannel("A"))
        plate.save(out/(group+"-plate.png"))
        base.save(out/(group+".png"))
        data["groups"][group]=layout
    (out/"plates.json").write_text(json.dumps(data,indent=2),encoding="utf8")
    return data

def recover(base,candidate,*,covered=None):
    """Remove the plate's flat matte; compare shape and colour before accepting."""
    original=np.array(base.convert("RGBA"))
    if candidate.size!=base.size:
        raise ValueError("Model changed canvas size")
    rgb=np.array(candidate.convert("RGB"),np.float32)
    border=np.concatenate([rgb[:8].reshape(-1,3),rgb[-8:].reshape(-1,3),
                           rgb[:,:8].reshape(-1,3),rgb[:,-8:].reshape(-1,3)])
    bg=np.median(border,axis=0)
    noise=np.percentile(np.linalg.norm(border-bg,axis=1),97)
    if noise>16:
        raise ValueError("Background no longer uniform")
    distance=np.linalg.norm(rgb-bg,axis=2)
    low=max(6.,noise+2.)
    old=original[:,:,3]>127
    alpha=np.clip((distance-low)/18.,0,1)
    # Dark outline pixels on a pale matte can be just 10% ink yet have a
    # large value difference. Estimate actual coverage from colour as well.
    pigment=np.median(rgb[old],axis=0)
    axis=bg-pigment
    axis-=axis.mean()
    if np.linalg.norm(axis)>12:
        ratio=np.einsum('ijk,k->ij',bg-rgb,axis)/(axis@axis)
        edge=cv2.distanceTransform((alpha>.18).astype(np.uint8),cv2.DIST_L2,5)
        inner=np.clip((edge-1.)/3.,0.,1.)
        alpha*=np.maximum(inner,np.clip((ratio-.16)/.70,0.,1.))
    # A narrow V opening may acquire a shadow on the temporary coloured
    # backdrop. Its RGB distance is large enough to look opaque. Estimate
    # coverage along the local matte-to-pigment axis, restricted to the
    # original transparent valleys. Opaque highlights are not candidates.
    safe=(original[:,:,3]>206)&(alpha>.88)
    cleaned=0
    if safe.any():
        dist,idx=cv2.distanceTransformWithLabels((~safe).astype("uint8"),cv2.DIST_L2,5,
                                                 labelType=cv2.DIST_LABEL_PIXEL)
        lut=np.zeros((idx.max()+1,3),np.float32)
        lut[idx[safe]]=original[safe,:3]
        local=lut[idx]-bg
        sep=np.linalg.norm(local,axis=2)
        mix=np.clip(np.sum((rgb-bg)*local,axis=2)/np.maximum(1.,sep*sep),0.,1.)
        edge=(original[:,:,3]<164)&(dist<max(6.,.016*min(old.shape)))&(sep>36.)
        # A new dark ink contour can extend into the old opening. A high
        # contrast edge still has its full optical weight.
        gap=edge&(distance<.72*sep)&(mix<.60)
        low_cover=np.clip((mix-.22)/.43,0.,1.)
        allowed=np.maximum(low_cover,original[:,:,3].astype(float)/255.*.40)
        cleaned=int(np.count_nonzero(gap&(alpha>allowed+.1)))
        alpha[gap]=np.minimum(alpha[gap],allowed[gap])
    alpha=cv2.GaussianBlur(alpha.astype(np.float32),(0,0),.52)
    count,labels,stats,_=cv2.connectedComponentsWithStats((alpha>.25).astype(np.uint8),8)
    keep=(stats[:,4]>5)&(np.bincount(labels[old],minlength=count)>0)
    keep[0]=False
    alpha*=keep[labels]
    new=alpha>.5
    both=new&old
    iou=float(both.sum()/max(1,(new|old).sum()))
    if iou<.82:
        raise ValueError(f"Shape drift, IoU {iou:.3f}")
    ref=original[:,:,:3].astype(np.float32)
    shift=np.median(ref[both],axis=0)-np.median(rgb[both],axis=0)
    if np.linalg.norm(shift)>46.:
        raise ValueError("Hair palette changed")
    # Eliminate the backdrop under the antialiased edge and extrude this
    # plate's own paint over transparent texels for bilinear texture sampling.
    rgb+=shift.clip(-14.,14.)
    solid=alpha>.83
    _,ids=cv2.distanceTransformWithLabels((~solid).astype(np.uint8),cv2.DIST_L2,5,
                                           labelType=cv2.DIST_LABEL_PIXEL)
    lut=np.zeros((ids.max()+1,3),np.float32)
    lut[ids[solid]]=rgb[solid]
    guard=lut[ids]
    # Cancel remnant background at a translucent stroke without painting
    # a uniform black outline over highlights.
    weight=np.clip((alpha-.14)/.86,0.,1.)[:,:,None]
    rgb=guard+weight*(rgb-guard)
    alpha[alpha<.055]=0.
    rgba=np.rint(np.dstack((rgb,255*alpha))).clip(0,255).astype(np.uint8)
    # Validate the raw prediction before applying the known silhouette.
    rim=0
    resolved=smoothed=wisps=0
    if covered is not None:
        if covered.shape!=old.shape:
            raise ValueError("Hair occlusion mask size changed")
        rim=rear.register_edge(original,rgba,covered,bg)
    else:
        edit=np.asarray(candidate.convert("RGB"))
        resolved=forelocks.resolve_rim(original,rgba,bg,edit)
        smoothed=forelocks.fair_edge(rgba)
        wisps=forelocks.restore_wisp_pigment(original,rgba,bg,edit)
    removed=remove_flecks(rgba)
    if resolved or smoothed:
        final=rgba[:,:,3]>127
        iou=min(iou,float((old&final).sum()/max(1,(old|final).sum())))
        if iou<.82:
            raise ValueError(f"Restored hair edge moved ({iou:.3f})")
    return Image.fromarray(rgba),dict(iou=round(iou,4),median_rgb_shift=shift.tolist(),rim_px=rim,
                                     matte_spill_px=cleaned,edge_mix_px=resolved,
                                     contour_aa_px=smoothed,wisp_colour_px=wisps,detached_px=removed)


def recover_file(folder,name,file,layer):
    covered=None
    if layer.get("guided_edge"):
        with Image.open(folder/(name+"-covered.png")) as mask:
            covered=np.array(mask.convert("L"))>127
    with Image.open(folder/(name+"-plate.png")) as base, Image.open(folder/file) as edit:
        image,stats=recover(base,edit,covered=covered)
        if name=="FrontHair":
            stats["shading"]=rear.fidelity(np.array(base.convert("RGBA")),np.array(image))
        return image,stats


def accept(folder,out,selected):
    out.mkdir(exist_ok=True,parents=True)
    meta=json.loads((folder/"plates.json").read_text(encoding="utf8"))
    groups={}
    for name,(file,seed) in selected.items():
        layer=meta["groups"][name]
        result,checks=recover_file(folder,name,file,layer)
        result.save(out/(name+".png"))
        groups[name]=dict(origin=layer["origin"],size=layer["size"],scale=layer["scale"],
                          engine="Qwen-Image-2.1-Turbo",seed=seed,**checks)
    meta["groups"]=groups
    (out/"redraw.json").write_text(json.dumps(meta,indent=2),encoding="utf8")
    return meta


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path,help="Run folder with portrait-rig and portrait-artwork")
    parser.add_argument("out",type=Path,help="New experiment folder")
    parser.add_argument("--seed",type=int,default=2033456)
    parser.add_argument("--group",choices=["both","front","back"],default="both")
    args=parser.parse_args()
    run=args.run.resolve()
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    folder=out/"input"
    prompts={"FrontHair":(FRONT,7),"BackHair":(BACK,1)}
    groups=list(prompts) if args.group=="both" else [args.group.title()+"Hair"]
    meta=plates(run/"portrait-artwork",run/"portrait-rig"/"rig.json",folder,groups)
    if not meta["groups"]:
        parser.error("No opaque layers available in the selected hair group")
    tasks=[]
    selected={}
    for name in meta["groups"]:
        prompt,offset=prompts[name]
        file=name+"-edit.png"
        seed=args.seed+offset
        tasks.append(dict(source=name+".png",output=file,prompt=prompt,seed=seed))
        if meta["groups"][name].get("guided_edge"):
            tasks[-1]["mask"]=name+"-guide.png"
        selected[name]=(file,seed)
    import portrait_repair
    portrait_repair.edit(folder,tasks,0)
    result=accept(folder,out/"approved",selected)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
