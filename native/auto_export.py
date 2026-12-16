"""Fit a Cubism runtime rig to a See-through PSD without the artist's original layers.

All distances and pivots are inferred in source canvas pixels. The generated
runtime and its texture are independent of the hand-rigged Yeoul model.
"""
import argparse
import hashlib
from itertools import product
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
from psd_tools import PSDImage

from export import Mesh, grid, points, smooth
from moc3.build import ArtMeshSpec, RigBuilder
from sidecars import EXPS, idle, turn
from portrait_depth import Scalp
from portrait_surface import FaceSurface, close_ear_root, stabilize_contour
from portrait_tails import fit_tails
import portrait_pose
import portrait_body
from portrait_skeleton import Skeleton
import portrait_motion
import hair_dynamics as hd
import portrait_detail
import portrait_fringe
from portrait_options import PortraitOptions
import portrait_stack
import portrait_trim
from portrait_expressions import FITTED

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

# Deformer zero rotates the head. The Face warp uses a local grid around its children.
WARPS = ("Face", "Crown", "Fringe", "Temple", "FrontSide", "RearSide", "BackVolume", "Nape", "FaceContour", "FaceBridge")
PARENT = {name:i for i,name in enumerate(WARPS,1)}
FACE_GRIDS = {PARENT["Face"], PARENT["FaceContour"]}
FRONT = ("Crown","Fringe","Temple","FrontSide")
# Stitch overlapping pieces by applying identical spatial weights on either
# side of a cut. Each joint has two channels, keeping the key grid 2D.
FRINGE_PARAMS = ("ParamFringeSwing","ParamFringeLift")
REAR = ("RearSide","BackVolume","Nape")
GROUPS = {"Fringe":3, "Side":3, "Rear":4}
FLOW = {(group,j): FRINGE_PARAMS if (group,j)==("Fringe",0) else
        tuple(f"Param{group}{name}{j+1}" for name in ("Swing","Lift"))
        for group,n in GROUPS.items() for j in range(n)}
FLOW_GRIDS = [(k,group,j) for group,j in FLOW
              for k in (REAR if group=="Rear" else FRONT)]
FLOW_GRIDS.extend((kind,"Trail",kind in REAR) for kind in FRONT+REAR)
FLOAT = {k:i for i,(k,_,_) in enumerate(FLOW_GRIDS,len(WARPS)+1)}
HAIR_ZONES = {"bangs":"Fringe", "temple":"Temple", "outer":"FrontSide",
              "side":"RearSide", "nape":"Nape"}
# See-through's --tblr_split may put both arms and their sleeves into
# handwear-r/handwear-l. They cover the hanging lengths of twin tails.
# The segmenter paints complete legs behind the hem. Keep the opaque
# skirt/trousers in front of the hidden thighs when they share a pose.
BODY_LAYERS = ("bottomwearBack","legwear","footwear","bottomwear","tail","wings","handwear-r","handwear-l",
               "neck","topwear","neckwear","handwear","objects")


def body_coverage(images,registration):
    """Bring body occluders to the level head for analysis only.

    The artwork and bones below the neck stay in drawing coordinates.
    A tilted or repacked head must not sample the source collar as hair.
    """
    if registration is None:
        return {}
    h,w=images["face"].shape[:2]
    # Coordinates of pixel centres, matching PIL's premultiplied head pass.
    mat=np.array(registration,dtype=np.float64,copy=True)
    mat[:,2]+=.5*mat[:,:2].sum(axis=1)-.5
    return {key:cv2.warpAffine(layer[:,:,3],mat,(w,h),flags=cv2.INTER_LINEAR)
            for key,layer in images.items()
            if key in BODY_LAYERS or key.startswith(("handwear","objects"))}


def hair_visibility(images, back, coverage=None):
    visible = np.ones(images["face"].shape[:2], np.float32)
    cover = ["headwear"]
    if back:
        cover += ["front hair", "ears-l", "ears-r", "face", "earwear", "eyewear", *BODY_LAYERS]
    for key in cover:
        if key in images:
            alpha=coverage[key] if coverage and key in coverage else images[key][:,:,3]
            visible *= 1-alpha.astype(np.float32)/255
    return visible


def visible_pigment(images,coverage=None):
    """Exclude registered foreground detail even on a similarly coloured lock."""
    clear=hair_visibility(images,False)
    visible=clear*(images["front hair"][:,:,3]<10) if "front hair" in images else clear.copy()
    for key,layer in images.items():
        if key.startswith(("earwear","eyewear","handwear","objects")):
            alpha=coverage[key] if coverage and key in coverage else layer[:,:,3]
            visible[alpha>12]=0
            clear[alpha>12]=0
    skin_zone=clear.copy()
    rear_zone=clear.copy()
    for key in ("front hair","face","ears-l","ears-r","neck","neckwear"):
        if key in images:
            alpha=coverage[key] if coverage and key in coverage else images[key][:,:,3]
            rear_zone*=1-alpha.astype(np.float32)/255
    for key,layer in images.items():
        if key.startswith(("eyelash","eyewhite","irides","eyebrow","nose","mouth","ear","eyewear")):
            clear[layer[:,:,3]>12]=0
    kernel=np.ones((3,3),np.uint8)
    def safe(mask):
        return cv2.erode((mask>.95).astype(np.float32),kernel)
    masks={"FrontHair":safe(clear),"BackHair":safe(clear*hair_visibility(images,True,coverage))}
    masks.update(FrontHairZone=safe(skin_zone),BackHairZone=rear_zone)
    # A registered ink sample must belong to the segmented feature. Damp
    # hair / eyelid boundaries before interpolating into texture space.
    for part in ("nose","mouth"):
        if part in images:
            masks[part]=safe(visible)*(images[part][:,:,3]>80)
    for key,layer in images.items():
        if key.startswith(("eyelash","eyebrow")):
            visible[layer[:,:,3]>16]=0
    for suffix in ("r","l"):
        key="irides-"+suffix
        if key in images:
            masks["irisL" if suffix=="r" else "irisR"]=safe(visible)*(images[key][:,:,3]>182)
    return masks


def register_features(images,portrait,ref):
    from portrait_optics import register_irises,register_shading
    register_shading(images,ref)
    portrait.shared_iris=register_irises(images,ref,visible_pigment(images,portrait.body_alpha))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


def bounds(rgba):
    x, y, w, h = cv2.boundingRect((rgba[:, :, 3] > 20).astype("uint8"))
    if not w or not h:
        raise ValueError("Empty layer")
    return x, y, x+w, y+h


def center(rgba):
    x, y, r, b = bounds(rgba)
    return np.array([(x+r)/2, (y+b)/2])


def crop(name, rgba):
    x, y, r, b = bounds(rgba)
    return dict(name=name, x=x, y=y, rgba=rgba[y:b, x:r].copy())


def recover_brow_pair(images,path,structure):
    """Recover a small unsplit brow, reflecting only a missing partner."""
    plate=path.with_suffix("")/"eyebrow.png"
    if (not getattr(structure,"face_ok",False) or not plate.is_file() or
            all("eyebrow-"+s in images for s in "rl")):
        return
    ink=np.asarray(Image.open(plate).convert("RGBA"))
    if ink.shape!=images["face"].shape:
        return
    h,w=ink.shape[:2]
    eyes=structure.eyes
    d=structure.distance
    axis=(eyes[1]-eyes[0])/d
    center=eyes.mean(0)
    y,x=np.where(ink[:,:,3]>12)
    u,v=np.array([axis,[-axis[1],axis[0]]])@(np.stack([x,y],axis=1)-center).T/d
    for i,side in enumerate("rl"):
        key="eyebrow-"+side
        use=(abs(u-(i-.5))<.49)&(v<-.14)&(v>-.92)
        if key in images or use.sum()<6 or np.ptp(u[use])<.12:
            continue
        a=np.zeros_like(ink)
        a[y[use],x[use]]=ink[y[use],x[use]]
        if a[:,:,3].max()>36:
            images[key]=a
    for side,other in (("l","r"),("r","l")):
        if "eyebrow-"+side in images or "eyebrow-"+other not in images:
            continue
        flip=np.eye(2)-2*np.outer(axis,axis)
        matrix=np.c_[flip,center-flip@center]
        images["eyebrow-"+side]=cv2.warpAffine(images["eyebrow-"+other],matrix,(w,h))
        print("Mirrored an occluded eyebrow in the measured eye frame:",side,flush=True)


def load_psd(path,structure=None):
    psd = PSDImage.open(path)
    images = {}
    for layer in psd:
        if layer.kind != "pixel" or not layer.visible:
            continue
        if layer.name in images:
            raise ValueError(f"Duplicate layer in source PSD: {layer.name}")
        canvas = Image.new("RGBA", psd.size)
        canvas.paste(layer.topil().convert("RGBA"), (layer.left, layer.top))
        rgba=np.asarray(canvas)
        # Optional ghost layers below the exporter's alpha cutoff cannot
        # form a mesh. Keep the required facial-layer checks below.
        if layer.name in BODY_LAYERS and rgba[:,:,3].max()<=20:
            continue
        images[layer.name] = rgba.copy()
    # Crossing forearms may survive the model but disappear during the
    # left/right PSD split. Keep the measured joined layer in front.
    sleeves=path.with_suffix("")/"handwear.png"
    if sleeves.is_file():
        raw=np.asarray(Image.open(sleeves).convert("RGBA"))
        keys=("handwear-r","handwear-l","handwear")
        actual=sum(np.count_nonzero(images[k][:,:,3]>100) for k in keys if k in images)
        expected=np.count_nonzero(raw[:,:,3]>100)
        if raw.shape==(*psd.size[::-1],4) and expected>.002*raw.shape[0]*raw.shape[1] and actual<.20*expected:
            for k in keys:
                images.pop(k,None)
            images["handwear"]=raw.copy()
            print("Recovered joined arms from unsplit layer:",expected,flush=True)
    portrait_pose.recover_wink(images,structure)
    portrait_pose.recover_sclera(images,structure)
    recover_brow_pair(images,path,structure)
    required = {"face", "mouth", "eyewhite-r", "eyewhite-l", "irides-r", "irides-l",
                "eyelash-r", "eyelash-l", "eyebrow-r", "eyebrow-l", "front hair", "back hair"}
    if required - images.keys():
        raise ValueError("Missing portrait layers: "+", ".join(sorted(required-images.keys())))
    return images


def isolate_ears(images, portrait):
    """Recover lateral ear islands when separation duplicates the whole head."""
    skin=images["face"][:,:,3]>128
    y,x=np.ogrid[:skin.shape[0],:skin.shape[1]]
    d=portrait.unit
    rim=cv2.distanceTransform(skin.astype(np.uint8),cv2.DIST_L2,5)
    for name in ("ears-r","ears-l"):
        if name not in images:
            continue
        src=images[name]
        if np.count_nonzero((src[:,:,3]>128)&skin)<.55*skin.sum():
            continue
        del images[name]
        for side,sign in (("r",-1),("l",1)):
            key="ears-"+side
            if key in images:
                continue
            outside=sign*(x-portrait.surface.x)/portrait.surface.rx
            height=(y-portrait.cy)/d
            # Require a painted island extending outside the contour. Retain
            # just enough material inside it to keep the ear root attached.
            region=(outside>.69)&(height>-.45)&(height<.83)
            seed=region&(src[:,:,3]>126)&~skin
            count,lab,stats,_=cv2.connectedComponentsWithStats(seed.astype(np.uint8))
            valid=[i for i in range(1,count) if stats[i,4]>.019*d*d and stats[i,2]>.065*d]
            if not valid:
                continue
            distance=cv2.distanceTransform((~np.isin(lab,valid)).astype(np.uint8),cv2.DIST_L2,5)
            matte=smooth((.14*d-distance)/(.075*d))*smooth((.12*d-rim)/(.06*d))
            patch=src.copy()
            patch[:,:,3]=np.rint(patch[:,:,3]*matte)
            images[key]=patch


def soften_residuals(images, portrait):
    """Suppress imprinted outlines under moving bangs, never the jaw contour."""
    x0,y0,x1,y1 = portrait.face_box
    face = images["face"][y0:y1,x0:x1]
    fringe = images["front hair"][y0:y1,x0:x1,3]
    d = portrait.unit
    y,x = np.mgrid[y0:y1,x0:x1]
    v = (y-portrait.cy-portrait.slope*(x-portrait.cx))/d
    clear = cv2.distanceTransform(np.pad((face[:,:,3]>210).astype("uint8"),1), cv2.DIST_L2,5)[1:-1,1:-1]
    # A semi-transparent imprint of the original lips can survive separation.
    # Fill just that footprint in the skin, before layering the moving mouth.
    if "mouth" in images:
        mouth = images["mouth"][y0:y1,x0:x1,3]>38
        pad = max(2,round(.034*d))
        covered = cv2.dilate(mouth.astype("uint8"),cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,(2*pad+1,2*pad+1)))>0
        if "nose" in images:
            covered &= images["nose"][y0:y1,x0:x1,3]<8
        patch = covered & (clear>2*pad) & (v>.08)
        if 0 < patch.sum() < .32*d*d:
            filled = cv2.inpaint(face[:,:,:3],patch.astype("uint8"),pad,cv2.INPAINT_NS)
            face[patch,:3] = filled[patch]
    overlap = cv2.dilate(fringe,np.ones((max(3,int(.05*d)),)*2,np.uint8))
    # Preserve the cross-hatched cheek color, softening the thin duplicate
    # wisps just below it. Blur only inside the face, excluding outer edges.
    amount = smooth((overlap.astype(float)-10)/100)*smooth((clear-.02*d)/(.06*d))
    strength = np.maximum(.84*smooth((.13-v)/.18),.92*smooth((v-.55)/.14))
    weight = (strength*amount)[:,:,None]
    source = face[:,:,:3].astype(np.float32)
    a = (face[:,:,3:4]/255.).astype(np.float32)
    sigma = .054*d
    filtered = cv2.GaussianBlur(source*a,(0,0),sigma)
    filtered /= np.maximum(.001,cv2.GaussianBlur(a,(0,0),sigma)[:,:,None])
    softened = source*(1-weight)+weight*filtered
    # Lift the old, stationary bang shadow toward the adjacent lit skin.
    # Work only in the overlap on the upper face and leave the jaw ink intact.
    exposed = (fringe<25) & (clear>.08*d) & (v<.02) & (v>-.94)
    if exposed.sum() >= .015*d*d:
        lit = np.percentile(source[exposed],68,axis=0)
        shade = smooth((lit.mean()-softened.mean(axis=2)-3)/18)
        lift = .74*shade*amount*smooth((.03-v)/.22)
        softened += lift[:,:,None]*(lit-softened)
    # Clean the static fringe shadow on the isolated skin plate. Compare
    # with nearby skin of this same portrait. Keep outer jaw ink and blush.
    near=cv2.dilate(fringe,np.ones((2*round(.10*d)+1,)*2,np.uint8))
    median=cv2.medianBlur(np.rint(softened).clip(0,255).astype(np.uint8),2*round(.14*d)+1)
    shade=smooth((median.mean(axis=2)-softened.mean(axis=2)-4)/12)
    repair=shade*smooth((near.astype(float)-64)/128)*smooth((clear-.07*d)/.12/d)
    repair*=smooth((.03-v)/.17)
    softened+=repair[:,:,None]*(median-softened)
    # Eliminate fixed marks in the skin underneath the moving lashes and
    # bangs. Reconstruct from adjacent skin within the same face only.
    masks=[layer[y0:y1,x0:x1,3] for name,layer in images.items()
           if name.startswith(("eyelash-","eyewhite-","irides-","eyebrow-","nose","mouth"))]
    if masks:
        footprint=cv2.dilate(np.maximum.reduce(masks),np.ones((3,3),np.uint8))>18
        footprint|=(near>150)&(v<.02)
        valid=(clear>.09*d)&footprint
        # Deviation from a broad, normalized skin field catches the old
        # stationary fringe edge without flattening wide cheek gradients.
        k=max(1.,.16*d)
        mean=cv2.GaussianBlur(softened*a,(0,0),k)/np.maximum(.01,cv2.GaussianBlur(a,(0,0),k)[:,:,None])
        feather=cv2.GaussianBlur(valid.astype(np.float32),(0,0),max(.9,.049*d))
        amount=smooth((feather-.018)/.71)*smooth((clear-.08*d)/(.075*d))
        softened+=amount[:,:,None]*(mean-softened)
    face[:,:,:3] = np.clip(softened,0,255).round()


def restore_clipped_ribbons(hat, back, ref):
    """Continue a cut ribbon using its local pigment and the backing plate.

    Work in the unmodified mask. A missing corner on one lobe can otherwise
    move the crop edge and prevent detection of a second, sloping ribbon.
    """
    h,w = hat.shape[:2]
    solid = hat[:,:,3] > 55
    cols = np.flatnonzero(solid.any(axis=0))
    if not len(cols):
        return
    for edge,sign in ((cols[0],-1),(cols[-1],1)):
        runs = np.flatnonzero(np.diff(np.r_[False,solid[:,edge],False])).reshape(-1,2)
        for y0,y1 in runs:
            height = y1-y0
            if not .02*h < height < .14*h or y1 > h*.55:
                continue
            x = edge+sign*np.arange(1,round(min(.21*w,5.8*height))+1)
            x = x[(x >= 0) & (x < w)]
            if len(x) < 5:
                continue
            sample=edge-sign*np.arange(max(3,round(.49*height)))
            sample=sample[(sample>=0)&(sample<w)]
            seed=hat[y0:y1,sample]
            seed=seed[seed[:,:,3]>170,:3]
            if len(seed)<max(8,height):
                continue
            top=max(0,y0-len(x))
            bottom=min(h,y1+len(x))
            old,new = back[top:bottom,x],ref[top:bottom,x]
            diff = cv2.absdiff(old[:,:,:3],new[:,:,:3]).max(axis=2)
            # Estimate light and shaded fabric separately. Growing on colour
            # difference alone can pick up a touching sleeve or a held prop.
            shade=np.quantile(seed.mean(1),[.18,.67])
            loss=np.full(diff.shape,256.,np.float32)
            for pool in (seed[seed.mean(1)<=shade[0]],seed[seed.mean(1)>=shade[1]],seed):
                color=np.median(pool,axis=0).astype(np.float32)
                error=new[:,:,:3].astype(np.float32)-color
                error-=.64*error.mean(2,keepdims=True)
                np.minimum(loss,np.max(abs(error),axis=2),out=loss)
            bits=((diff>16)&(loss<41)&(new[:,:,3]>152)&
                  ((old[:,:,3]<84)|(diff>loss+5))).astype("uint8")
            bits=cv2.morphologyEx(bits,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
            contact=bits[y0-top:y1-top,0]
            if contact.mean()<.50:
                continue
            _,labels,stats,_ = cv2.connectedComponentsWithStats(bits)
            idx = np.bincount(labels[y0-top:y1-top,0])[1:].argmax()+1
            _,sy,dx,dy,area=stats[idx]
            if (dx>=len(x) or sy==0 or sy+dy>=len(bits) or
                    area>2.5*height*max(dx,height) or dy>height+2.7*dx):
                continue
            mask=cv2.dilate((labels==idx).astype("uint8"),np.ones((3,3),np.uint8))
            mask&=(new[:,:,3]>32)&((diff>14)|(old[:,:,3]<120))&(loss<62)
            # Dilation stops at a binary pixel boundary. Decouple that search
            # radius from the coverage actually painted onto the moving pin.
            paint = portrait_trim.ribbon_paint(mask,old,new,diff,loss)
            yy,xx = np.nonzero(mask)
            hat[top+yy,x[xx]] = paint[yy,xx]
            # The crop itself has a feathered last column. Restore that
            # column only where both adjacent sides now carry the ribbon.
            seam=np.nonzero(mask[y0-top:y1-top,0]&(hat[y0:y1,edge-sign,3]>110))[0]+y0
            hat[seam,edge]=ref[seam,edge]


def recover_coverage(images, ref):
    """Recover omissions only from an aligned foreground with a transparent surround."""
    h,w = ref.shape[:2]
    if np.count_nonzero(ref[:,:,3] < 10) < .05*w*h:
        return
    alpha = np.maximum.reduce([piece[:,:,3] for piece in images.values()])
    gaps = ((alpha < 120) & (ref[:,:,3] > 160)).astype('uint8')
    _,labels,stats,_ = cv2.connectedComponentsWithStats(gaps)
    pad = max(1,round(.002*h))
    kernel = np.ones((2*pad+1,2*pad+1),np.uint8)
    if "legwear" in images and "footwear" in images:
        # Open shoes may contain no painted instep on either layer. Restore
        # source-visible skin under the straps, respecting transparent holes.
        legs,shoes=images["legwear"],images["footwear"]
        shoe=(shoes[:,:,3]>60).astype("uint8")
        if shoe.any():
            x,y,sw,sh=cv2.boundingRect(shoe)
            near=cv2.dilate(shoe,kernel)
            for i in np.unique(labels[near>0]):
                if not i:
                    continue
                left,top,width,height,area=stats[i]
                if (left<x-pad or left+width>x+sw+pad or top<y-pad or
                        top+height>y+sh+pad or area<pad*pad):
                    continue
                patch=cv2.dilate((labels==i).astype("uint8"),kernel)>0
                fill=patch & (ref[:,:,3]>legs[:,:,3]) & (shoes[:,:,3]<220)
                legs[fill]=ref[fill]
    if "topwear" in images and "bottomwear" not in images:
        # Require a broad, centered omission below the torso reaching the frame edge.
        waist = cv2.dilate((images["topwear"][:,:,3] > 50).astype('uint8'),kernel)
        for i,(left,top,width,height,area) in enumerate(stats[1:],1):
            if (top > .55*h and top+height >= h-1 and left < .5*w < left+width
                    and width > .18*w and area > .012*w*h and np.any(waist[labels == i])):
                mask = cv2.dilate((labels == i).astype('uint8'),kernel)
                piece = ref.copy()
                piece[mask == 0] = 0
                images["bottomwear"] = piece
                break
    if "headwear" in images:
        hat = images["headwear"]
        near = cv2.dilate((hat[:,:,3] > 60).astype('uint8'),kernel)
        if "back hair" in images:
            restore_clipped_ribbons(hat,images["back hair"],ref)
        for i in np.unique(labels[near > 0]):
            x,y,dx,dy,area = stats[i]
            if i and y+dy < .45*h and .00004*h*w < area < .005*h*w:
                box=np.s_[max(0,y-pad):y+dy+pad,max(0,x-pad):x+dx+pad]
                gap=labels[box]==i
                mask=cv2.dilate(gap.astype('uint8'),kernel)>0
                # A hand touching a tie is not a head accessory. Compare
                # the contact length before putting the lost edge back.
                def contact(part):
                    return np.count_nonzero((part[box][:,:,3]>128)&mask)
                target=hat
                hands=[images[k] for k in ("handwear","handwear-r","handwear-l","objects") if k in images]
                if hands:
                    hand=max(hands,key=contact)
                    if contact(hand)>1.65*max(3,contact(hat)):
                        # Leave the observation available to retrieve_prop.
                        # Copying it onto the palm would freeze a second
                        # copy of the prop when the user toggles it off.
                        if hand is not images.get("objects"):
                            continue
                        target=hand
                ink=ref[box][gap,:3]
                # Skip the key-colour fringe between separated ribbons.
                # Restore a white accessory when its adjacent fabric agrees.
                if np.median(ink.min(1))>239:
                    sample=target[box][mask&(target[box][:,:,3]>130),:3]
                    if len(sample) and np.percentile(sample.min(1),85)<200:
                        continue
                restore=mask&((alpha[box]<128)|((target[box][:,:,3]>55)&(target[box][:,:,3]<208)))
                restore&=ref[box][:,:,3]>41
                target[box][restore]=ref[box][restore]


def recover_fringe(images, ref):
    """Resolve the soft matte at a hair/skin edge against the source paint.

    Compare the source to nearby *opaque* hair and uncovered skin. Do not
    transfer a brow, lash, or accessory into the moving lock.
    """
    l,t,r,b = bounds(images["face"])
    cut = np.s_[t:b,l:r]
    hair = images["front hair"][cut]
    skin = images["face"][cut]
    src = ref[cut]
    a = hair[:,:,3].astype(np.float32)/255
    region = (a>0) & (a<1) & (skin[:,:,3]>210) & (src[:,:,3]>240)
    for key,layer in images.items():
        if key.startswith(("eyebrow","eyelash","eyewhite","irides","headwear","eyewear","wink-","handwear")):
            region &= layer[cut][:,:,3]<12
    if not region.any():
        return
    # Estimate colour on both sides of the soft edge. Source pixels
    # matching the inner hair have full coverage, unlike the broken matte
    # often left where a separate brow crosses it.
    brush = max(1.,.035*(r-l))
    solid = (a>.97).astype(np.float32)
    support = cv2.GaussianBlur(solid,(0,0),brush)
    lock = cv2.GaussianBlur(solid[:,:,None]*hair[:,:,:3],(0,0),brush)
    lock /= np.maximum(.0001,support[:,:,None])
    observed = src[:,:,:3].astype(np.float32)
    face = skin[:,:,:3].astype(np.float32)
    pigment = hair[:,:,:3].astype(np.float32)
    difference = np.linalg.norm(observed-pigment,axis=2)
    old = np.linalg.norm(observed-(a[:,:,None]*pigment+(1-a[:,:,None])*face),axis=2)
    to_hair = np.linalg.norm(observed-lock,axis=2)
    to_skin = np.linalg.norm(observed-face,axis=2)
    # Reclaim the source when compositing the extracted layers made the
    # pixel less faithful than using nearby hair. Keep good antialiasing.
    weight = region*smooth(support/.09)*smooth((old-8.)/26.)*smooth(difference/32.)
    # At pastel boundaries the two colours can be nearly identical. A tiny
    # change in either estimate must never turn faint residue into an opaque
    # checkerboard, especially after part SR. Keep the separated matte unless
    # the observed paint is independently supported by BOTH its colour and a
    # neighbouring lock. Fringe alpha often contains sparse 1/255 outliers.
    span = np.linalg.norm(lock-face,axis=2)
    agreement = smooth((to_skin-to_hair-5.)/22.)
    weight *= smooth((span-30.)/48.)*agreement*smooth((a-.09)/.30)
    bias = smooth(.5+(to_skin-to_hair)/(to_skin+to_hair+.01))
    hair[:,:,:3] = np.rint(pigment+weight[:,:,None]*(observed-pigment))
    hair[:,:,3] = np.rint(255*(a+weight*bias*(1-a)))


def unsupported_headwear(images, ref, visible):
    """Detect a fabricated headband before any reference recolouring.

    Some decompositions invent a textured headband even on the cleaned
    plate. Replacing its pigment with reference hair then leaves a second,
    ragged copy of the fringe on a rigid accessory. Demand positive evidence
    of *both* a continuous hair backing and a better registered painting.
    Separate accessory crops from the original are not tested here.
    """
    if not ("front hair" in images and "back hair" in images):
        return False
    y, x = np.nonzero(visible)
    if len(x) < max(60, .055*np.count_nonzero(images["face"][:, :, 3] > 145)):
        return False
    src = ref[y, x, :3].astype(np.int16)
    own = np.abs(images["headwear"][y, x, :3]-src).max(1)
    if (own < 25).mean() >= .13 or np.median(own) < 35:
        return False
    hair = np.full(len(x), 255, np.int16)
    for key in ("back hair", "front hair"):
        ink = images[key][y, x]
        delta = np.abs(ink[:, :3]-src).max(1)
        np.minimum(hair, delta, out=hair, where=ink[:, 3] > 135)
    if (hair < 255).mean() < .94 or (hair < 37).mean() < .60:
        return False
    best = hair.copy()
    for key, image in images.items():
        if key in ("headwear", "eyewear", "earwear", "front hair", "back hair"):
            continue
        ink = image[y, x]
        delta = np.abs(ink[:, :3]-src).max(1)
        np.minimum(best, delta, out=best, where=ink[:, 3] > 135)
    return bool((best < 37).mean() > .82 and (best+12 < own).mean() > .78
                and (own+9 < best).mean() < .095)


def discard_invented_trim(images, ref):
    """Test separated hat components against the registered illustration.

    A real ribbon and a hallucinated lace patch can share one PSD layer.
    Judge only large, textured patches with a continuous backing of actual
    hair or skin. Test alignment of the paint as well as its colour. A
    slightly shifted real ornament still carries the original pen strokes.
    """
    plate = images.get("headwear")
    if plate is None or not all(k in images for k in ("front hair", "back hair", "face")):
        return 0
    bits = (plate[:, :, 3] > 32).astype(np.uint8)
    if not bits.any():
        return 0
    # A disconnected stitch can belong to the same lace pattern. Bridge
    # only nearby marks for the component test, never in the actual paint.
    count, ids, stats, _ = cv2.connectedComponentsWithStats(
        cv2.dilate(bits, np.ones((5, 5), np.uint8)))
    limit = max(90, .008*np.count_nonzero(images["face"][:, :, 3] > 145))
    invalid = []
    for k, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if area < limit or min(w, h) < 8:
            continue
        box = np.s_[y:y+h, x:x+w]
        candidate, source = plate[box], ref[box]
        opaque = (ids[box] == k) & (candidate[:, :, 3] > 145)
        visible = opaque & (source[:, :, 3] > 120)
        if visible.sum() < max(limit, .82*opaque.sum()):
            continue
        registered = source[visible, :3].astype(np.int16)
        own = np.abs(candidate[visible, :3]-registered).max(1)
        if (own < 25).mean() > .30 or np.median(own) < 34:
            continue
        error = np.full(len(own), 255, np.int16)
        for layer in ("front hair", "back hair", "face", "ears-l", "ears-r",
                      "eyewhite-l", "eyewhite-r", "irides-l", "irides-r"):
            if layer not in images:
                continue
            ink = images[layer][box][visible]
            delta = np.abs(ink[:, :3]-registered).max(1)
            np.minimum(error, delta, out=error, where=ink[:, 3] > 135)
        if ((error < 255).mean() < .97 or (error < 37).mean() < .7 or
                (error+10 < own).mean() < .57 or (own+8 < error).mean() > .21):
            continue
        interior = cv2.erode(visible.astype(np.uint8), np.ones((3, 3), np.uint8),
                             borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
        if interior.sum() < 64:
            continue
        def detail(p):
            v = p[:, :, :3].mean(2, dtype=np.float32)
            return v-cv2.GaussianBlur(v, (7, 7), 1.1)
        strokes = detail(candidate)[interior]
        strokes -= strokes.mean()
        if strokes.std() < 2.2:
            continue
        good = False
        lines = np.pad(detail(source), 1, mode="edge")
        for dy in range(3):
            for dx in range(3):
                same = lines[dy:dy+h, dx:dx+w][interior]
                same -= same.mean()
                if np.dot(strokes, same) > .17*np.linalg.norm(strokes)*np.linalg.norm(same):
                    good = True
                    break
            if good:
                break
        if not good:
            invalid.append(k)
    if invalid:
        gone = np.isin(ids, invalid)
        # Remove the faint fringe of the rejected patch with it. Avoid
        # touching other ornaments even where their bounds overlap.
        halo = cv2.dilate(gone.astype(np.uint8), np.ones((5, 5), np.uint8))
        keep = plate.copy()
        keep[gone | ((halo > 0) & (ids == 0))] = 0
        if (keep[:, :, 3] > 32).any():
            images["headwear"] = keep
        else:
            images.pop("headwear")
    return len(invalid)


def reject_false_veil(images,ref):
    """Drop a hidden head backing mislabelled as a foreground accessory.

    A real hat may cover an eye. Require evidence of a large *inconsistent*
    surface over multiple painted features, including both eyes or the mouth.
    """
    rejected=[]
    lost = discard_invented_trim(images, ref)
    if lost:
        rejected.append("headwear" if "headwear" not in images else "headwear-components")
        print("Discarding unsupported trim components:", lost, flush=True)
    for key in ("headwear","eyewear","earwear"):
        if key not in images:
            continue
        layer=images[key]
        visible=(layer[:,:,3]>145)&(ref[:,:,3]>120)
        if key=="headwear" and unsupported_headwear(images, ref, visible):
            images.pop(key)
            rejected.append(key)
            print("Discarding unsupported headwear over registered hair", flush=True)
            continue
        if key=="earwear" and visible.sum()>=25 and "back hair" in images:
            # A synthesized pendant can cover a continuous painted lock.
            # Require both a conflicting colour and a better supported backing.
            hair=images["back hair"]
            ink=layer[visible,:3].astype(np.int16)
            original=ref[visible,:3].astype(np.int16)
            mismatch=np.abs(ink-original).max(1)
            backing=np.abs(hair[visible,:3]-original).max(1)
            tint=ink-ink.mean(1,keepdims=True)
            source_tint=original-original.mean(1,keepdims=True)
            unseen=np.abs(tint-source_tint).max(1)>20
            if ((hair[visible,3]>135).mean()>.9 and (mismatch<28).mean()<.16
                    and np.median(backing)+14<np.median(mismatch) and unseen.mean()>.45):
                images.pop(key)
                rejected.append(key)
                continue
        face=(images["face"][:,:,3]>145)&(ref[:,:,3]>120)
        overlap=visible & face
        if overlap.sum()<.35*face.sum() or not overlap.any():
            continue
        difference=cv2.absdiff(layer[:,:,:3],ref[:,:,:3]).max(axis=2)
        mismatch=overlap & (difference>48)
        covered=0
        for feature in ("irides-l","irides-r","mouth"):
            alpha=images[feature][:,:,3]>125
            if (mismatch&alpha).sum()>.5*max(1,alpha.sum()):
                covered+=1
        # A complete back-of-head fill is sometimes tagged as a hat. Eye
        # openings in that fill can defeat the feature vote above. Require
        # positive evidence that other registered parts explain the painting.
        backing=False
        if (key=="headwear" and overlap.sum()>.70*face.sum() and
                mismatch.sum()>.35*overlap.sum() and "front hair" in images):
            source=ref[visible,:3].astype(np.int16)
            best=np.full(len(source),255,np.int16)
            for name,other in images.items():
                if name in ("headwear","eyewear","earwear"):
                    continue
                paint=other[visible]
                err=np.abs(paint[:,:3]-source).max(axis=1)
                best=np.minimum(best,np.where(paint[:,3]>125,err,255))
            own=difference[visible].astype(np.int16)
            backing=(best<26).mean()>.70 and ((own+9<best)&(own<40)).mean()<.13
        if backing or (covered>=2 and (mismatch.sum()>.45*overlap.sum() or overlap.sum()>.85*face.sum())):
            images.pop(key)
            rejected.append(key)
            print("Discarding inconsistent facial overlay:",key,flush=True)
    return rejected


def clear_fringe_on_nose(images,ref):
    """A lock copied onto a nose patch must not move with the nose."""
    if "nose" not in images or "front hair" not in images:
        return
    nose=images["nose"]
    skin=images["face"]
    hair=images["front hair"]
    under=(nose[:,:,3]>0)&(skin[:,:,3]>205)&(hair[:,:,3]>64)&(ref[:,:,3]>205)
    if not under.any():
        return
    painted=nose[under,:3].astype(np.int16)
    source=ref[under,:3].astype(np.int16)
    face=skin[under,:3].astype(np.int16)
    # Only remove copied source paint that disagrees with the skin under a
    # confident lock. Preserve marks inferred independently under the lock.
    delta=np.abs(painted-face).max(axis=1)
    copied=np.abs(painted-source).max(axis=1)
    bad=under.copy()
    bad[under]=(delta>18)&(copied<np.minimum(delta*.7,16))
    if not bad.any():
        return
    edge=cv2.dilate(bad.astype(np.uint8),np.ones((3,3),np.uint8))
    trim=(edge>0)&(hair[:,:,3]>22)
    trim[under]&=copied<16
    nose[trim,3]=0
    if nose[:,:,3].max()<=20:
        del images["nose"]


def rear_tail(images,path):
    """Only change draw order when the reference confirms the occlusion."""
    ref=path.with_suffix("")/"src_img.png"
    if "tail" not in images or not ref.is_file():
        return False
    a=images["tail"]
    src=np.asarray(Image.open(ref).convert("RGBA"))
    if a.shape!=src.shape:
        return False
    diff=cv2.absdiff(a[:,:,:3],src[:,:,:3]).max(axis=2).astype(np.int16)
    votes=0
    for name in ("legwear","bottomwear","footwear"):
        if name in images:
            other=images[name]
            mask=(a[:,:,3]>150)&(other[:,:,3]>150)&(src[:,:,3]>190)
            delta=cv2.absdiff(other[:,:,:3],src[:,:,:3]).max(axis=2).astype(np.int16)
            votes+=int((mask&(delta+18<diff)).sum())-int((mask&(diff+18<delta)).sum())
    return votes>max(32,.01*(a[:,:,3]>150).sum())


def waistband_overlap(back,overlap,diff,delta):
    """Resolve a narrow, source-visible waistband independently of long trousers.

    A long coat may cover the entire lower body in the filled PSD. A belt
    cannot win a majority over both trouser legs. Require a coherent run at
    the upper edge of the lower garment, with source agreement on that run.
    """
    opaque=back[:,:,3]>175
    y,x=np.nonzero(opaque)
    if len(y)<50:
        return None
    width=np.percentile(x,95)-np.percentile(x,5)
    top=int(np.percentile(y,.5))
    if width<12 or top<.12*len(back):
        return None
    leading=opaque.argmax(0)
    row=np.arange(len(back))[:,None]
    band=(row<top+.36*width)&(row-leading<.25*width)&overlap&opaque
    votes=band&(diff>delta+32)&(delta<55)
    if votes.sum()<max(30,.28*band.sum()):
        return None
    k=max(3,round(width*.032)|1)
    joined=cv2.morphologyEx(votes.astype("uint8"),cv2.MORPH_CLOSE,
                            np.ones((k,k),np.uint8))
    _,labels,stats,_=cv2.connectedComponentsWithStats(joined)
    ids=1+np.flatnonzero((stats[1:,cv2.CC_STAT_WIDTH]>.38*width)&
                        (stats[1:,cv2.CC_STAT_AREA]>.035*width**2))
    if not len(ids):
        return None
    near=cv2.dilate(np.isin(labels,ids).astype("uint8"),np.ones((k,k),np.uint8))>0
    trim=near&band&(diff>delta+7)
    closed=cv2.morphologyEx(trim.astype("uint8"),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    return trim|((closed>0)&band&(diff+10>delta))


def reconcile_overlap(images,ref,depth=None):
    """Use source agreement to keep hidden fills behind visible parts."""
    from portrait_occlusion import ownership,settle,ornament_trim,chroma_crossing,sleeve_crossing
    original=images["topwear"][:,:,3].copy() if "topwear" in images else None
    def error(a):
        return cv2.absdiff(a[:,:,:3],ref[:,:,:3]).max(axis=2).astype(np.int16)
    for k,under in (("topwear",("bottomwear","legwear","handwear-r","handwear-l")),
                    ("headwear",("front hair",))):
        if k not in images:
            continue
        a=images[k]
        diff=error(a)
        for other in under:
            if other not in images:
                continue
            back=images[other]
            overlap=(a[:,:,3]>75)&(ref[:,:,3]>185)&(back[:,:,3]>150)
            if overlap.sum()<50:
                continue
            delta=error(back)
            wins=overlap&(delta+18<diff)&(delta<45)
            if other=="legwear" and "bottomwear" in images:
                # Only restore visible legs below a coat where the skirt
                # does not already explain the source pixel.
                skirt=images["bottomwear"]
                hidden=(skirt[:,:,3]>120)&(error(skirt)<diff)
                wins&=~hidden
                overlap&=~hidden
            loss=diff
            if other=="legwear" and wins.sum()<.40*overlap.sum():
                alternate=chroma_crossing(a,back,ref,overlap)
                if alternate is not None:
                    loss,delta,wins=alternate
            if wins.sum()<max(25,.4*overlap.sum()):
                trim=waistband_overlap(back,overlap,diff,delta) if other=="bottomwear" else None
                if trim is None:
                    continue
                # A hand across the waistband can be closer than either
                # garment. Keep its painted pixels on its own arm.
                near=cv2.dilate(trim.astype("uint8"),np.ones((9,9),np.uint8))>0
                for arm in ("handwear","handwear-r","handwear-l"):
                    if arm in images:
                        hand=images[arm]
                        trim|=near&(hand[:,:,3]>190)&(error(hand)+8<diff)&(ref[:,:,3]>190)
            elif k=="headwear":
                # Keep the visible headband, not its solid backing over
                # bangs, eyes and forehead. Preserve genuinely painted hats.
                if wins.sum()<.34*(a[:,:,3]>150).sum():
                    continue
                trim=ornament_trim(images,ref,diff)
                # A legitimate fragment may be the only painted surface
                # in this area. Restore the original ink at those gaps.
                restore=(a[:,:,3]>65)&(ref[:,:,3]>135)&(diff>43)&~trim
                a[restore,:3]=ref[restore,:3]
                if not (a[~trim,3]>30).any():
                    images.pop(k)
                    break
            else:
                trim=ownership(a,back,overlap,loss,delta,wins)
                if other.startswith("handwear"):
                    trim=sleeve_crossing(trim,a,back,wins)
            if k=="headwear" or (a[~trim,3]>30).sum()>24:
                if k=="topwear" and depth is not None:
                    # Retain the uncut silhouettes for the displacement margin.
                    # They are in body coordinates even on a tilted portrait.
                    depth[other]=(trim&(a[:,:,3]>0),overlap&(loss+12<delta)&(loss<54))
                a[trim,3]=0
                print("Registered overlap:",k,other,int(trim.sum()),flush=True)
    if original is not None:
        back=settle(original,images["topwear"][:,:,3])
        images["topwear"][back,3]=0
        return back


def separate_hidden_drape(images,ref):
    """Split rear cloth when the source clearly puts the leg in front."""
    if not {"bottomwear","legwear"} <= images.keys():
        return 0
    cloth,leg=images["bottomwear"],images["legwear"]
    clear=(leg[:,:,3]>218)&(cloth[:,:,3]>35)&(ref[:,:,3]>220)
    if not clear.any():
        return 0
    def error(layer):
        return cv2.absdiff(layer[:,:,:3],ref[:,:,:3]).max(axis=2)
    dl,dc=error(leg),error(cloth)
    vote=clear&(dl<35)&(dc>dl.astype(int)+50)
    n,labels,stats,_=cv2.connectedComponentsWithStats(vote.astype("uint8"))
    minimum=max(36,int(np.count_nonzero(cloth[:,:,3]>150)*.018))
    ids=1+np.flatnonzero(stats[1:,cv2.CC_STAT_AREA]>=minimum)
    if not len(ids):
        return 0
    rear=np.isin(labels,ids)
    # Propagate into lower contrast regions of the same overlap (e.g.
    # stockings in shadow). Do not cut through a visible printed pattern.
    consistent=(leg[:,:,3]>136)&(cloth[:,:,3]>20)&(ref[:,:,3]>145)&(dl<32)&(dc>dl.astype(int)+10)
    _,region=cv2.connectedComponents((consistent|rear).astype("uint8"))
    rear|=np.isin(region,np.unique(region[rear]))
    margin=max(2,round(.018*ref.shape[0]))
    border=cv2.dilate(rear.astype("uint8"),np.ones((2*margin+1,)*2,np.uint8))>0
    rear|=border&(leg[:,:,3]>55)&(dc>dl.astype(int)+10)
    # Large unobserved panels can be an almost uniform, unrelated colour.
    # Sample the visible garment for their lining, keeping original shading.
    samples=cloth[(cloth[:,:,3]>225)&(dc<24)&(ref[:,:,3]>230),:3]
    if len(samples)>minimum:
        pigment=np.median(cloth[rear,:3],axis=0)
        consistent=(abs(samples-pigment)<24).all(axis=1)
        if consistent.mean()<.015:
            flat=border&(np.abs(cloth[:,:,:3]-pigment).max(axis=2)<24)&(dc>24)
            rear|=flat
            cloth[flat,:3]=np.clip(cloth[flat,:3]-pigment+np.median(samples,axis=0),0,255)
    # Lace and straps can match the lining colour between confident votes.
    # Let the leg occlude those islands and keep enough continuous lining
    # behind the moving edge. Keep intact slits and printed panels unchanged.
    ink=rear & (cloth[:,:,3]>80)
    radius=max(3,round(.011*len(rear))|1)
    joined=cv2.morphologyEx(ink.astype("uint8"),cv2.MORPH_CLOSE,
                            np.ones((radius,radius),np.uint8))>0
    cover=rear
    if ink.any() and joined.sum()>1.20*ink.sum():
        near=cv2.dilate(joined.astype("uint8"),np.ones((2*radius+1,)*2,np.uint8))>0
        lining=np.median(cloth[ink,:3],axis=0)
        same=np.abs(cloth[:,:,:3]-lining).max(axis=2)<18
        rear|=(joined | (near & same)) & (leg[:,:,3]>55) & (cloth[:,:,3]>0)
        cover=cv2.dilate(rear.astype("uint8"),np.ones((4*margin+1,)*2,np.uint8))>0
    if not (cloth[~rear,3]>20).any():
        images["bottomwearBack"]=images.pop("bottomwear")
    else:
        back=cloth.copy()
        back[~cover]=0
        cloth[rear]=0
        images["bottomwearBack"]=back
    return int(rear.sum())


def recover_overhead(images,ref):
    """Recover disconnected head ornaments missed by the PSD segmenter."""
    y,x=np.nonzero(images["face"][:,:,3]>125)
    if len(x)<60:
        return 0
    width=float(np.ptp(x))
    cx=float(np.median(x))
    if width<20 or y.min()<.55*width:
        return 0
    limit=int(y.min())
    union=np.maximum.reduce([v[:limit,:,3] for v in images.values()])
    missing=(ref[:limit,:,3]>45)&(union<40)
    count,labels,stats,centers=cv2.connectedComponentsWithStats(missing.astype("uint8"))
    pick=[]
    for i in range(1,count):
        l,t,w,h,area=stats[i]
        if not (0<l and t>0 and l+w<ref.shape[1] and t+h<limit):
            continue
        if not (.33*width<w<2.85*width and .16*width<h<1.48*width
                and area>.042*width**2 and abs(centers[i,0]-cx)<.71*width):
            continue
        if limit-t-h>1.12*width:
            continue
        pick.append(i)
    if not pick:
        return 0
    region=cv2.dilate(np.isin(labels,pick).astype("uint8"),np.ones((3,3),np.uint8))
    mask=(region>0)&(union<40)&(ref[:limit,:,3]>3)
    if "headwear" not in images:
        images["headwear"]=np.zeros_like(ref)
    else:
        images["headwear"]=images["headwear"].copy()
    images["headwear"][:limit][mask]=ref[:limit][mask]
    return int(mask.sum())


def refine_art(images, path, *, depth=None, sleeve_check=False):
    """Restore only fully visible textures. Keep inpainted pixels under occluders."""
    ref_path = path.with_suffix("") / "src_img.png"
    if not ref_path.exists():
        return
    ref = np.asarray(Image.open(ref_path).convert("RGBA"))
    if ref.shape != images["face"].shape:
        return
    if sleeve_check and depth is not None:
        import portrait_sleeves
        depth["sleeve_source"]=portrait_sleeves.capture(ref,images)
    rejected=reject_false_veil(images,ref)
    from portrait_straps import fill_straps
    straps=fill_straps(images,ref,depth)
    if straps:
        print("Restored hollow strap pixels:",straps,flush=True)
    recover_coverage(images,ref)
    rear=reconcile_overlap(images,ref,depth)
    if depth is not None and rear is not None:
        depth["coat_rear"]=rear
        if any(key.startswith("handwear") for key in depth):
            from portrait_occlusion import seam_reference
            depth["seam_reference"]=seam_reference(ref,images)
    overhead=recover_overhead(images,ref)
    if overhead:
        print("Restored overhead ornament pixels:",overhead,flush=True)
    hidden=separate_hidden_drape(images,ref)
    if hidden:
        print("Reordered rear drape pixels:",hidden,flush=True)
    from portrait_hem import reclaim_flare, continue_short_lining
    lining = continue_short_lining(images)
    if lining:
        print("Continued short skirt lining:",lining,flush=True)
    flare = reclaim_flare(images,ref)
    if flare:
        print("Reassigned duplicate skirt layers:",flare,flush=True)
    if depth is not None:
        from portrait_occlusion import join_trousers
        from portrait_hem import arm_depth_votes
        depth["arm_votes"]=arm_depth_votes(images,ref)
        depth["fitted_end"]=join_trousers(images,ref)
    restored=portrait_motion.reclaim_trim(images,ref)
    if restored:
        print(f"Recovered {restored} detached clothing details from the rear mask",flush=True)
    strands = portrait_motion.restore_shoulder_locks(images,ref)
    if strands:
        print("Recovered front locks over the shoulder:",strands,flush=True)
    clear_fringe_on_nose(images,ref)
    recover_fringe(images,ref)
    # A fractional cut can contain bright skin mixed with the lip line.
    # Restore the observed ink before rotating or extracting expression art.
    mouth = images["mouth"]
    edge = (mouth[:,:,3]>0) & (ref[:,:,3]>245) & (images["face"][:,:,3]>220)
    edge &= images["front hair"][:,:,3]<10
    mouth[edge,:3] = ref[edge,:3]
    from portrait_integrity import trim_neck_residue, release_collar_tip
    protected = np.zeros(ref.shape[:2], bool)
    released = release_collar_tip(images, ref, protected=protected)
    if released:
        print(f"Released {released} collar pixels from a moving forelock", flush=True)
    occluded = np.zeros(ref.shape[:2], np.uint8)
    for name in ("headwear", "front hair", "ears-l", "ears-r", "handwear", "neckwear",
                 "topwear", "handwear-r", "handwear-l"):
        if name not in images:
            continue
        a = images[name]
        if name in ("ears-l","ears-r","front hair"):
            # Preserve the separated plate under locks. Never repaint the ear
            # with the hair lying on top of it, even for very pale palettes.
            occluded = np.maximum(occluded, a[:, :, 3])
            continue
        valid = (a[:, :, 3] > 232) & (ref[:, :, 3] > 230) & (occluded < 12)
        # Large color differences usually indicate a boundary hallucination.
        diff = cv2.absdiff(a[:, :, :3], ref[:, :, :3]).max(axis=2)
        if name == "topwear":
            valid &= ~protected
        if name=="topwear" and "back hair" in images:
            # Do not stamp a second lock or a sleeve onto the moving collar.
            # Keep the separated cloth where another layer better explains
            # the observed colour and the original line crosses the neckline.
            for other in ("back hair","handwear-l","handwear-r","handwear"):
                if other not in images:
                    continue
                ink=images[other]
                error=cv2.absdiff(ink[:,:,:3],ref[:,:,:3]).max(axis=2)
                covered=(ink[:,:,3]>128)&(error.astype(np.int16)+7<diff)
                valid&=cv2.dilate(covered.astype(np.uint8),np.ones((3,3),np.uint8))==0
        weight = cv2.GaussianBlur((valid*(diff < 55)).astype("float32"), (5,5), 1)
        weight = (weight * valid * .86)[:, :, None]
        a[:, :, :3] = np.rint(a[:, :, :3]*(1-weight)+ref[:, :, :3]*weight)
        occluded = np.maximum(occluded, a[:, :, 3])
    if "neck" in images and "topwear" in images:
        # These two pieces use the same torso motion. The depth map may
        # otherwise close the collar with fabric across the front of the neck.
        neck,cloth = images["neck"], images["topwear"]
        seam = (neck[:,:,3] > 8) & (cloth[:,:,3] > 8) & (ref[:,:,3] > 230)
        seam &= images["front hair"][:,:,3] < 8
        seam &= images["face"][:,:,3] < 8
        # Back hair does not occlude the neck. Its faint tips must not leave
        # isolated fabric-colored dots just above the collar.
        # Preserve the painted U-shaped collar edge at subpixel coverage.
        seam &= ~protected
        cloth[seam,:3] = ref[seam,:3]
        trim_neck_residue(images,ref)
        # A high collar can extend behind the chin. Its hidden center has no
        # visible source pixels to restore, so reveal the painted neck there.
        # Feather past the jaw outline so it moves with the face only.
        face = images["face"][:,:,3]
        overlap = (neck[:,:,3] > 240) & (cloth[:,:,3] > 0)
        if np.any(overlap & (face > 8)):
            x0, _, x1, _ = bounds(images["face"])
            pad = max(2, round(.009*(x1-x0)))
            distance = cv2.distanceTransform((face <= 8).astype("uint8"), cv2.DIST_L2, 5)
            fade = smooth((distance[overlap]-pad)/(2*pad))
            cloth[overlap,3] = np.rint(cloth[overlap,3]*fade)
        meta=path.with_suffix(".psd.json")
        if meta.is_file():
            inventory=json.loads(meta.read_text(encoding="utf8")).get("parts",{})
            # Only a missing shirt rebuilt from the flat source needs
            # trim synthesis. Removing a stray curl preserves the neckline.
            if inventory.get("topwear",{}).get("recovered_from")=="src_img.png":
                from portrait_clothing import complete_collar
                complete_collar(images,ref)
    return rejected


class Portrait:
    def __init__(self, layers, registration=None):
        self.registration = registration
        self.body_alpha = body_coverage(layers,registration)
        self.body_frame = self
        self.h, self.w = layers["face"].shape[:2]
        self.face_box = bounds(layers["face"])
        left, right = [center(layers["eyewhite-"+s]) for s in ("r", "l")]
        self.cx, self.cy = (left+right)*.5
        self.unit = float(np.linalg.norm(right-left))
        if self.unit < 16 or left[0] >= right[0]:
            raise ValueError("Expected a forward-facing portrait with two separated eyes")
        self.slope = np.clip((right[1]-left[1])/self.unit, -.25, .25)
        self.mx, self.my = center(layers["mouth"])
        self.chin = self.face_box[3]
        self.px = center(layers["neck"])[0] if "neck" in layers else self.cx
        self.py = self.chin - .14*self.unit
        # Measure how much of the visible cheek-side volume was actually
        # painted on the rear sheet. A bob can put most of it there.
        x0,_,x1,_ = self.face_box
        y0 = max(0, round(self.cy-.24*self.unit))
        band = np.abs(np.arange(self.w)-self.cx) > .38*(x1-x0)
        def area(key):
            alpha = layers[key][y0:self.chin,:,3]
            visible = hair_visibility(layers, key=="back hair",self.body_alpha)[y0:self.chin]
            return float((alpha*visible)[:,band].sum())
        back = area("back hair")
        self.rear_share = back / max(1., back+area("front hair"))
        self.wrap = float(smooth((self.rear_share-.14)/.59))
        # Where a long side lock barely overlaps a cheek, yaw can expose
        # the background between the two. Measure each attachment separately.
        self.temple_fit = []
        y1 = round(self.cy+.15*self.unit)
        for side in (-1,1):
            cols = (np.arange(self.w)-self.cx)*side > .65*self.unit
            wall = layers["front hair"][round(self.cy):y1,cols,3] > 127
            skin = layers["face"][round(self.cy):y1,cols,3] > 127
            width = np.median(wall.sum(axis=1))/self.unit
            overlap = np.median((wall & skin).sum(axis=1))/self.unit
            self.temple_fit.append(smooth(width/.23)*(1-smooth(overlap/.12)))
        # Fit the bend to the lower edge of the painted bangs. A short
        # fringe gets a smaller swing and starts bending higher up.
        strip = layers["front hair"][:,max(0,round(self.cx-.66*self.unit)):
                                     round(self.cx+.66*self.unit),3]
        row,col = np.nonzero(strip>127)
        tip = np.full(strip.shape[1],-1)
        np.maximum.at(tip,col,row)
        visible = tip[tip>=0]
        reach = (np.percentile(visible,80)-self.cy)/self.unit if len(visible) else -.4
        self.fringe_level = float(np.clip(reach,-.47,.04))
        self.fringe_span = float(np.clip((self.cy-self.face_box[1])/self.unit,.86,1.65))
        # Ignore thin flyaways when measuring the top of the central hair mass.
        half = .30*self.unit
        band = layers["front hair"][:, max(0,round(self.cx-half)):round(self.cx+half),3]
        rows = np.flatnonzero((band>127).mean(axis=1) > .60)
        top = rows[0] if len(rows) else self.face_box[1]-.35*self.unit
        self.dome_height = float(np.clip((self.cy-top)/self.unit,1.1,2.45))
        self.dome_rise = float(np.clip(self.dome_height-self.fringe_span,.28,.85))
        self.surface = FaceSurface(self, layers)
        self.lock_roots = []
        self.tails = fit_tails(self,layers)
        self.scalp = self.tails or Scalp.fit(self,layers)

    def fringe_weight(self,u,v):
        end = self.fringe_level
        start = min(-.76,-self.fringe_span+.12)
        return (smooth((v-start)/(end-start)) * (1-smooth((v-.04)/.65))
                * (1-smooth((np.abs(u)-.31)/.84)))

    def float_grid(self,x,y,group,j,swing,lift):
        """Integrate joint angles along the lock, in the head's local space."""
        d = self.unit
        u = (x-self.cx)/d
        v = (y-self.cy)/d-self.slope*u
        r = np.abs(u)
        h = v+self.dome_height
        side = smooth((r-.35)/.83)
        if group=="Fringe":
            reach = self.dome_height+self.fringe_level
            phase = h/reach
            weight = (1-side)*(1-smooth((v-.04)/.62))
            # Integrate relative joint angles. The second and last links
            # have less free length, but should still drive the fringe tips.
            length_gain=.89+.21*smooth((reach-.91)/1.18)
            width=(.185+.046*self.fringe_level)*length_gain*(1.,1.42,2.17)[j]
            height=.092*length_gain*(1.,1.16,1.41)[j]
        elif group=="Side":
            # The hanging temple hair continues below the bangs. Let it
            # swing on the longer chain as it rounds the cheek.
            phase = (h+.18*r)/(self.dome_height+.86)
            weight = side+(1-side)*smooth((v+.07)/.68)
            width, height = .145, .092
        else:
            phase = (h+.15*r)/(self.dome_height+1.10)
            weight = .64+.36*side
            width, height = .165, .104
        # Angle of a parent rotates all subsequent lengths; later links
        # contribute only below their joint. The crown stays on the head.
        pivot = j/GROUPS[group]
        length = np.clip((phase-pivot)/(1-pivot),0,1.18)
        lever = weight*length*smooth((h+.17*r-.07)/.62)*(1-pivot)
        # The hair wrapping the skull travels with the head. Reserve the
        # longer spring response for the hanging lengths below the temples.
        if group == "Rear":
            if self.tails:
                # Keep the tie stationary through a swing. Longer hanging
                # lengths trace a wider arc and shorten as they lift.
                lever *= 1.42*smooth((v+1.13)/2.15)
            else:
                lever *= .08 + .70*smooth((v+.63)/1.62)
        elif group == "Side":
            lever *= .24 + .58*smooth((v+.75)/1.42)
        else:
            lever *= .10 + .88*smooth((phase-.26)/.72)
        dx = lever*(width*swing + .033*lift*np.clip(u,-1,1))
        dy = lever*(height*lift-.018*swing*swing-.018*u*swing)+self.slope*dx
        if group=="Fringe" and j==0 and getattr(self,"curtains",None):
            sx,sy=portrait_fringe.sweep(self,x,y,swing=swing)
            dx+=sx
            dy+=sy
        return points((x+d*dx)/self.w,(y+d*dy)/self.h)

    def shoulder(self, x, y, body, roll, breath, rise=0., cloth=0., sway=0.,shift=0.,pitch=0.):
        dx,dy=self.stance.offset(x,y,body,roll,rise,breath,cloth,sway,shift,pitch)
        return points((x+dx-self.w/2)/self.w, (self.h/2-y-dy)/self.w)

    def lock_grid(self,lock,x,y,a,b):
        """Pose a whole family of branches around its own painted root."""
        rx,ry = lock["root"]
        tx,ty = lock["tip"]
        vx,vy = tx-rx,ty-ry
        length = np.hypot(vx,vy)
        t = ((x-rx)*vx+(y-ry)*vy)/(length*length)
        if "guide" in lock:
            guide=np.asarray(lock["guide"])
            distance=(x[...,None]-guide[:,0])**2+(y[...,None]-guide[:,1])**2
            weights=(1+distance/(.15*length)**2)**-3
            arc=(weights@np.linspace(0.,1.,len(guide)))/weights.sum(axis=-1)
            near=smooth((.37-np.sqrt(distance.min(axis=-1))/length)/.26)
            t+=near*(arc-t)
        # Round the middle of a lock independently of its end. A turning
        # cheek foreshortens the far edge. The root stays under its cap.
        attached = smooth((t-.10)/.83)
        mid = smooth((t-.05)/.44)*(1-smooth((t-.49)/.51))
        reach = min(length*.063,self.unit*.057)*lock["sway"]
        lateral = np.clip((tx-self.cx)/self.unit,-1,1)
        rear = lock["region"] in REAR
        reach *= .58 if rear else .82
        z = -.58 if rear else .74
        arc = z*mid + (.19 if rear else -.22)*attached
        dx = reach*(a*arc - .37*lateral*attached*a*a - .28*b*lateral*mid)
        dy = reach*(-.75*b*arc + .36*a*lateral*attached)
        # Relative depth of a family is measured from the common cap.
        # Ease it out of the root and limit strain on very short wisps.
        offset=lock.get("offset",0.)*min(self.unit,.40*length)*attached
        turn=self.surface.rotation(a,b)
        dx+=turn[0,2]*offset
        dy+=turn[1,2]*offset
        free=portrait_motion.free_hair(self,x,y)
        return points((x+free*dx)/self.w,(y+free*dy)/self.h)

    def local(self, x, y):
        if self.registration is not None:
            coord = points(x-self.px, y-self.py) @ self.to_canvas[:,:2].T
            return coord * np.array([1., -1.])/self.w
        return points((x-self.px)/self.w, (self.py-y)/self.w)

    def head_carry(self, a, b):
        """Eye-level skull displacement, before the common neck rotation."""
        return self.surface.carry(a, b)

    def project(self, kind, x, y, a, b):
        d = self.unit
        u = (x-self.cx)/d
        v = (y-self.cy)/d - self.slope*u
        if kind in FRONT:
            u = hd.lock_bearing(self, u, v)
        tx,ty=portrait_body.head_support(self,a,b)
        if kind == "FaceBridge":
            px,py=self.surface.bridge(x,y,a,b)
            return self.local(px+tx,py+ty)
        if kind in ("Face", "FaceContour"):
            project = self.surface.contour if kind == "FaceContour" else self.surface.project
            px,py=project(x,y,a,b)
            return self.local(px+tx,py+ty)
        else:
            sy, sp = self.surface.rotation(a, b)[:2,2]
            # Rotate two curved surfaces meeting at the parting. Blend into
            # the cheek and nape fields below the forehead. Neighbouring locks
            # share the same surface, even where cuts run through solid paint.
            h = v+self.dome_height
            free = smooth((v+self.fringe_span+.20)/(self.fringe_span+.13))
            r = np.abs(u)
            temple = smooth((r-.28)/.92)
            rim = smooth((r-.98)/.73)
            low = smooth((v-.02)/1.16)
            wrap = self.wrap
            front = kind in FRONT
            arc = np.sin(np.clip(h/(.73+.70*self.dome_rise),0,1)*np.pi*.5)
            around = smooth((r-.10)/1.29)
            crest = .51-.265*around
            crown = (crest+.665*arc)*(1-.55*around-.23*rim)
            # A broad falloff on the back avoids a fold where yaw compresses
            # one side while pitch compresses the top. Keep a lining under
            # the far temple across diagonal poses, even for narrow bobs.
            far = smooth((u*a+.18)/1.03)
            rear = crest - (.76-.15*wrap)*smooth((h+.14*r-.07)/1.25)
            depth = crown if front else rear
            cap_x = depth*sy - .063*u*a*a
            if not front:
                cap_x += (.09+.10*wrap)*far*temple*a
            # On a nod the foreground descends over the forehead, revealing
            # the upper rear band. The outer ridge rotates about the ears.
            arch = smooth((h+.48*r+.06)/.61)
            cap_y = (depth+arch*(.18 if front else -.09))*sp + .69*self.slope*cap_x
            # Carry the ink at the top tangentially along the rounded outline.
            # Fade at the temples and avoid bending wisps above the parting.
            tangent = (1-smooth((h-.08)/.81))*(1-smooth((r-.46)/.80))
            cap_y += tangent*.59*u*cap_x
            # Pitch rolls the parting across the crown. Light and the rear
            # lining remain on separate surfaces under this turning edge.
            ridge = np.exp(-((h-.33)/.61)**2)*(1-.68*temple)
            cap_y += ridge*(.043*a*a+(.042 if front else -.021)*b)
            cap_x += ridge*(.035 if front else -.028)*a
            if front:
                side_gain = .278+.025*wrap-.083*low
                side_x = side_gain*(1-.65*rim)*a
                turn_x = (1.035*sy)*(1-temple) + side_x*temple
                turn_x -= (.095-.058*temple)*u*a*a
                turn_x += .035*np.clip(v,-1.4,1.3)*a*b*temple
                # Roll the far side lock inward at eye height. Leave the
                # parting, the near side and the hanging ends free to move.
                fit = self.temple_fit[int(a > 0)]
                turn_x -= .132*fit*a*far*smooth((r-.46)/.32)*np.exp(-((v-.06)/.56)**2)
                turn_y = sp*(1.04-.47*temple-.22*rim) + .68*self.slope*turn_x - .018*u*a*v
                if kind == "FrontSide":
                    turn_x -= .024*rim*(.65+.35*low)*a
                    turn_y -= .065*rim*sp
                elif kind == "Temple":
                    turn_x += .013*temple*(1-rim)*a
                elif kind == "Fringe":
                    turn_x += .018*(1-temple)*a
            else:
                # The near side opens opposite the turn. Retain far cheek
                # coverage where the side of a bob is painted on the rear.
                side = smooth((r-.37)/.71)
                cheek = side*(1-.88*low)
                tail = smooth((v-.42)/1.22)
                back_z = -.26-.066*rim+.10*wrap+.13*tail
                turn_x = (back_z + (.20+.24*wrap)*far*cheek)*sy
                turn_x += .012*rim*u*a*a+.025*np.clip(v,-1.4,1.3)*a*b*cheek
                # The far contour recedes behind the jaw. Leave the near
                # side broad, exposing the painted locks behind the ear.
                turn_y = sp*(back_z+.22+.10*cheek) + .54*self.slope*turn_x + .039*a*u
                turn_y -= .058*tail*far*a*a
                if kind == "RearSide":
                    turn_x += .012*cheek*a
                    turn_y += .045*cheek*sp
                elif kind == "Nape":
                    turn_x -= .025*tail*(1-side)*a
                    turn_y -= .08*tail*sp
            dx = cap_x + free*(turn_x-cap_x)
            dy = cap_y + free*(turn_y-cap_y)
            if front:
                # Project a rounded fringe in front of the face. The depth
                # term vanishes on the parting and at the back of each temple.
                bulge = .119*self.fringe_weight(u,v)*(1-.24*abs(a)*abs(b))
                dx += bulge*sy
                dy += bulge*(sp+self.slope*sy)
            # Express parallax relative to the same moving skull as the
            # cheek contour. A free-standing rear plane projects backwards
            # during yaw and stays almost still during pitch. Here the part
            # stays joined, while the front and back roll apart below it.
            skull_x,skull_y = self.head_carry(a,b)
            down = smooth((h+.16*r-.085)/.88)
            if front:
                parallax = .20 + down*(.71-.20*rim)
            else:
                parallax = .12 + down*(.045+.105*low)
            dx = skull_x + parallax*(dx-skull_x)
            dy = skull_y + parallax*(dy-skull_y)
            if self.tails and kind == "RearSide":
                ox,oy = self.tails.hanging(x,y,a,b)
                dx,dy = skull_x+ox,skull_y+oy
            else:
                ox,oy = self.scalp.cap(x,y,a,b)
                # Fit one parting to both sheets before introducing depth
                # between their free lengths. A short cut has no tie pivot.
                if front:
                    q = smooth((h-.15)/1.03)
                elif self.tails:
                    q = 0.
                else:
                    q = smooth((h-.15)/max(1.1,.74*self.dome_height))
                    fx,fy = self.scalp.fall(x,y,a,b,self.wrap)
                    dx = skull_x+fx+.18*(dx-skull_x)
                    dy = skull_y+fy+.18*(dy-skull_y)
                    # Reveal the rear contour on the far side of a down-diagonal.
                    opening = side*low*max(0.,-b)*smooth(-u*a)
                    dx += .055*np.tanh(u)*opening
                    dy -= .046*opening
                dx = (1-q)*(skull_x+ox)+q*dx
                dy = (1-q)*(skull_y+oy)+q*dy
            if getattr(self,"reliefs",None):
                # Fade in the individual layer depths away from the shared parting.
                z=self.reliefs["front hair" if front else "back hair"](x,y)
                z=z*smooth((h-.06)/.85)
                dx+=sy*z
                dy+=sp*z
            if front and getattr(self,"curtains",None):
                sx,sy=portrait_fringe.sweep(self,x,y,turn=a,pitch=b)
                dx+=sx
                dy+=sy
        projected=self.local(x+d*dx+tx,y+d*dy+ty)
        if kind in REAR and getattr(self,"rear_crop",False):
            # A painted cut across the entire back layer otherwise tilts into
            # view as the head rolls. Continue only the clipped ends below
            # the shirt. Free tips above the shoulders are unaffected.
            frame=self.body_frame
            rest_y=frame.py-self.local(x,y)[...,1]*self.w
            reach=min(2.25*frame.unit,.78*(frame.h-frame.py))
            weight=smooth((rest_y-frame.h+reach)/reach)
            projected[...,1]-=weight*(.38*reach/self.w)
        return projected

    def jaw(self, xy, values):
        """The contour warp owns the turn. This layer only opens the jaw."""
        x, y = xy.T
        hinge = self.my
        reach = smooth((y-hinge)/max(1, self.chin-hinge))
        opening=min(.007*self.unit,.026*max(0,self.chin-hinge))
        return points(x, y+opening*values["ParamMouthOpenY"]*reach), 1.


def mesh_for(piece, tex_size, cell, canvas=None):
    # Prune fully transparent grid cells before expanding keyforms.
    rgba = piece["rgba"]
    h, w = rgba.shape[:2]
    left, top = piece["x"], piece["y"]
    nx, ny = max(3,int(np.ceil((w+4)/cell))), max(3,int(np.ceil((h+4)/cell)))
    x0,y0,x1,y1=left-2,top-2,left+w+2,top+h+2
    if canvas and piece.get("body_grid"):
        # The runtime extrapolates outside a warp using its whole outline.
        # Keep the texture gutter inside the skeleton even at a cropped foot.
        x0,y0=max(0,x0),max(0,y0)
        x1,y1=min(canvas[0],x1),min(canvas[1],y1)
    x,y = grid(x0,y0,x1-x0,y1-y0,nx,ny)
    density=piece.get("density",1)
    u,v = (piece["u"]+(x-left)*density)/tex_size, 1-(piece["v"]+(y-top)*density)/tex_size
    alpha = np.pad(rgba[:,:,3],2)
    buf = cv2.resize(alpha, (nx,ny), interpolation=cv2.INTER_AREA)
    ry,rx = np.nonzero(cv2.dilate(buf,np.ones((3,3),np.uint8)))
    a = ry*(nx+1)+rx
    b = a+nx+1
    tris = np.stack((a,b,a+1,a+1,b,b+1),axis=1).ravel()
    used, indices = np.unique(tris, return_inverse=True)
    if not 0 < len(used) < 65536:
        raise ValueError(f"Invalid mesh size: {piece['name']} {len(used)}")
    return Mesh(points(x[used],y[used]),points(u[used],v[used]),indices.astype(np.uint16))


def atlas(pieces, out, name):
    """Pack isolated texels without undoing detail restoration to save space."""
    # Mesh gutter is two *source* pixels. Leave a further 12 atlas pixels
    # for minification so a neighbouring strand cannot bleed into the cuff.
    gap=12+2*max(p.get("density",1) for p in pieces)
    def texture(p):
        return p.get("texels",p["rgba"])
    ordered=sorted(pieces,key=lambda p:-texture(p).shape[0])
    def allocate(size):
        pages=[]
        for part in ordered:
            h,w=texture(part).shape[:2]
            if max(h,w)+2*gap>size:
                return None
            for page in pages:
                shelves=page["shelves"]
                row=next((r for r in shelves if r[0]+w+gap<=size),None)
                if row is None and page["bottom"]+h+gap<=size:
                    row=[gap,page["bottom"]]
                    page["bottom"]+=h+gap
                    shelves.append(row)
                if row is not None:
                    break
            else:
                row=[gap,gap]
                page=dict(bottom=h+2*gap,shelves=[row],pieces=[])
                pages.append(page)
            page["pieces"].append((part,*row))
            row[0]+=w+gap
        return pages
    # Favour one small page or a handful of 4K pages over a mostly empty 8K
    # texture. All page coordinates stay in the same scale in the .moc3.
    for size,limit in ((2048,1),(4096,6),(8192,None)):
        pages=allocate(size)
        if pages and (not limit or len(pages)<=limit):
            break
    else:
        raise ValueError("An isolated layer exceeds the largest texture page")
    folder=out/f"{name}.{size}"
    folder.mkdir(parents=True,exist_ok=True)
    names=[]
    for index,page in enumerate(pages):
        for part,u,v in page["pieces"]:
            part.update(u=u,v=v,texture=index)
        names.append((folder/f"texture_{index:02d}.png").relative_to(out).as_posix())

    def save():
        # Geometry uses only the allocated UVs. Write the pages once the
        # compiled pose sweep has finished trimming the forehead backing.
        for file,page in zip(names,pages):
            im=Image.new("RGBA",(size,size))
            for part,u,v in page["pieces"]:
                im.paste(Image.fromarray(texture(part)),(u,v))
            im.save(out/file,compress_level=3)
    return size,names,save


def add_deformers(m, portrait, params):
    # Parent 0 is the neck pivot. The children share the same local
    # coordinate system so that a dynamic number of strands can use one cap.
    idx = {k:i for i,k in enumerate(params)}

    def binding(keys):
        index = len(m["binding_src.key_table_idx_off"])
        m["binding_src.key_table_idx_off"].append(len(m["key_table_idx_src.idx"]))
        m["binding_src.key_table_idx_len"].append(len(keys))
        m["key_table_idx_src.idx"].extend(idx[key] for key in keys)
        forms = [vals[::-1] for vals in product(*(params[key][0] for key in reversed(keys)))]
        return index, forms

    def section(name, **fields):
        for k,v in fields.items():
            m[name+"."+k] = v

    spin, rotations = binding(["ParamAngleZ","ParamBodyAngleX","ParamBodyAngleZ","ParamBreath","ParamBodyAngleY","ParamBodySway","ParamBodyShift"])
    tilt, turns = binding(["ParamAngleX","ParamAngleY"])
    motion = {key:binding(pair) for key,pair in FLOW.items()}
    for rear, channels in hd.CHANNELS.items():
        motion["Trail",rear] = binding((*channels, hd.POWER))
    bindings = [tilt]*len(WARPS)
    forms = [len(turns)]*len(WARPS)
    parents = [0]*len(WARPS)
    names = list(WARPS)
    inner = PARENT.copy()
    for kind,group,j in FLOW_GRIDS:
        bind,keys = motion[group,j]
        bindings.append(bind)
        forms.append(len(keys))
        parents.append(inner[kind])
        names.append(f"{kind}_{group}_{j+1}")
        inner[kind] = len(names)
    for lock in portrait.lock_roots:
        bindings.append(tilt)
        forms.append(len(turns))
        names.append("Arc_"+lock["name"])
        parents.append(FLOAT[lock["region"]])
    skeleton=portrait.skeleton
    body_keys=[]
    if skeleton.start!=len(names)+1:
        raise ValueError("Body deformer index mismatch")
    for label,parent,keys,_ in skeleton.grids:
        bind,samples=binding(keys)
        names.append(label)
        parents.append(parent)
        bindings.append(bind)
        forms.append(len(samples))
        body_keys.append(samples)
    branches=[]
    for label,warp in portrait.branch_warps.items():
        if len(names)+1!=warp["index"]:
            raise ValueError("Branch deformer index mismatch")
        bind,samples=binding(warp["keys"])
        names.append("Joint_"+label)
        parents.append(warp["parent"])
        bindings.append(bind)
        forms.append(len(samples))
        branches.append((warp,samples))
    for label, mount in portrait.pin_mounts.items():
        if len(names)+1 != mount["index"]:
            raise ValueError("Pin deformer index mismatch")
        names.append("Pin_"+label)
        parents.append(mount["parent"])
        bindings.append(tilt)
        forms.append(len(turns))
    count = len(names)
    m.set_count("bindings",len(m["binding_src.key_table_idx_off"]))
    m.set_count("key_table_idx",len(m["key_table_idx_src.idx"]))
    m.set_count("deformers",count+1)
    m.set_count("rotations",1)
    m.set_count("warps",count)
    section("deformer_src",id=["NeckPivot",*names],binding_idx=[spin]+bindings,
            visible=[1]*(count+1),enable=[1]*(count+1),parent_part_idx=[-1]*(count+1),
            parent_deformer_idx=[-1]+parents,
            type=[1]+[0]*count,local_idx=[0,*range(count)])
    n = len(rotations)
    m.set_count("rotation_keyforms",n)
    section("rotation_src",binding_idx=[spin],keyform_off=[0],key_len=[n],base_angle=[0])
    frame = portrait.body_frame
    origins = [frame.shoulder(frame.px,frame.py,x/10,z/10,t,y/10,sway=s,shift=u) for _,x,z,t,y,s,u in rotations]
    section("rotation_key_src",opacity=[1]*n,angle=[-a*.51-z*.32-s*.55-u*1.35 for a,_,z,_,_,s,u in rotations],
            origin_x=[p[0] for p in origins],origin_y=[p[1] for p in origins],
            scale=[1]*n,reflect_x=[0]*n,reflect_y=[0]*n)
    m.set_count("warp_keyforms",sum(forms))
    cols,rows = (int(np.clip(np.ceil(3.05*n/portrait.unit),low,68))
                 for n,low in ((portrait.w,44),(portrait.h,38)))
    x,y = grid(0,0,portrait.w,portrait.h,cols,rows)
    fine = len(WARPS)+len(FLOW_GRIDS)
    coarse = len(portrait.lock_roots)
    bw,bh=skeleton.resolution
    bx,by=grid(0,0,portrait.w,portrait.h,bw,bh)
    # Sample the small local garment patch independently of the global spine.
    chest_lattice=(bx,by,bw,bh)
    if skeleton.chest and skeleton.chest.get("region"):
        step=min(skeleton.chest["radius"]/6,skeleton.chest["region"]["half_height"]/5)
        cw,ch=(int(np.clip(np.ceil(n/max(1.,step)),low,128))
               for n,low in ((portrait.w,bw),(portrait.h,bh)))
        chest_lattice=(*grid(0,0,portrait.w,portrait.h,cw,ch),cw,ch)
        skeleton.chest["spring_step"]=[portrait.w/cw,portrait.h/ch]
    # Arm socket transforms are affine, so four corners reproduce them exactly.
    body_lattices=[(*grid(0,0,portrait.w,portrait.h,1,1),1,1)
                   if key.startswith("Shoulder") and not skeleton.arms[key[-1]].get("touch")
                   else chest_lattice if key.startswith("Chest") else (bx,by,bw,bh)
                   for key,_,_,_ in skeleton.grids]
    # A coarse lattice can interpolate tip offsets into the crown when
    # the face occupies only a small fraction of a full-body canvas.
    arc_cols,arc_rows=(int(np.clip(np.ceil(2.25*n/portrait.unit),22,52))
                       for n in (portrait.w,portrait.h))
    cx,cy = grid(0,0,portrait.w,portrait.h,arc_cols,arc_rows)
    # Concentrate resolution on skin and expression layers even on long canvases.
    corner,extent=portrait.face_domain
    face_cols,face_rows=np.clip(np.ceil(18*extent/portrait.unit),48,128).astype(int).tolist()
    fx,fy=grid(*corner,*extent,face_cols,face_rows)
    # Only dimensions are needed in the header, not another full lattice.
    dimensions=[(a[2],a[3]) for a in body_lattices]
    dimensions.extend(warp["dims"] for warp,_ in branches)
    dimensions.extend(mount["dims"] for mount in portrait.pin_mounts.values())
    # The bridge is an affine view of a small planar landmark. Four
    # corners suffice, with the same rotation keys and origin as the face.
    lattices=[(fx,fy,face_cols,face_rows) if i+1 in FACE_GRIDS else (x,y,cols,rows)
              for i in range(fine)]
    lattices[PARENT["FaceBridge"]-1]=(*grid(0,0,portrait.w,portrait.h,1,1),1,1)
    sizes=[(u,v) for _,_,u,v in lattices]+[(arc_cols,arc_rows)]*coarse+dimensions
    section("warp_src",binding_idx=bindings,keyform_off=np.cumsum([0]+forms[:-1]).tolist(),key_len=forms,
            vertex_count=[(u+1)*(v+1) for u,v in sizes],row=[v for _,v in sizes],
            col=[u for u,_ in sizes],quad_transform=[1]*count)
    arr = m["key_pos_src.xy"]
    offsets = []
    # Retain only angle lattices needed by a compact accessory.
    projected = {}
    for mount in portrait.pin_mounts.values():
        i = mount["parent"]
        while i:
            if i <= len(WARPS) or fine < i <= fine+coarse:
                projected[i] = []
            i = parents[i-1]
    for kind in WARPS:
        gx,gy,nx,ny = lattices[PARENT[kind]-1]
        for a,b in turns:
            offsets.append(len(arr))
            coords = portrait.project(kind,gx,gy,a/30,b/30)
            if kind=="FaceContour":
                coords=stabilize_contour(coords.reshape(ny+1,nx+1,2)).reshape(-1,2)
            if PARENT[kind] in projected:
                projected[PARENT[kind]].append(coords.reshape(ny+1,nx+1,2))
            arr.extend(coords.ravel())
            arr.extend([0]*(-len(arr)%16))
    for kind,group,j in FLOW_GRIDS:
        for values in motion[group,j][1]:
            offsets.append(len(arr))
            positions=(hd.grid(portrait,x,y,kind in REAR,*values,kind=kind) if group=="Trail"
                       else portrait.float_grid(x,y,group,j,*values))
            arr.extend(positions.ravel())
            arr.extend([0]*(-len(arr)%16))
    for index,lock in enumerate(portrait.lock_roots,fine+1):
        for a,b in turns:
            offsets.append(len(arr))
            coords = portrait.lock_grid(lock,cx,cy,a/30,b/30)
            if index in projected:
                projected[index].append(coords.reshape(arc_rows+1,arc_cols+1,2))
            arr.extend(coords.ravel())
            arr.extend([0]*(-len(arr)%16))
    for index,samples in enumerate(body_keys):
        bx,by,_,_=body_lattices[index]
        for values in samples:
            offsets.append(len(arr))
            arr.extend(skeleton.keyform(index,bx,by,values).ravel())
            arr.extend([0]*(-len(arr)%16))
    for warp,samples in branches:
        corners=points(*grid(*warp["corner"],*warp["span"],*warp["dims"]))
        for values in samples:
            v=dict(zip(warp["keys"],values))
            power=v.get(hd.POWER,0.)/100.
            delta=sum(v[k]*step*(1.+power*flex) for k,step,flex in warp["offsets"])
            offsets.append(len(arr))
            arr.extend((corners+delta/[portrait.w,portrait.h]).ravel())
            arr.extend([0]*(-len(arr)%16))
    for mount in portrait.pin_mounts.values():
        import portrait_pin_mount
        for coords in portrait_pin_mount.poses(mount,(portrait.w,portrait.h),projected,parents,turns):
            offsets.append(len(arr))
            arr.extend(coords.ravel())
            arr.extend([0]*(-len(arr)%16))
    section("warp_key_src",opacity=[1]*sum(forms),key_pos_off=offsets)
    m.set_count("keyform_pos",len(arr))


def parameter_table(hair_power=hd.DEFAULT):
    common = [-1,0,1]
    params = {
        "ParamAngleX": ([-30,-20,-10,0,10,20,30],0),
        "ParamAngleY": ([-30,0,30],0), "ParamAngleZ": ([-30,0,30],0),
        "ParamBodyAngleX": ([-10,0,10],0), "ParamBodyAngleZ": ([-10,0,10],0),
        "ParamBodyAngleY": ([-10,0,10],0), "ParamBodySway": ([-1,1],0), "ParamBreath": ([0,1],0),
        "ParamBodyShift": ([-1,1],0),
        hd.POWER: ([0,60,100],hair_power),
        "ParamMouthOpenY": ([0,.055,.095,.13,.16,.23,.35,.65,1],0), "ParamMouthForm": ([-1,-.4,0,1],0),
        "ParamEyeBallX": (common,0), "ParamEyeBallY": (common,0),
        "ParamEarTwitch": (common,0), "ParamEarSwing": (common,0),
    }
    for side in "LR":
        params[f"ParamEye{side}Open"] = ([0,.09,.15,.32,.62,1,1.2],1)
        params[f"ParamBrow{side}Y"] = (common,0)
    for pair in (*FLOW.values(), *hd.CHANNELS.values()):
        for channel in pair:
            params[channel] = (common,0)
    return params


def pendulum(channels, length, variant, cant=0.):
    # A different response for each length and mass. Cubism outputs the angle
    # of the first segment, then the relative angle between adjacent segments.
    lag = .82 + .12*variant
    gain = 1.85 + .25*variant
    mobility = .80+.054*variant
    radius = np.clip(4.2+length*2.8,4.6,13.4)
    vertices = [dict(Position=dict(X=0,Y=0),Mobility=1,Delay=1,Acceleration=1,Radius=0)]
    outputs = []
    for i,channel in enumerate(channels):
        segment = float(radius*((.54,.46)[i] if len(channels)==2 else 1./len(channels)))
        outputs.append(dict(Destination=dict(Target="Parameter",Id=channel),VertexIndex=i+1,
                            Scale=gain*(.87 if i==0 else 1),Weight=100,Type="Angle",Reflect=False))
        vertices.append(dict(Position=dict(X=0,Y=vertices[-1]["Position"]["Y"]+segment),
                             Mobility=mobility*(.92 if i==0 else 1),Delay=lag*(.9 if i==0 else 1),
                             Acceleration=1.34,Radius=segment))
    vertical = round(28*abs(cant),2)
    inputs = [dict(Source=dict(Target="Parameter",Id="ParamAngle"+s), Type=t,Weight=w,
                   Reflect=s!="Y" or bool(cant>0))
              for s,t,w in [("X","X",65-vertical),("Y","X",vertical),("Z","Angle",35)] if w]
    norm = dict(Position=dict(Minimum=-6,Maximum=6,Default=0),Angle=dict(Minimum=-20,Maximum=20,Default=0))
    return dict(Input=inputs,Output=outputs,Vertices=vertices,Normalization=norm)


def volume_dynamics(portrait):
    """One independent pair of multi-link pendulums per depth band."""
    for group,count in GROUPS.items():
        span,delay,mobility = {"Fringe":(9+portrait.fringe_level*3,.78,.84),
                               "Side":(11.5,.76,.855), "Rear":(13.5,.73,.87)}[group]
        for axis,dimension in enumerate(("Swing","Lift")):
            # Drive both chains across their local rest axis. A purely vertical
            # input on a vertical rod changes no angle during a nod.
            origin = "ParamAngleY" if axis else "ParamAngleX"
            body_share={"Rear":38,"Side":28,"Fringe":12}[group]
            inputs = [dict(Source=dict(Target="Parameter",Id=origin),Type="X",
                           Weight=100 if axis else 76-body_share,Reflect=bool(not axis))]
            if not axis:
                inputs.append(dict(Source=dict(Target="Parameter",Id="ParamAngleZ"),
                                   Type="Angle",Weight=24,Reflect=True))
                for name in ("BodyShift","BodySway"):
                    inputs.append(dict(Source=dict(Target="Parameter",Id="Param"+name),
                                       Type="X",Weight=body_share//2,Reflect=True))
            vertices = [dict(Position=dict(X=0,Y=0),Mobility=1,Delay=1,Acceleration=1,Radius=0)]
            outputs = []
            for j in range(count):
                radius = span/count
                vertices.append(dict(Position=dict(X=0,Y=(j+1)*radius),Radius=radius,
                                     Delay=delay+.038*axis,Mobility=mobility-.018*j,
                                     Acceleration=1.45))
                outputs.append(dict(Destination=dict(Target="Parameter",Id=FLOW[group,j][axis]),
                                    Type="Angle",VertexIndex=j+1,Scale=2.15 if not j else 1.72,
                                    Weight=100,Reflect=False))
            norm = dict(Position=dict(Minimum=-5,Maximum=5,Default=0),
                        Angle=dict(Minimum=-20,Maximum=20,Default=0))
            yield group+dimension,dict(Input=inputs,Output=outputs,Vertices=vertices,Normalization=norm)


def bending_limit(piece,bend,channels,extra):
    """Bound local compression for every joint combination on this cut.

    Displacements are linear in the joint values. The smallest eigenvalue of
    the symmetric strain is concave, so its worst case is at a corner of the
    joint box. Keep a reserve for the parent volume and perspective warps.
    """
    if "rgba" not in piece:  # Control-only guides do not have a painted mesh.
        return 1.
    mesh=mesh_for(dict(piece,u=0,v=0),1,piece["cell"])
    tri=mesh.indices.reshape(-1,3)
    def edges(x):
        q=x[tri]
        return q[:,1:]-q[:,:1]
    xy=mesh.verts
    inv=np.linalg.inv(edges(xy))
    gradients=[]
    for key in channels:
        shift=bend(xy,{k:float(k==key) for k in channels})[0]-xy
        gradients.append(inv@edges(shift))
    modes=np.asarray(gradients).reshape(len(channels),-1)
    corners=np.asarray(list(product((-1.,1.),repeat=len(channels))))
    g=(corners@modes).reshape(-1,4)*(1.+extra)
    a,b,c,d=g.T
    worst=float(np.max(.5*(np.hypot(a-d,b+c)-a-d)))
    return min(1.,.68/max(worst,1.e-6))


def attach_hair(piece, back, index, portrait, params, chains):
    tag = ("BackVolume" if back else "Crown") if piece["fixed"] else HAIR_ZONES[piece["zone"]]
    if piece.get("tail"):
        tag = "RearSide"
    cell=int(np.clip(portrait.unit*.074,3,10))
    piece.update(parent=FLOAT[tag], region=tag, params=[], cell=cell)
    if piece.get("fixed"):
        if back and portrait.tails:
            piece.update(parent=PARENT[tag],cell=min(cell,8))
        return
    root = np.asarray(piece["root"],dtype=float)
    tip = np.asarray(piece["tip"],dtype=float)
    direction = tip-root
    length = float(np.linalg.norm(direction))
    if length < 2:
        raise ValueError(f"Strand {piece['name']} lacks a free segment")
    direction /= length
    guide = portrait_motion.curve_guide(piece)
    arc = float(np.linalg.norm(np.diff(guide,axis=0),axis=1).sum())
    ratio = arc/portrait.unit
    # A short fringe may cover just 15 source pixels in a full-body PSD.
    # Keep enough rows along its guide to carry more than a single bend.
    links=hd.strand_links(arc,portrait.unit)
    piece["cell"]=int(np.clip(arc/(3*links),2.,cell))
    jitter = float(np.sin(index*2.399963))
    travel = float(min(length*.088,portrait.unit*(.046+.031*min(ratio,2.2)))*(1+.13*jitter))
    travel *= piece["sway"] * (.66 if back else .82)
    if tag=="Fringe" and not piece["interior"]:
        travel *= 1.25
    channels = [f"ParamHair{index:02d}"+s for s in "ABCDE"[:links]]
    for channel in channels:
        # Each joint has a linear basis on the guide, with two endpoint keys.
        params[channel] = ([-1,1],0)
    # Project nod acceleration onto the normal of each local strand.
    cant = float(np.clip(direction[0]*.72+.28*np.tanh((tip[0]-portrait.cx)/portrait.unit),-1,1))
    chain=pendulum(channels,ratio,jitter,cant)
    hd.tune_strand(chain,ratio)
    # Let the forward layer settle slightly later than the sheltered layers.
    for segment in chain["Vertices"][1:]:
        segment["Delay"]*=1.-.45*piece.get("offset",0.)
    free_end=hd.free_end(chain,piece,ratio) if back else 0.
    chains.append((piece["name"],chain))

    # A hanging lock may span several eye widths. Give its free end a
    # local arc on top of the broad swing, preserving motion at power zero.
    depth = (tip[1]-portrait.cy-portrait.slope*(tip[0]-portrait.cx))/portrait.unit
    loose = float(smooth((depth-.08)/.98))
    if tag=="Fringe":
        # The brow is above the usual start of the long-hair field.
        # Allow flex where a short lock actually ends, not below the chin.
        loose=max(loose,.55+.34*smooth((ratio-.4)/.95))
    if piece.get("interior"):
        loose *= .28
    slack = min(.19*length, portrait.unit*(.17+.038*min(ratio,5.)))
    extra = loose*max(0., min(5.2,slack/max(.01,travel)-1.))*(.9+.1*jitter)
    if free_end:
        # Allocate the extra lever only at positive power. The same
        # triangle strain bound below also applies at the slider maximum.
        piece["free_end"]=free_end
        extra+=min((1.+extra)*free_end, .056*length/max(.01,travel))
    def seated(travel):
        raw=portrait_motion.strand_bend(guide,travel,channels)
        def bend(xy,v):
            moved,alpha=raw(xy,v)
            freedom=portrait_motion.free_hair(portrait,*xy.T)
            return xy+(moved-xy)*freedom[:,None],alpha
        return bend
    bend=seated(travel)
    limit=bending_limit(piece,bend,channels,extra)
    if limit<1.:
        # Limit the extreme gain first, preserving the base animation.
        capacity=(1.+extra)*limit
        extra=max(0.,capacity-1.)
        travel*=min(1.,capacity)
        bend=seated(travel)
    piece.update(params=channels, own_params=channels.copy(), deform=bend, flex=extra, travel=travel,
                 bend_limit=round(limit,4),arc_length=round(arc,3),
                 guide=guide[::3].round(3).tolist())


def connect_branches(locks):
    """Inherit attachment motion, keeping the branch’s own joints independent."""
    by_name = {p["name"]:p for p in locks}
    for piece in locks:
        if piece.get("fixed"):
            continue
        piece["own_bend"] = piece["deform"]
        root = np.asarray(piece["root"],float)[None,:]
        inherited = []
        support = by_name.get(piece.get("branch_of"))
        while support and not support.get("fixed"):
            own = support["own_params"]
            bend = support["own_bend"]
            for key in own:
                result,_ = bend(root,{k:float(k==key) for k in own})
                delta = result[0]-root[0]
                if np.linalg.norm(delta) > .1:
                    inherited.append((key,delta,support.get("flex",0.)))
            root = np.asarray(support["root"],float)[None,:]
            support = by_name.get(support.get("branch_of"))
        # Each offset uses its own parent's gain so the branch stays attached.
        strongest = sorted(inherited,key=lambda p:-np.linalg.norm(p[1]))[:4]
        if strongest:
            piece["inherited"]=strongest
        flex = piece.get("flex",0.)
        gain = [hd.POWER] if flex or any(offset[2] for offset in strongest) else []
        if not strongest and not gain:
            continue
        def follow(xy,values,offsets=strongest,local_bend=piece["own_bend"],extra=flex):
            pos,_ = local_bend(xy,values)
            power = values.get(hd.POWER,0.)/100.
            pos = pos + (pos-xy)*(power*extra)
            for key,delta,k in offsets:
                pos += values[key]*delta*(1.+power*k)
            return pos, 1.
        piece.update(deform=follow,params=piece["params"]+[k for k,_,_ in strongest]+gain)


def bind_accessories(rgba, locks, unit):
    """Attach each pin to the lock visible at its footprint, including inherited motion."""
    base = crop("headwear",rgba)
    src = base["rgba"]
    alpha = src[:,:,3]
    # Small disconnected antialiasing islands must not become new accessories.
    size = max(1,round(.012*unit))
    solid = cv2.dilate((alpha>65).astype("uint8"),np.ones((2*size+1,)*2,np.uint8))
    count, labels, stats, centers = cv2.connectedComponentsWithStats(solid)
    ids = sorted(range(1,count),key=lambda k:-int(stats[k,4]))
    if not ids:
        return
    ids = [k for k in ids if stats[k,4] >= max(8,stats[ids[0],4]*.025)][:12] or ids[:1]
    # Assign stray pixels to a main component while keeping the exact source alpha.
    dest = np.zeros(labels.shape,np.int16)
    for j,k in enumerate(ids,1):
        dest[labels==k] = j
    y,x = np.where((alpha>0)&(dest==0))
    if len(x):
        dist = (np.stack([x,y],axis=-1)[:,None,:]-centers[ids])**2
        dest[y,x] = 1+dist.sum(axis=2).argmin(axis=1)
    for j in range(1,len(ids)+1):
        item = src.copy()
        item[dest!=j,3] = 0
        if item[:,:,3].max()<=20:
            continue
        part = crop("headwear" if j==1 else f"headwear{j:02d}",item)
        part["x"] += base["x"]
        part["y"] += base["y"]
        part.update(parent=FLOAT["Crown"],params=[],cell=8)
        mask = part["rgba"][:,:,3].astype(float)/255
        h,w = mask.shape
        left,top = part["x"],part["y"]
        cy,cx = np.mgrid[:h,:w]
        pivot = np.array([[left+np.average(cx,weights=mask), top+np.average(cy,weights=mask)]])
        # Large hats ride the crown. A small pin inherits the translation
        # at one attachment point, so it doesn't bend like a lock of hair.
        if max(w,h) <= .85*unit:
            remaining = mask.copy()
            best, support = 0., None
            for lock in reversed(locks):
                u,v = lock["x"],lock["y"]
                a = lock["rgba"][:,:,3]
                l,t = max(left,u),max(top,v)
                r,b = min(left+w,u+a.shape[1]),min(top+h,v+a.shape[0])
                if r<=l or b<=t:
                    continue
                weight = remaining[t-top:b-top,l-left:r-left]
                overlap = weight*(a[t-v:b-v,l-u:r-u]/255.)
                weight -= overlap
                score = float(overlap.sum())
                if score>best:
                    best,support = score,lock
            if support and best > mask.sum()*.08:
                part.update(support=support["name"],parent=support["parent"],anchor=pivot[0].round(3).tolist())
                if not support.get("fixed"):
                    def follow(xy, values, root=pivot, move=support["deform"]):
                        point,_ = move(root,values)
                        return xy+(point-root),1.
                    part.update(params=support["params"].copy(),deform=follow)
        yield part


def portrait_layers(images, portrait, params,ref=None):
    from portrait_face import build_details
    from portrait_clothing import split_clothing
    from portrait_depth import lock_shadows, crown_surfaces
    from draft_hair import split_hair
    pieces, chains = [], []
    d = portrait.unit

    def add_hair(key):
        back = key == "back hair"
        visibility = hair_visibility(images,back,portrait.body_alpha)
        depth = portrait.options.hair_layers
        if back and portrait.tails:
            locks = portrait.tails.split(images[key],portrait.face_box,visibility,depth)
            if not locks:
                portrait.tails = None
                portrait.scalp = Scalp.fit(portrait,images)
        if not back or not portrait.tails:
            locks = split_hair(images[key],key,portrait.face_box,visibility=visibility,hair_layers=depth)
        portrait_stack.band_locks(locks,portrait,back)
        portrait_stack.underpaint(locks,portrait.unit,images[key])
        for piece in locks:
            attach_hair(piece,back,len(chains)+1,portrait,params,chains)
        connect_branches(locks)
        # Each family shares one X/Y correction on top of its inertial chain.
        # Preserve the actual hierarchy for pins and secondary wisps.
        families = {}
        for lock in locks:
            if lock["fixed"]:
                continue
            support = families.get(lock.get("branch_of"))
            if support is None:
                portrait.lock_roots.append(lock)
                support = (lock["name"],len(WARPS)+len(FLOW_GRIDS)+len(portrait.lock_roots))
            lock["family"],lock["parent"] = families[lock["name"]] = support
        return locks

    def body(xy, v):
        # Local gestures and garment motion precede the shared body warps.
        return xy,1.

    def ear(side, pivot):
        def bend(xy, v):
            shift = xy-pivot
            free = smooth(-shift[:,1]/max(1,pivot[1]-.035*d))
            turn = side*v["ParamAngleX"]/30
            pitch = v["ParamAngleY"]/30
            far,near = max(0.,turn),max(0.,-turn)
            # The outside edge of the far ear recedes behind the crown.
            a = free*(v["ParamEarSwing"]*.083+side*v["ParamEarTwitch"]*.14
                      -side*(.115*far+.061*near+.041*pitch))
            co, si = np.cos(a), np.sin(a)
            x,y = shift.T
            x = x*(1-.16*far-.036*near)
            y = y*(1-.096*far+.038*near+.043*pitch)
            return pivot+points(x*co-y*si,y*co+x*si), 1.
        return bend



    rear = add_hair("back hair")
    front = add_hair("front hair")
    lining,temples=portrait_stack.layers(images,portrait,ref,PARENT["FaceContour"],FLOAT["BackVolume"])
    pieces.extend(lining)
    ornaments = list(bind_accessories(images["headwear"],front,d)) if "headwear" in images else []
    under,glints = crown_surfaces(images,portrait,front,rear,FLOAT)
    if portrait.tails:
        ties = portrait.tails.bind_bows(ornaments,PARENT["RearSide"],FLOW["Rear",0])
        pieces.extend(portrait.tails.stack(rear,ties))
    else:
        pieces.extend(rear)
    pieces.extend(under)
    pieces.extend(lock_shadows(images,portrait,front,rear,face=False))
    jaw_params = ["ParamMouthOpenY"]
    if getattr(portrait,"body_core",None) is not None:
        pieces.append(dict(crop("fittedTorso",portrait.body_core),parent=-1,cell=14,
                           group=("Body","Foundation"),
                           params=["ParamBodyAngleX","ParamBodyAngleZ","ParamBreath"],deform=body))
    order=list(BODY_LAYERS)
    for item in getattr(portrait,"hands_behind",()):
        order.remove(item)
        panel="legwear" if item in getattr(portrait,"hands_behind_legs",()) else "bottomwear"
        order.insert(order.index(panel),item)
    linked=getattr(getattr(portrait,"structure",None),"linked",None)
    if linked in order and linked!="handwear":
        order.remove(linked)
        order.insert(order.index("handwear"),linked)
    if getattr(portrait,"tail_behind",False):
        order.remove("tail")
        order.insert(0,"tail")
    for key in order:
        if key not in images:
            continue
        if key in ("topwear","neckwear") and not portrait.joints:
            pieces.extend(split_clothing(key,images[key],portrait,params,chains,body,
                                         crop=crop,pendulum=pendulum))
            continue
        pieces.append(dict(crop(key,images[key]),parent=-1,cell=19,
                           params=["ParamBodyAngleX","ParamBodyAngleZ","ParamBreath"],deform=body))
        if key=="neck":
            # Cast a moving soft edge on the neck only. A mask prevents halos.
            shadow = crop("jawShadow",images["face"])
            rgba = shadow["rgba"]
            rgba[:,:,:3] = [118,54,41]
            rgba[:,:,3] = cv2.GaussianBlur(rgba[:,:,3],(0,0),.025*d)*.31
            shadow["y"] += round(.082*d)
            shadow.update(parent=PARENT["FaceContour"],cell=10,params=jaw_params,deform=portrait.jaw,mask="neck")
            pieces.append(shadow)
    mobile_ears = False
    for item,layer in portrait.extra:
        if item["anchor"] != "ear":
            continue
        part=crop(item["name"],layer)
        h,w=part["rgba"].shape[:2]
        pivot=np.array([part["x"]+.5*w,part["y"]+.88*h])
        sign=-1 if pivot[0]<portrait.cx else 1
        pieces.insert(0,dict(part,parent=PARENT["Crown"],cell=7,group=("Hair","Ears"),
                             params=["ParamEarTwitch","ParamEarSwing","ParamAngleX","ParamAngleY"],
                             deform=ear(sign,pivot)))
        mobile_ears = True
    for side,suffix in [(-1,"r"),(1,"l")]:
        key = "ears-"+suffix
        if key in images:
            part = crop("ear"+suffix.upper(),images[key])
            h,w = part["rgba"].shape[:2]
            pivot = np.array([part["x"]+.5*w,part["y"]+.91*h])
            if part["y"]+.5*h > portrait.cy-.52*d and h < 1.10*d:
                part["ear_root_side"]=side
                seat = portrait.surface.ear_contact(side,part)
                def follow_rim(xy, values, sign=side, width=w, contact=seat):
                    angle = values["ParamAngleX"]/30
                    dx = portrait.surface.ear_slide(sign,width,angle)
                    # The ear emerges from under the temple during yaw.
                    # Keep it attached while leaving the source pose intact.
                    dx -= sign*contact*min(1.,abs(angle)*2.)
                    return xy+[dx, 0.], 1.
                ear_layer=dict(part,parent=PARENT["FaceContour"],cell=8,
                               params=["ParamAngleX"],deform=follow_rim)
                back=getattr(portrait,"registered_back",images["back hair"])
                if portrait_stack.behind_hair(images[key],images["face"],back,ref,portrait,side):
                    pieces.insert(0,ear_layer)
                else:
                    pieces.append(ear_layer)
            else:
                mobile_ears = True
                pieces.append(dict(part,parent=PARENT["Crown"],cell=13,
                                   params=["ParamEarTwitch","ParamEarSwing","ParamAngleX","ParamAngleY"],
                                   deform=ear(side,pivot)))
    pieces.append(dict(crop("jaw",images["face"]),parent=PARENT["FaceContour"],
                       cell=int(np.clip(.075*d,2,7)),params=jaw_params,deform=portrait.jaw))
    pieces.extend(portrait_stack.cheek_light(portrait,images,PARENT["FaceContour"]))
    if portrait.registered_cap is not None:
        pieces.append(portrait.registered_cap)
    pieces.extend(temples)
    pieces.extend(lock_shadows(images,portrait,front,rear,face=True))
    for piece in build_details(images,portrait,params):
        piece.update(parent=PARENT["Face"])
        if piece["name"].startswith(("brow","lash","blink","white")):
            piece["mask"] = "jaw"
        piece.setdefault("cell",5 if piece["name"].lower().startswith(("mouth","lip","teeth","tongue")) else 6)
        pieces.append(piece)
    if "nose" in images:
        parent=PARENT["FaceBridge"] if portrait.surface.mesh is not None else PARENT["Face"]
        pieces.append(dict(crop("nose",images["nose"]),parent=parent,cell=7,params=[]))
    for key in ("earwear","eyewear"):
        if key in images:
            pieces.append(dict(crop(key,images[key]),parent=PARENT["Face"],params=[],cell=11))
    pieces.extend(front)
    pieces.extend(glints)
    pieces.extend(ornaments)
    pieces.extend(getattr(portrait,"crossing_curls",()))
    portrait_pose.apply(portrait,pieces,params,body,crop,FLOAT["Crown"],bind_accessories,front)
    portrait_motion.split_headwear(pieces,portrait)
    portrait_body.bind(portrait.body_frame.stance,pieces,params,chains,pendulum,portrait.options.cloth_lag)
    start=1+len(WARPS)+len(FLOW_GRIDS)+len(portrait.lock_roots)
    portrait.skeleton=Skeleton(portrait,images,pieces,params,chains,pendulum,start)
    portrait_pose.bind_touch(portrait,pieces)
    import portrait_fabric, portrait_volume
    portrait_volume.split(portrait.skeleton,pieces,params,getattr(portrait,"upper_backing",None))
    import portrait_occlusion
    rear_pixels=portrait_occlusion.underlap(portrait,pieces)
    sewn=portrait_occlusion.shoulder_seams(
        pieces,portrait.skeleton.arms,portrait.seam_reference,portrait.unit)
    portrait.seam_reference=None
    portrait_fabric.bind(portrait.skeleton,images,pieces,params,chains,pendulum,
                         getattr(portrait,"options",PortraitOptions()),
                         getattr(portrait,"sleeve_caps",None))
    if getattr(portrait,"sleeve_report",None):
        recovery=portrait.sleeve_report
        for side,item in recovery["sides"].items():
            if "ClothSleeveCap"+side in portrait.skeleton.fabric["meshes"]:
                item["status"]="bound"
        if recovery["sides"]:
            recovery["status"]=("bound" if all(s["status"]=="bound" for s in recovery["sides"].values())
                                else "review")
        portrait.skeleton.fabric["reconstruction"]=recovery
    if rear_pixels:
        portrait.skeleton.fabric["underlap_px"]=rear_pixels
    if sewn:
        portrait.skeleton.fabric["shoulder_ink_px"]=sewn
    import portrait_nape
    portrait.skeleton.neck_socket=portrait_nape.attach(portrait,pieces)
    chains.extend(volume_dynamics(portrait))
    portrait.hair_spans = hd.lengths(portrait, images)
    portrait.curl_weight = hd.curl_weight(front, d, portrait.chin, portrait.hair_spans[False])
    for rear, span in portrait.hair_spans.items():
        params[hd.CHANNELS[rear][-1]]=(hd.tip_keys(span),0.)
        chains.append(("Rear bend" if rear else "Front bend", hd.chain(rear, span)))
    chains.append(("BlinkResponse",portrait_motion.blink_chain()))
    if mobile_ears:
        chains.append(("Ears",pendulum(["ParamEarSwing"],.45,-.4)))
    else:
        params.pop("ParamEarSwing")
        params.pop("ParamEarTwitch")
    return pieces, chains


def part_path(piece):
    """Expose drawable groups to the runtime without changing paint order."""
    n = piece["name"]
    if "group" in piece:
        return piece["group"]
    if "family" in piece:
        return ("Hair",piece.get("band",piece["region"]),piece["family"])
    if n.startswith(("capShade","bowShade")):
        return ("Hair","Shadow","Rear")
    if n.startswith(("FrontHair","BackHair","innerCrown","crownLight")):
        return ("Hair","Crown")
    if "casts_from" in piece:
        return ("Hair","Shadow","Face" if n.startswith("fringe") else "Rear")
    if n.startswith(("headwear","earwear","eyewear")):
        return ("Accessory",)
    if n.startswith(("lash","lid","blink","eye","starEye","pupil","iris","white","brow","tear")):
        return ("Face","Eye"+n[-1])
    if n.startswith(("lip","mouth","teeth","tongue")):
        return ("Face","Mouth")
    if n.startswith(("jawShadow","neck","topwear","bottomwear","legwear","footwear","handwear","objects","tail","wings")):
        return ("Body","Clothing" if "wear" in n else "Base")
    return ("Face","Base")


def save_sidecars(out, name, params, pieces, chains, texture, parts):
    settings = []
    labels = []
    for i,(label,chain) in enumerate(chains):
        key = f"PhysicsSetting{i+1}"
        labels.append(dict(Id=key,Name=label))
        settings.append(dict(Id=key,**chain))
    meta = dict(PhysicsSettingCount=len(settings), TotalInputCount=sum(len(s["Input"]) for s in settings),
                TotalOutputCount=sum(len(s["Output"]) for s in settings),
                VertexCount=sum(len(s["Vertices"]) for s in settings), Fps=60,PhysicsDictionary=labels,
                EffectiveForces=dict(Gravity=dict(X=0,Y=-1),Wind=dict(X=0,Y=0)))
    write(out/(name+".physics3.json"),dict(Version=3,Meta=meta,PhysicsSettings=settings))
    def group(key):
        if key.startswith(("ParamHair","ParamTrail","ParamLock","ParamEar","ParamFringe","ParamSide","ParamRear")):
            return "Hair"
        if key.startswith("ParamCloth"):
            return "Clothing"
        if key.startswith(("ParamAngle","ParamBody","ParamBreath","ParamShow","ParamGesture","ParamRaise")):
            return "Pose"
        return "Face"
    display = dict(Version=3,
        Parameters=[dict(Id=k,GroupId=group(k),Name=k[5:]) for k in params],
        ParameterGroups=[dict(Id=i,Name=n,GroupId="") for i,n in [
            ("Pose","자세"),("Face","표정"),("Hair","귀와 머리카락"),("Clothing","의상·목걸이")] if any(group(k)==i for k in params)],
        Parts=parts)
    write(out/(name+".cdi3.json"),display)
    expressions = []
    presets = dict(EXPS,
                   Blush=dict(Cheek=1),
                   Cry=dict(Tear=1,Cheek=.46,BrowLAngle=.8,BrowRAngle=.8,MouthForm=-.8),
                   Dim=dict(EyeLight=0,Pupil=-.55,BrowLAngle=.28,BrowRAngle=.28),
                   Sparkle=dict(StarEye=1,EyeLight=.64,Pupil=1,EyeLOpen=1.12,EyeROpen=1.12,Cheek=.26),
                   Smile=dict(Cheek=.55,MouthForm=1,EyeLOpen=.77,EyeROpen=.77,Pupil=.35,EyeSmile=.8))
    presets["Joy"] = dict(presets["Joy"],EyeSmile=1)
    presets["Wink"] = dict(presets["Wink"],EyeSmile=.55)
    if any(params["ParamEye"+s+"Open"][1]==0 for s in "LR"):
        # Expressions which normally inherit neutral channels should not
        # accidentally leave the inferred eye closed or the smile wide open.
        for label,values in presets.items():
            presets[label]={**dict(EyeLOpen=1,EyeROpen=1,MouthOpenY=0),**values}
        if params["ParamEyeROpen"][1]==0:
            presets["Wink"].update(EyeLOpen=1,EyeROpen=0,BrowRY=presets["Wink"].pop("BrowLY"))
        presets["SourcePose"]={k[5:]:params[k][1] for k in ("ParamEyeLOpen","ParamEyeROpen","ParamMouthOpenY","ParamMouthForm")}
        presets["EyesOpen"]=dict(EyeLOpen=1,EyeROpen=1,MouthOpenY=0,MouthForm=0)
    presets.update(portrait_pose.expressions(params))
    presets.update({name:values for name,(_,values) in FITTED.items()})
    presets.update({name:dict(HairPower=power) for name,power in hd.PRESETS.items()})
    if "ParamClothPower" in params:
        presets.update(ClothStill=dict(ClothPower=0),ClothSoft=dict(ClothPower=40),
                       ClothFree=dict(ClothPower=100))
    for label,values in presets.items():
        path = f"expressions/{label}.exp3.json"
        expressions.append(dict(Name=label, File=path))
        swap = label=="ArmsDown"
        write(out/path,dict(Type="Live2D Expression",FadeInTime=.015 if swap else .18,FadeOutTime=.015 if swap else .28,
              Parameters=[dict(Id="Param"+k,Value=v,Blend="Overwrite") for k,v in values.items()
                          if "Param"+k in params]))
    motions = {}
    clips=[("Turn",portrait_pose.turn_motion(turn(),params)),("Idle",idle()),
           ("Lean",portrait_pose.lean_motion(params)),("TrackingIdle",idle())]
    if any(k.startswith("ParamGesture") for k in params):
        clips.append(("Gesture",portrait_pose.gesture_motion(params)))
    for label,motion in clips:
        path = f"motions/{label}.motion3.json"
        if label=="Idle":
            portrait_pose.idle_sway(motion,params)
        elif label=="TrackingIdle":
            # VTS owns the sway channel during tracking. Leave it out of its idle.
            motion["Curves"]=[c for c in motion["Curves"] if c["Id"]=="ParamBreath"]
            n=sum((len(c["Segments"])-2)//3 for c in motion["Curves"])
            motion["Meta"].update(CurveCount=len(motion["Curves"]),TotalSegmentCount=n,
                                  TotalPointCount=n+len(motion["Curves"]))
        write(out/path,motion)
        motions[label]=[dict(File=path)]
    refs = dict(Moc=name+".moc3",Textures=texture,Physics=name+".physics3.json",
                DisplayInfo=name+".cdi3.json",Expressions=expressions,Motions=motions)
    groups = [dict(Target="Parameter",Name="EyeBlink",Ids=["ParamEyeLOpen","ParamEyeROpen"]),
              dict(Target="Parameter",Name="LipSync",Ids=["ParamMouthOpenY"])]
    write(out/(name+".model3.json"),dict(Version=3,FileReferences=refs,Groups=groups,HitAreas=[]))
    from portrait_studio import save_preset
    save_preset(out,name,params,expressions)


def branch_warps(portrait,pieces,meshes,size,params):
    """Factor the travel of a parent lock out of a rear branch's keyforms.

    A branch has independent bends plus translation inherited from up to
    four earlier joints. Storing their Cartesian product duplicates the
    complete mesh for each translation. Encode the translation on a local
    warp under the same stem, only when it saves key positions. Fine locks
    in front of the eye retain their exact direct binding.
    """
    grids={}
    parent=portrait.skeleton.start+len(portrait.skeleton.grids)
    canvas=np.array([portrait.w,portrait.h])
    cells=np.clip(np.ceil(2.25*canvas/portrait.unit),22,52).astype(int)
    for piece in pieces:
        offsets=piece.get("inherited")
        if not offsets or not piece["name"].startswith("BackHair"):
            continue
        inherited=[k for k,_,_ in offsets]
        keys=inherited.copy()
        if any(flex for _,_,flex in offsets):
            keys.append(hd.POWER)
        # The core projects the control points through every parent first.
        # Sample the same family lattice, aligned to its cells, with room
        # around the branch and its shadow for secondary displacement.
        origin=np.array([piece["x"],piece["y"]])
        shape=np.array(piece["rgba"].shape[1::-1])
        count=len(piece["own_params"])
        if count<4 or len(offsets)<2:
            continue
        # The integrated joint basis sums travel, even when adjacent
        # segments point in opposite directions during an extreme move.
        flex=piece["travel"]*(1.+piece["flex"])*count*1.10
        pad=6.+max(.17*portrait.unit,flex)
        lo=np.floor((origin-pad)/canvas*cells)
        extent=(np.ceil((origin+shape+pad)/canvas*cells)-lo).astype(int)
        if np.any(extent>128):
            continue
        dims=extent*np.maximum(1,np.minimum(6,128//extent))
        # Count the actual clipped mesh rather than its bounding rectangle.
        # Low coverage branches can be cheaper to leave as direct bindings.
        mesh=mesh_for(piece,size,piece["cell"],(portrait.w,portrait.h))
        meshes[piece["name"]]=mesh
        def forms(channels):
            return int(np.prod([len(params[k][0]) for k in channels]))
        saved=(forms(inherited)-1)*forms(k for k in piece["params"] if k not in inherited)
        if forms(keys)*np.prod(dims+1)>=.90*saved*len(mesh.verts):
            continue
        grids[piece["name"]]=dict(parent=piece["parent"],index=parent+len(grids),
                                   keys=keys,offsets=offsets,corner=lo/cells,
                                   span=extent/cells,dims=dims)
    return grids


def face_domain(portrait,pieces):
    d=portrait.unit
    # Cover every child in the levelled portrait, including side ornaments,
    # with room for expression keys and the sliding cheek boundary.
    center=np.array([portrait.cx,portrait.cy])
    lo,hi=center-1.55*d,center+1.55*d
    for p in pieces:
        if p['parent'] in FACE_GRIDS:
            corner=np.array([p['x'],p['y']])
            lo=np.minimum(lo,corner-.43*d)
            hi=np.maximum(hi,corner+np.array(p['rgba'].shape[1::-1])+.43*d)
    return lo,hi-lo


def build_model(out, name, portrait, params, pieces, chains):
    corner,extent=portrait.face_domain=face_domain(portrait,pieces)
    size,texture,save_pages = atlas(pieces,out,name)
    w,h = portrait.w,portrait.h
    rb = RigBuilder(w,h,w)
    rb.canvas.canvas_width, rb.canvas.canvas_height = w,h
    rb.canvas.origin_x, rb.canvas.origin_y = w/2,h/2
    ids = {k: rb.add_param(k,keys[0],keys[-1],default,keys) for k,(keys,default) in params.items()}
    names = [p["name"] for p in pieces]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate mesh names")
    parts,groups = [],{}
    def add_part(piece):
        parent = -1
        path = part_path(piece)
        for depth in range(1,len(path)+1):
            branch = path[:depth]
            if branch not in groups:
                key = "Group_"+"_".join(branch)
                groups[branch] = rb.add_part(key,parent)
                parts.append(dict(Id=key,Name=branch[-1]))
            parent = groups[branch]
        key = "Part_"+piece["name"]
        parts.append(dict(Id=key,Name=piece["name"]))
        return rb.add_part(key,parent)

    prepared={}
    portrait.branch_warps=branch_warps(portrait,pieces,prepared,size,params)
    import portrait_pin_mount
    start=portrait.skeleton.start+len(portrait.skeleton.grids)+len(portrait.branch_warps)
    portrait.pin_mounts=portrait_pin_mount.mounts(pieces,(w,h),portrait.unit,start)
    cloth=portrait.skeleton.fabric
    rates={}
    for piece in pieces:
        if "prepare_cloth" in piece:
            mesh=mesh_for(piece,size,piece["cell"],(w,h))
            key=piece["name"]
            prepared[key]=mesh
            factor=piece["prepare_cloth"](mesh)
            region=cloth["meshes"][key]
            rates[region]=min(factor,rates.get(region,1.))
    def add_mesh(order,piece):
        key=piece["name"]
        if key in prepared:
            mesh=prepared.pop(key)
            if "prepare_cloth" in piece:
                piece["cloth_limit"]=rates[cloth["meshes"][key]]
                cloth["limits"][key]=round(piece["cloth_limit"],5)
        else:
            mesh=mesh_for(piece,size,piece["cell"],(w,h))
        parent = piece["parent"]
        bind = piece["params"]
        grid=portrait.branch_warps.get(piece.get("casts_from",key))
        inherited={}
        if grid is not None:
            if parent!=grid["parent"]:
                raise ValueError("A branch shadow has left its caster")
            parent=grid["index"]
            inherited={k:0. for k,_,_ in grid["offsets"]}
            bind=[k for k in bind if k not in inherited]
        elif key in portrait.pin_mounts:
            grid=portrait.pin_mounts[key]
            parent=grid["index"]
        opacity = {}
        def deform(cell):
            values = {**inherited,**{k:params[k][0][j] for k,j in zip(bind,cell)}}
            pos,alpha = piece["deform"](mesh.verts,values) if "deform" in piece else (mesh.verts,1.)
            opacity[cell] = float(alpha)
            if parent in FACE_GRIDS:
                return (pos-corner)/extent
            if grid is not None:
                return (pos/[w,h]-grid["corner"])/grid["span"]
            return pos/[w,h] if parent > 0 else pos
        rb.add_mesh(ArtMeshSpec(name="Mesh_"+piece["name"],mesh=mesh,
                    part_index=add_part(piece),texture_no=piece["texture"],
                    parent_deformer=parent,draw_order=100+order*5,
                    bound_params=[ids[k] for k in bind],deform=deform,opacity=opacity.__getitem__))
    for i,piece in enumerate(pieces):
        add_mesh(i,piece)
    m = rb.build()
    add_deformers(m,portrait,params)
    m["art_mesh_src.drawable_flag"] = [4]*len(pieces)
    masks = []
    for i,piece in enumerate(pieces):
        sources = [piece["mask"]] if piece.get("mask") else piece.get("masks",[])
        if sources:
            m["art_mesh_src.mask_off"][i] = len(masks)
            m["art_mesh_src.mask_len"][i] = len(sources)
            masks.extend(names.index(source) for source in sources)
    m["mask_src.art_mesh_idx"] = masks
    m.set_count("masks",len(masks))
    m.to_file(out/(name+".moc3"))
    save_sidecars(out,name,params,pieces,chains,texture,parts)
    import portrait_hairline
    fitted=portrait_hairline.fit(ROOT/".venv/psm.dll",out/(name+".model3.json"),pieces,size)
    save_pages()
    return fitted


def save_artwork(folder, name, portrait, pieces):
    """An editable layer stack. Keep alternate shapes but hide them at rest."""
    folder.mkdir(parents=True,exist_ok=True)
    from portrait_psd import Artwork
    stack = Artwork.white_canvas((portrait.w,portrait.h))
    for piece in pieces:
        rgba,left,top = portrait_pose.artwork_frame(portrait,piece)
        hidden=piece.get("hidden") or piece["name"] in ("jawShadow","fringeShadow","hairShadow")
        stack.add_cel(rgba,piece["name"],left,top,visible=not hidden)
        if "root" in piece or piece.get("density",1)==1:
            Image.fromarray(piece["rgba"]).save(folder/(piece["name"]+".png"))
        if "texels" in piece:
            Image.fromarray(piece["texels"]).save(folder/(piece["name"]+".hd.png"),compress_level=2)
    stack.save(folder/(name+".psd"))


def finish_materials(pieces,shape,unit,ink,plates,redraw=None):
    """Finish each texture against its actual neighbours, then register edits."""
    import portrait_volume
    import portrait_finish
    report={}
    report["seam_underpaint_px"]=portrait_stack.restore_underlaps(pieces)
    report["garment_seam_px"]=portrait_volume.align_seam(pieces)
    report["contours"]=portrait_finish.finish(pieces,shape,unit,ink,plates)
    if redraw:
        import portrait_redraw
        # The editing sheets came from the finished per-part artwork. Compare
        # its delta at the same stage: rim ink and seam reconciliation otherwise
        # look like unrelated changes to an approved texture.
        report["part_redraw"]=portrait_redraw.apply_parts(redraw,pieces)
    # The supporting rim can be subpixel in the initial cut. Measure after
    # SR and antialiasing, using the texture actually packed for playback.
    for p in pieces:
        if "ear_root_side" in p:
            pixels=close_ear_root(p.get("texels",p["rgba"]),p["ear_root_side"])
            if pixels:
                report.setdefault("ear_root_texels",{})[p["name"]]=pixels
    return report


def export(source, out, name, artwork=None, hair_power=hd.DEFAULT,structure_dir=None,redraw=None,options=None):
    options=options or PortraitOptions.from_env()
    if not 0<=hair_power<=100:
        raise ValueError("Hair power outside 0..100")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"Use a fresh output folder: {out}")
    if artwork and artwork.exists() and (not artwork.is_dir() or any(artwork.iterdir())):
        raise FileExistsError(f"Use a fresh artwork folder: {artwork}")
    structure=None
    if structure_dir:
        from portrait_structure_fit import Structure
        structure=Structure(structure_dir,source)
    images = load_psd(source,structure)
    from portrait_integrity import for_export
    plate_check=for_export(source,images)
    portrait = Portrait(images)
    portrait.structure=structure
    # Keep the filled fabric until pose fitting establishes whether a single
    # sleeve layer contains both hands in front of the torso.
    single=sum(k in images for k in ("handwear-l","handwear-r","handwear"))==1
    # Keep the registered fabric that overlap reconciliation trims beneath
    # the sleeves. A turn can expose those pixels again.
    backing=images["topwear"].copy() if "topwear" in images else None
    depth={}
    rejected=refine_art(images,source,depth=depth,sleeve_check=structure is not None) or []
    if plate_check.get("neck",{}).get("corrected"):
        from portrait_integrity import seal_return
        with Image.open(source.with_suffix("")/"src_img.png") as registered:
            if registered.size==images["face"].shape[1::-1]:
                plate_check["return_pixels"]=seal_return(images,np.asarray(registered.convert("RGBA")))
    source_box = portrait.face_box
    rear_cut=bool(np.count_nonzero(images["back hair"][-1,:,3]>128)>.54*portrait.unit)
    import portrait_bridge
    hidden_roots=portrait_bridge.restore(images,portrait)
    portrait.collar=portrait_body.NeckFit.fit(portrait,images)
    portrait = portrait_pose.setup(source,images,portrait,Portrait)
    linked=getattr(structure,"linked",None)
    if single and backing is not None and linked and linked!="handwear":
        garment=images["topwear"]
        restore=(garment[:,:,3]==0)&(images[linked][:,:,3]>150)&(backing[:,:,3]>0)
        garment[restore]=backing[restore]
    import portrait_sleeves
    portrait.sleeve_caps,portrait.sleeve_report=portrait_sleeves.restore(
        depth.pop("sleeve_source",None),portrait,images,backing)
    portrait.upper_backing=backing
    portrait.coat_rear=depth.pop("coat_rear",None)
    if "legwear" in depth and "topwear" in images:
        plate=source.with_suffix("")/"topwear_depth.png"
        if plate.is_file():
            with Image.open(plate) as plane:
                if plane.size==images["topwear"].shape[1::-1]:
                    portrait.coat_depth=np.array(plane.convert("L"))
                    # Hands on thighs can be closer in colour to the lining
                    # than the trousers. They don't locate the coat opening.
                    _,shown=depth["legwear"]
                    for arm in ("handwear","handwear-r","handwear-l"):
                        if arm in images:
                            shown &= images[arm][:,:,3]<100
    fitted_end=depth.pop("fitted_end",None)
    arm_votes=depth.pop("arm_votes",None)
    portrait.seam_reference=depth.pop("seam_reference",None)
    portrait.strap_underlap=depth.pop("strap_underlap",None)
    portrait.depth_regions=depth
    if portrait.coat_rear is not None:
        portrait.coat_rear &= images["topwear"][:,:,3]==0
    portrait.tail_behind=rear_tail(images,source)
    portrait.body_frame.stance=portrait_body.Stance.fit(portrait.body_frame,images)
    if structure:
        structure.bind_head(portrait,images)
        portrait.body_frame.stance=structure.stance(portrait.body_frame.stance)
    from dataclasses import replace
    import portrait_foundation
    portrait.body_core,design=portrait_foundation.attach(source.parent/"fitting",portrait,images)
    portrait.options=options
    portrait.body_frame.stance=replace(portrait.body_frame.stance,buoyancy=options.buoyancy)
    if fitted_end is not None:
        portrait.body_frame.stance=replace(portrait.body_frame.stance,hem=None,fitted_end=fitted_end)
    portrait.body_frame.stance=portrait_body.panel_drop(portrait.body_frame.stance,images)
    from portrait_occlusion import continuous_drape
    if continuous_drape(images,portrait.body_frame.stance):
        portrait.body_frame.stance=replace(portrait.body_frame.stance,continuous_drape=True)
    portrait.rear_crop=rear_cut and portrait.body_frame.stance.cropped
    isolate_ears(images,portrait)
    soften_residuals(images,portrait)
    params = parameter_table(hair_power)
    ref=portrait_detail.reference(source,portrait)
    body_ref=ref if portrait.registration is None else portrait_detail.reference(source,portrait.body_frame)
    import portrait_hem
    portrait.hands_behind=portrait_hem.hidden_arms(images,body_ref,portrait,arm_votes)
    hem_repair=portrait_hem.restore(images,body_ref,portrait.body_frame.stance)
    original_skin=images["face"][:,:,3].copy()
    released_temple=portrait_stack.release_temple(images,portrait,ref)
    if released_temple:
        # Move the ear contact with the corrected rim. Preserve the original
        # fitted axes and depth so layer registration stays exactly the same.
        portrait.surface.bind_contour((images["face"][:,:,3] > 127).astype(np.uint8))
        portrait.original_skin=original_skin
    portrait.surface.fit_mesh()
    portrait_stack.clean_fringe(images,portrait,ref)
    linked_tips=portrait_fringe.connect_forelocks(images,portrait,ref)
    register_features(images,portrait,ref)
    from hair_matte import remove_flecks
    detached={name:remove_flecks(images[name]) for name in ("front hair","back hair") if name in images}
    # Do not bind isolated mask dust to the nearest rigid hat or pin.
    trim_flecks={name:remove_flecks(images[name],ornament=True)
                 for name in ("headwear","earwear","eyewear") if name in images}
    # Fit support once, while both hair masks and the reference still
    # describe the same painting. A changed highlight on the regenerated
    # back plate must never punch a hole in the support above the jaw.
    portrait.registered_front=images["front hair"].copy()
    portrait.registered_cap=portrait_stack.scalp_cap(images,portrait,ref,PARENT["FaceContour"])
    plates={}
    if redraw:
        import portrait_redraw
        registered_back=images["back hair"]
        plates=portrait_redraw.load(redraw,source,images,cleanup=remove_flecks)
        # The replacement can put a cut behind a lock. Preserve the paired
        # observation for deciding where the skin must pass behind the hair.
        if images["back hair"] is not registered_back:
            portrait.registered_back=registered_back
    import portrait_curl
    portrait.crossing_curls=portrait_curl.separate(images,portrait,ref,FLOAT["Crown"])
    contours=portrait_fringe.prepare(images,portrait,ref)
    pieces,chains = portrait_layers(images,portrait,params,ref)
    if hem_repair:
        portrait.skeleton.fabric["hem_repair"]=hem_repair
    if getattr(portrait.skeleton,"lining_pixels",0):
        portrait.skeleton.fabric["coat_lining_px"]=portrait.skeleton.lining_pixels
    if portrait.skeleton.arms:
        import portrait_fabric, portrait_palm
        if any(a.get("grip") or a.get("contact")
               for a in portrait.skeleton.arms.values()):
            portrait_fabric.contact_order(portrait.skeleton,images,pieces,body_ref)
        portrait_palm.place(portrait,images,pieces,body_ref)
    # The original reference still belongs to the untouched layers. Never
    # reproject its eye or old fringe onto the new animation plates.
    import portrait_contact
    carried={}
    if portrait_contact.put_in_hand(pieces,portrait):
        prop=pieces[-1]
        carried["objects"]=portrait_contact.solid_rim(prop["rgba"],portrait.body_frame.unit,prop=True)
        for part in pieces:
            if part["name"].startswith("handwear") and part.get("limb")==prop["limb"]:
                carried[part["name"]]=portrait_contact.solid_rim(part["rgba"],portrait.body_frame.unit)
    retained=[p for p in pieces if not p["name"].startswith(tuple(plates))]
    detail=portrait_detail.enhance(portrait,source,retained,ref,visible_pigment(images,portrait.body_alpha),
                                   {k:c for k,c in contours.items() if k not in plates})
    detail["hidden_hair_roots"]=hidden_roots
    detail["carried_rim_px"]=carried
    detail["detached_hair_px"]=detached
    detail["detached_trim_px"]=trim_flecks
    detail["crown_curls"]=len(portrait.crossing_curls)
    detail["recovered_fringe_px"]=linked_tips
    if plates:
        detail["redraw"]=portrait_redraw.apply(plates,pieces)
        detail["recut_sr"]=portrait_detail.enhance_redrawn(pieces,plates)
    import portrait_ink,portrait_wisps
    detail["bridged_locks"]=portrait_ink.mend_locks(pieces,portrait.unit)
    detail["wisps"]=portrait_wisps.bind(source,portrait,pieces)
    detail["fine_ink"]={}
    for piece in pieces:
        key=piece["name"]
        if key.startswith("BackHair") and key[-1].isdigit() and "texels" in piece:
            x,y=piece["x"],piece["y"]
            h,w=piece["rgba"].shape[:2]
            original=ref[y:y+h,x:x+w] if ref is not None and x>=0 and y>=0 else None
            if original is not None and original.shape[:2]!=(h,w):
                original=None
            count=portrait_ink.support_fine_ink(piece["texels"],portrait.unit*piece.get("density",1),original)
            if count:
                detail["fine_ink"][key]=count
    detail["released_temple_px"]=released_temple
    detail["covered_eyes"]=portrait.curtains
    detail["restored_iris"]=portrait.shared_iris or portrait_fringe.recover_iris(pieces,portrait.curtains)
    detail["eye_fit"]={piece["name"]:dict(pupil=piece.get("pupil_fit"),
                          travel=np.round(piece.get("gaze_limits",[[1.,1.],[1.,1.]]),4).tolist())
                       for piece in pieces if piece["name"].startswith("iris")}
    detail.update(finish_materials(pieces,images["face"].shape[:2],portrait.unit,options.ink,plates,redraw))
    if portrait.surface.mesh is not None:
        jaw=next(piece for piece in pieces if piece["name"]=="jaw")
        portrait.surface.mesh.fit_chin(portrait.surface,jaw)
    detail["scalp_cap"]=any(part["name"]=="ScalpCap" for part in pieces)
    detail["pinholes_filled"]={key:c.filled for key,c in contours.items()}
    detail["detached_haze_removed"]={key:c.detached for key,c in contours.items()}
    shafts = [{key:p[key] for key in ("name","x","y","root","tip","fixed","params","travel","region","zone",
                                      "sway","exposure","interior","branch_of","family","arc_length","guide","flex","own_params",
                                      "band","tier","offset","bend_limit","underlap_px","free_end") if key in p}
              for p in pieces if "root" in p]
    attachments = [{key:p[key] for key in ("name","support","anchor")} for p in pieces if "support" in p]
    report = dict(model=name,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  topwear_expected="topwear" in images,creation=options.report(),body_design=design,
                  recovered_eye=next((s for s in "rl" if "wink-"+s in images),None),
                  source_mouth=params["ParamMouthOpenY"][1],
                  cheek_contacts=[k for k in portrait.cheek_contacts if any(piece["name"]==k+"-touch" for piece in pieces)],
                  size=[portrait.w,portrait.h],face=source_box,meshes=len(pieces),parameters=len(params),
                  discarded_overlays=rejected,body_motion=portrait.skeleton.report(),
                  face_surface=portrait.surface.report(),
                  rest_roll=portrait.rest_roll,pose_spec=portrait.pose_spec,raised_arms=sorted(portrait.joints),
                  head_to_canvas=portrait.to_canvas.tolist() if portrait.registration is not None else None,
                  moving_strands=sum(not item["fixed"] for item in shafts),hair=shafts,
                  attachments=attachments,hair_rig_version=31 if plates else 30,hair_power=hair_power,
                  head_detail=detail,plate_check=plate_check,
                  hair_bands=list(dict.fromkeys(p["band"] for p in pieces if "band" in p)),
                  temple_recovery={p["name"]:p["restored_px"] for p in pieces if "restored_px" in p},
                  temple_samples=[pt for piece in pieces for pt in piece.get("samples",[])],
                  curl_weight=portrait.curl_weight,
                  hair_stems=len(portrait.lock_roots),
                  hair_joints=sum(len(item.get("own_params",[])) for item in shafts),
                  bend_spans={"rear" if rear else "front":v for rear,v in portrait.hair_spans.items()},
                  depth_pairs=sorted({p["depth_pair"] for p in pieces if "depth_pair" in p}),
                  hair_profile="twin_tails" if portrait.tails else "loose",
                  scalp=dict(center=[portrait.scalp.x,portrait.scalp.y],
                             radii=[portrait.scalp.rx,portrait.scalp.ry]),
                  tail_knots=portrait.tails.knots if portrait.tails else [],
                  visible_rear_side_share=portrait.rear_share,
                  cast_shadows={p["name"]:p["casts_from"] for p in pieces if "casts_from" in p},
                  layers=[dict(name=p["name"],density=p.get("density",1),origin=[p["x"],p["y"]],
                               group=list(part_path(p)),params=p["params"],body_grid=p.get("body_grid"),
                               hidden=bool(p.get("hidden")),
                               masks=[p["mask"]] if p.get("mask") else p.get("masks",[])) for p in pieces],
                  flow={k:[FLOW[k,j] for j in range(n)] for k,n in GROUPS.items()},
                  dome_height=portrait.dome_height,dome_rise=portrait.dome_rise,
                  fringe_level=portrait.fringe_level,fringe_params=FRINGE_PARAMS)
    if structure:
        report["body_motion"]["structure"]=structure.report(portrait)

    print(f"{len(pieces)} meshes, {len(params)} parameters, {report['moving_strands']} moving strands",flush=True)
    hairline=build_model(out,name,portrait,params,pieces,chains)
    report["rigid_pins"]=list(portrait.pin_mounts)
    if hairline:
        detail["hairline"]=hairline
    report["branch_warps"]={key:{"params":warp["keys"],"cells":warp["dims"].tolist()}
                            for key,warp in portrait.branch_warps.items()}
    for layer,piece in zip(report["layers"],pieces):
        layer["density"]=piece.get("density",1)
        layer["texture"]=piece["texture"]
        layer["independent_sr"]=bool(piece.get("sr") and layer["density"]>1)
        if layer["name"]=="jaw" and "face_base_px" in detail:
            detail["factor"]=layer["density"]
            detail["face_atlas_px"]=[n*layer["density"] for n in detail["face_base_px"]]
    detail["enhanced_layers"]=sum("texels" in p for p in pieces)
    detail["isolated_features"]=sum(row["independent_sr"] for row in report["layers"])
    write(out/"rig.json",report)
    if artwork:
        save_artwork(artwork,name,portrait,pieces)
        write(artwork/"positions.json",report)
    print("Live2D model:",out/(name+".model3.json"))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--name",default="AutoAvatar")
    parser.add_argument("--artwork",type=Path)
    parser.add_argument("--structure",type=Path)
    parser.add_argument("--redraw",type=Path,help="Approved local group redraws for this PSD")
    parser.add_argument("--hair-power",type=int,default=hd.DEFAULT)
    args = parser.parse_args()
    if not args.name.isascii() or not args.name.isalnum():
        parser.error("Use a short ASCII model name with letters and digits only")
    export(args.source,args.output,args.name,args.artwork,args.hair_power,args.structure,args.redraw)
