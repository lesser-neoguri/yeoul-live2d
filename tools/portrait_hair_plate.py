"""Occlusion-aware conditioning of a rear hair cel for local neural redraw.

Body textures live in the source pose. Head textures, including back hair,
live in the level face frame. Compare registered pixels before asking the
image model to replace remnants of the body with new continuous hair.
"""
import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree


def covering_layers(art,info,origin,scale,shape):
    """Rasterise the local body layers in the same space as the rear hair."""
    h,w=shape[:2]
    result=Image.new("RGBA",(w,h))
    mat=info.get("head_to_canvas")
    fabric=("handwear","ClothSleeve","topwear","bottomwear","legwear","footwear",
            "CoatUnderlay","objects","neckwear","AutoProp")
    for layer in info['layers']:
        name=layer['name']
        if layer.get("hidden") or not (name.startswith(fabric) or name in ("neck","jaw","ears-l","ears-r")):
            continue
        x,y=((p-o)*scale for p,o in zip(layer['origin'],origin))
        if (mat is None or not layer.get('body_grid')) and (x>=w or y>=h):
            continue
        d=layer['density']
        path=art/(name+(".hd.png" if d>1 else ".png"))
        if not path.is_file():continue
        with Image.open(path) as im:
            if mat is not None and layer.get('body_grid'):
                # PIL expects output-to-input coordinates. Convert the hair
                # plate's density to this individual part's pixel density.
                transform=np.array(mat,dtype=float)
                transform[:,2]=(transform[:,:2]@np.array(origin)+transform[:,2]-layer['origin'])*d
                transform[:,:2]*=d/scale
                layer_img=im.convert('RGBA').transform(
                    (w,h),Image.Transform.AFFINE,transform.ravel(),Image.Resampling.BILINEAR)
                result.alpha_composite(layer_img)
                continue
            if x+im.width*scale//d<=0 or y+im.height*scale//d<=0:continue
            high=im.convert("RGBA").resize((im.width*scale//d,im.height*scale//d), Image.Resampling.LANCZOS)
        result.alpha_composite(high,(x,y))
    return np.array(result)


def registered_shadows(plate,body,dist,radius):
    """Line evidence survives when segmentation paints a collar under hair
    with a dark wash. Sample in level-head coordinates to compare oriented
    local gradients. Guard pure hair colours and the outer silhouette.
    """
    def oriented(p):
        gray=cv2.cvtColor(p[:,:,:3],cv2.COLOR_RGB2GRAY).astype(np.float32)
        # Matte transitions are genuine contours of the occluding layer.
        gray*=p[:,:,3]/255.
        gray=cv2.GaussianBlur(gray,(0,0),max(.8,.175*radius))
        x=cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3,scale=.125)
        y=cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=3,scale=.125)
        return x,y,cv2.magnitude(x,y)
    a,b,c=oriented(plate)
    x,y,z=oriented(body)
    align=(a*x+b*y)/np.maximum(c*z,1.e-4)
    hair=cv2.erode(plate[:,:,3],np.ones((5,5),np.uint8))>166
    ink=(hair&(c>2.4)&(z>4.5)&(align>.90))
    match=cv2.GaussianBlur(ink.astype(np.float32),(0,0),max(2.,radius*.83))
    tint=(dist>3.1)&(body[:,:,3]>168)&hair
    n,lbl,stats,_=cv2.connectedComponentsWithStats(
        (cv2.GaussianBlur(tint.astype(np.float32),(0,0),max(1.,radius*.45))>.34).astype(np.uint8))
    area=stats[:,4]
    score=np.bincount(lbl[(match>.041)&tint],minlength=n)
    take=(area>3.25*radius**2)&(score>np.maximum(.52*radius**2,.048*area))
    votes=np.bincount(lbl[(match>.061)&(dist>4.7)],minlength=n)
    hues=np.bincount(lbl[dist>8.],minlength=n)
    take&=(votes>np.maximum(.55*radius**2,.026*area))|(hues>.24*area)
    take[0]=False
    return take[lbl]


def occluded(plate,body):
    """Find patches with alien pigment or duplicated visible linework."""
    visible=plate[:,:,3]>120
    figure=body[:,:,3]>55
    span=min(visible.shape)
    radius=max(2,round(.01*span))
    outer=cv2.dilate(figure.astype('uint8'),np.ones((radius*2+1,radius*2+1),'uint8'))>0
    known=(~outer)&(plate[:,:,3]>212)
    if not (outer&visible).any() or known.sum()<max(64,.025*visible.sum()):
        return np.zeros_like(visible)
    # Use only visible hair as the palette. Rare colours seen in front of
    # an arm can be genuine on a multi-coloured wig.
    lab=cv2.cvtColor(plate[:,:,:3],cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[:,:,0]*=.3
    samples=np.unique((lab[known]/4.).round().astype(np.int16),axis=0,return_counts=True)
    palette=samples[0][samples[1]>=max(3,.00015*known.sum())]*4
    if not len(palette):return np.zeros_like(visible)
    overlap=visible&outer
    dist=np.zeros(visible.shape,np.float32)
    dist[overlap]=cKDTree(palette).query(lab[overlap],eps=.2,workers=2)[0]
    rgb=plate[:,:,:3].astype(np.float32)
    matched=cv2.GaussianBlur(rgb-body[:,:,:3],(0,0),1.45)
    match=np.linalg.norm(matched,axis=2)
    seed=overlap&((dist>16.)|((dist>7.5)&(match<41.)&figure)|((dist>4.2)&(match<16.)&figure))
    # Printed dark/light structure shared by two different layers.
    def detail(rgb):
        gray=cv2.cvtColor(rgb[:,:,:3],cv2.COLOR_RGB2GRAY).astype(np.float32)
        return cv2.GaussianBlur(gray,(0,0),.85)-cv2.GaussianBlur(gray,(0,0),3.6)
    a,c=detail(plate),detail(body)
    seed|=(figure&overlap&(match<19.)&(np.minimum(np.abs(a),np.abs(c))>4.)&(a*c>0))
    seed|=registered_shadows(plate,body,dist,radius)
    weight=cv2.GaussianBlur(seed.astype(np.float32),(0,0),max(1.5,radius*.52))
    bad=(weight>.142)&overlap
    n,ids,stats,_=cv2.connectedComponentsWithStats(bad.astype(np.uint8))
    large=stats[:,4]>=max(6.,4.3*radius**2)
    # Small marks on an object (a dish, a microphone, etc.) can be much
    # smaller than a cuff. Require a close local colour match on the *same*
    # foreground instead of admitting all tiny high-contrast specks.
    # A few pixels across, broad blurring dilutes the colour with hair.
    # Accept a direct match only on opaque, originally matching texels.
    exact=(body[:,:,3]>205)&(plate[:,:,3]>205)
    exact[exact]=np.linalg.norm(rgb[exact]-body[exact,:3],axis=1)<16.
    strong=overlap&figure&((match<38.)|exact)&(dist>24.)
    votes=np.bincount(ids[strong],minlength=n)
    large|=votes>=max(6.,.24*radius*radius)
    large[0]=False
    grown=cv2.dilate(large[ids].astype('uint8'),np.ones((radius*2+1,radius*2+1),'uint8'))
    return (grown>0)&(plate[:,:,3]>0)


def underpaint(plate,mask):
    """Fill only occluded colour in the local hair edit prior, keep the matte.

    Normalised convolution at successive scales lets the two sides of a
    hidden patch meet smoothly. An empty valley has zero weight, as does
    every texel of the registered foreground. Never extend the RGB of a
    single dark outline across a sleeve-sized patch.
    """
    if not mask.any():return plate
    coverage=(~mask)&(plate[:,:,3]>160)
    if coverage.sum()<16:return plate
    weight=coverage.astype(np.float32)
    color=plate[:,:,:3].astype(np.float32)*weight[:,:,None]
    levels=[]
    while min(weight.shape)>4:
        color=cv2.pyrDown(color)
        weight=cv2.pyrDown(weight)
        levels.append((color,weight))
        if weight.min()>.075:break
    estimate=np.broadcast_to(np.median(plate[coverage,:3],axis=0).astype(np.float32),
                             color.shape).copy()
    for color,weight in reversed(levels):
        if estimate.shape[:2]!=weight.shape:
            estimate=cv2.pyrUp(estimate,dstsize=weight.shape[::-1])
        amount=np.clip(weight/.32,0.,1.)
        mix=amount*amount*(3.-2.*amount)
        sample=color/np.maximum(1.e-5,weight[:,:,None])
        estimate+=mix[:,:,None]*(sample-estimate)
    if estimate.shape[:2]!=coverage.shape:
        estimate=cv2.pyrUp(estimate,dstsize=coverage.shape[::-1])
    out=plate.copy()
    out[mask,:3]=np.rint(estimate[mask]).clip(0,255).astype(np.uint8)
    return out


def guided(alpha,covered):
    """Control local edit strength on the original canvas, before latent scaling."""
    d=cv2.distanceTransform((alpha>84).astype('uint8'),cv2.DIST_L2,5)
    e=cv2.distanceTransform((alpha<=84).astype('uint8'),cv2.DIST_L2,5)
    level=125
    width=np.clip(.034*min(alpha.shape),16.,36.)
    mask=level+(255-level)*np.clip((d-width/4.)/(.75*width),0.,1.)
    mask=np.maximum(15.,mask-np.clip((e-2.)/width,0.,1.)*level)
    if covered.any():
        # Move the edge prior away from any region that won't be painted hair.
        gap=cv2.distanceTransform((~covered).astype('uint8'),cv2.DIST_L2,5)
        mask=np.maximum(mask,255.*np.clip(2.7-gap/width,0.,1.))
    return Image.fromarray(mask.astype('uint8'))


def fidelity(original,candidate):
    """Check a front lock against the original broad strokes away from its edge."""
    # Aligned, low frequency contrast catches a repaint in a different style
    # without rejecting a more precise outline or an added thin highlight.
    a=original[:,:,:3].astype(np.float32)
    b=candidate[:,:,:3].astype(np.float32)
    shared=((original[:,:,3]>230)&(candidate[:,:,3]>230)).astype(np.float32)
    k=max(1.4,.0075*min(shared.shape))
    weights=cv2.GaussianBlur(shared,(0,0),k)
    compare=(weights>.82)&(shared>0)
    if compare.sum()<24:return {}
    blurred=cv2.GaussianBlur((b-a)*shared[:,:,None],(0,0),k)
    changes=blurred[compare]/weights[compare,None]
    error=np.linalg.norm(changes,axis=1)
    lum=changes.mean(1)
    median=float(np.median(error))
    upper=float(np.percentile(error,90))
    luma=float(np.percentile(np.abs(lum),90))
    if median>21. or upper>48. or luma>26.:
        raise ValueError(f"Front hair shading drift (median {median:.1f}, p90 {upper:.1f})")
    return dict(median_rgb=round(median,2),p90_rgb=round(upper,2),p90_light=round(luma,2))


def clear_new_valleys(original,rgba,bg,width):
    """Decontaminate shadows on paper revealed *inside* a divided lock.

    An entirely opaque highlight is not evidence of a new opening. Require
    the model to actually uncover a small region of the original paint.
    Propagate from this seed through a connected, paper-coloured fringe.
    """
    pigment=original[:,:,3]>209
    holes=pigment&(rgba[:,:,3]<60)
    if holes.sum()<max(6,.22*width**2):
        return None
    n,group,stats,_=cv2.connectedComponentsWithStats(holes.astype(np.uint8))
    anchor=stats[:,4]>=max(6,.22*width**2)
    # A shift of the silhouette at a narrow tip must not sever it. Verify
    # that each new valley extends into previously solid hair on both sides.
    margin=cv2.distanceTransform(pigment.astype(np.uint8),cv2.DIST_L2,5)
    interior=holes&(margin>1.45*width)
    anchor&=np.bincount(group[interior],minlength=n)>=max(4,.10*width**2)
    anchor[0]=False
    if not anchor.any():return None
    solid=np.median(original[pigment,:3],axis=0).astype(np.float32)
    axis=bg-solid
    axis-=axis.mean()
    if np.linalg.norm(axis)<31.:return None
    rgb=rgba[:,:,:3].astype(np.float32)
    paint=(bg-rgb)@axis/(axis@axis)
    shade=(bg-rgb).mean(2)
    # A closish colour alone is too weak, especially for two-tone hair.
    # Demand that the paint was more chromatic before this edit.
    shifted=((rgb-original[:,:,:3])@axis)/(axis@axis)
    fringe=(paint<.57)&(paint>-.25)&(shade<53.)&(shifted>.05)&pigment
    n,lbl,stats,_=cv2.connectedComponentsWithStats((fringe|holes).astype(np.uint8))
    pick=np.bincount(lbl[anchor[group]],minlength=n)>0
    pick[0]=False
    gap=pick[lbl]
    pad=max(1,round(.21*width))
    gap=cv2.dilate(gap.astype(np.uint8),np.ones((2*pad+1,)*2,np.uint8))>0
    bad=gap&pigment&(rgba[:,:,3]>2)&(paint<.61)&(shade<57.)
    good=(paint>.53)&(rgba[:,:,3]>207)&(shade>14.)
    if bad.any() and good.any():
        _,labels=cv2.distanceTransformWithLabels((~good).astype(np.uint8),
            cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
        colors=np.zeros((labels.max()+1,3),np.float32)
        colors[labels[good]]=rgb[good]
        weight=np.maximum(np.clip((paint[bad]-.11)/.48,0.,1.),
                          np.clip((shade[bad]-20.)/36.,0.,1.))
        weight=weight*weight*(3.-2.*weight)
        rgb[bad]+=(1.-weight[:,None])*(colors[labels[bad]]-rgb[bad])
        rgba[bad,:3]=np.rint(rgb[bad]).clip(0,255).astype(np.uint8)
        rgba[bad,3]=np.rint(weight*rgba[bad,3]).astype(np.uint8)
    return gap


def matte_patch(original,rgba,covered,advance,axis,width,opened=None):
    """Locate opaque islands of the flat editing matte inside a lock.

    An editor can paint a solid gray/blue window between two dark outlines.
    Alpha alone cannot distinguish that from a highlight. Require change along
    the actual paper axis, pigment supported elsewhere in the original, and a
    new colour outside the palette. Keep any underpainted body zones excluded.
    """
    base=original[:,:,:3].astype(np.float32)
    new=rgba[:,:,:3].astype(np.float32)
    change=new-base
    distance=np.linalg.norm(change,axis=2)
    error=np.linalg.norm(change-advance[:,:,None]*axis,axis=2)
    solid=original[:,:,3]>224
    if covered is not None:solid&=~covered
    field=(solid&(rgba[:,:,3]>142)&(advance>.13)&(advance<1.16)
            &(distance>27.)&(change.mean(axis=2)>16.)&(error<.35*distance+6.))
    if not field.any():
        return None
    # Estimate the colour distribution away from the suspect island. Keep
    # a naturally painted highlight or stripe even on multi-colour hair.
    known=solid&~field
    if known.sum()<128:return None
    quant=np.rint(base[known]/8.).astype(np.int32)
    key=quant@np.array([1089,33,1],np.int32)
    ix=np.flatnonzero(np.bincount(key)>=max(4,.00038*known.sum()))
    if not len(ix):return None
    samples=np.stack((ix//1089,(ix//33)%33,ix%33),axis=1)*8.
    tree=cKDTree(samples)
    old,now=(tree.query(rgb[field],eps=.12,workers=2)[0] for rgb in (base,new))
    alone=np.zeros_like(field)
    alone[field]=(old<28.)&(now>old+19.)
    strong=alone&(advance>.29)&(distance>64.)&(error<.23*distance+3.)
    if not strong.any():return None
    count,idx,stat,_=cv2.connectedComponentsWithStats(alone.astype(np.uint8))
    area=stat[:,4]
    peaks=np.bincount(idx[strong],minlength=count)
    take=(peaks>=max(5,.32*width**2))&(peaks>.15*area)&(area<.021*solid.sum())
    if opened is not None:
        take[np.unique(idx[opened])]=False
    take[0]=False
    if not take.any():return None
    distance=cv2.distanceTransform((~take[idx]).astype(np.uint8),cv2.DIST_L2,5)
    falloff=np.clip((distance-.25*width)/(.53*width),0.,1.)
    return falloff*falloff*(3.-2.*falloff)


def register_edge(original,rgba,covered,bg):
    """Keep subpixel coverage and original rim ink outside underpainted zones.
    This is applied only *after* the edit passes shape and palette checks.
    """
    alpha=original[:,:,3]
    if min(alpha.shape)<32 or np.count_nonzero(alpha>128)<64:
        return 0
    mask=alpha>186
    width=float(np.clip(.010*min(mask.shape),4.,15.))
    edge=cv2.distanceTransform(mask.astype('uint8'),cv2.DIST_L2,5)
    # Copy RGB as far as the first opaque texel. Inside the lock the new
    # stroke detail takes over with a continuous first derivative.
    t=np.clip((edge-2.)/width,0.,1.)
    t=t*t*(3.-2.*t)
    # The editor sometimes treats a painted shadow between locks as paper.
    # Guard small high-contrast incursions *towards* the paper colour. Keep
    # real highlights (already on the plate) and let wide corrections through.
    base=original[:,:,:3].astype(np.float32)
    new=rgba[:,:,:3].astype(np.float32)
    paper=np.asarray(bg,np.float32)
    dist=paper-base
    advance=np.sum((new-base)*dist,axis=2)/np.maximum(1.,np.sum(dist*dist,axis=2))
    # Weak antialiased fringes may be guarded with coverage alone.
    # Interior edits require additional palette and neighbourhood evidence.
    weak=cv2.erode(alpha,np.ones((7,7),np.uint8))<245
    bright=weak&(alpha>150)&(advance>.42)&((new-base).mean(axis=2)>35.)
    n,ids,stat,_=cv2.connectedComponentsWithStats(bright.astype(np.uint8))
    size=stat[:,4]
    spots=(size>.05*width**2)&(size<.006*mask.sum())
    spots[0]=False
    if spots.any():
        patch=cv2.dilate(spots[ids].astype(np.float32),np.ones((5,5),np.uint8))
        t*=1.-cv2.GaussianBlur(patch,(0,0),1.2)
    if covered is not None and covered.any():
        gap=cv2.distanceTransform((~covered).astype('uint8'),cv2.DIST_L2,5)
        free=np.clip((4.*width-gap)/(2.*width),0.,1.)
        free=free*free*(3.-2.*free)
        t=np.maximum(t,free)
        # Resolve pastel backdrop flecks in the regenerated window using
        # nearby pigment, leaving real dark strokes at full optical weight.
        base_paint=np.median(base[mask],axis=0)
        axis=paper-base_paint
        axis-=axis.mean()
        if np.linalg.norm(axis)>26.:
            ratio=((paper-new)@axis)/(axis@axis)
            line=np.clip(((paper-new).mean(2)-12.)/75.,0.,1.)
            spill=(free>.0)&(ratio<.47)&(line<.87)&(rgba[:,:,3]>5)
            good=(ratio>.64)&(rgba[:,:,3]>209)
            if spill.any() and good.any():
                _,indices=cv2.distanceTransformWithLabels(
                    (~good).astype(np.uint8),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
                lut=np.zeros((indices.max()+1,3),np.float32)
                lut[indices[good]]=new[good]
                pull=np.clip((.47-ratio[spill])/.29,0.,1.)*free[spill]
                solved=new[spill]+pull[:,None]*(lut[indices[spill]]-new[spill])
                rgba[spill,:3]=np.rint(solved).clip(0,255).astype(np.uint8)
                coverage=np.maximum(np.clip((ratio[spill]-.03)/.37,0.,1.),line[spill])
                rgba[spill,3]=np.rint(rgba[spill,3]*(1.-pull*(1.-coverage))).astype(np.uint8)
    opened=clear_new_valleys(original,rgba,paper,width)
    patch=matte_patch(original,rgba,covered,advance,dist,width,opened)
    if patch is not None:
        t*=patch
    if opened is not None:
        gap=cv2.distanceTransform((~opened).astype('uint8'),cv2.DIST_L2,5)
        allow=np.clip(1.-gap/(.55*width),0.,1.)
        t=np.maximum(t,allow*allow*(3.-2.*allow))
    # Composite in premultiplied space. The colour of an empty generated
    # texel must never enter a delicate translucent strand at the boundary.
    np.clip(t,0.,1.,out=t)
    mix=t<.99999
    a=(1.-t[mix])*alpha[mix]
    b=t[mix]*rgba[mix,3]
    result=a+b
    rgb=(original[mix,:3]*a[:,None]+rgba[mix,:3]*b[:,None])/np.maximum(1.e-6,result[:,None])
    rgba[mix,3]=np.rint(result).clip(0,255).astype(np.uint8)
    rgba[mix,:3]=np.rint(rgb).clip(0,255).astype(np.uint8)
    return int(np.count_nonzero(result))
