"""Reproject an isolated accessory's own artwork into its final texture.

Keep sub-pixel ink when registering tall originals into the smaller rig grid.
The viewport and the atlas have different sampling rates. Neither needs to
use an already downsampled composite as its source.
"""
import cv2
import numpy as np
from PIL import Image


def register(src, matrix, size):
    """Premultiplied affine with an antialiasing prefilter for reductions."""
    im=Image.fromarray(src).convert("RGBa")
    scale=np.linalg.norm(matrix[:2,0])
    if .001<scale<.93:
        w,h=im.size
        small=tuple(max(1,round(n*scale)) for n in (w,h))
        im=im.resize(small,Image.Resampling.LANCZOS)
        matrix=matrix @ np.diag([w/small[0],h/small[1],1.])
    return np.array(im.transform(size,Image.Transform.AFFINE,
            cv2.invertAffineTransform(matrix).ravel(),Image.Resampling.BICUBIC).convert("RGBA"))


def sampling(info):
    if info is None:
        return 1.
    return min(4.,1./max(1e-6,np.linalg.norm(info[1][:2,0])))


def sample(piece,info):
    """Use an approved, registered cut. Respect later occlusion and rim splits."""
    cut=piece["rgba"]
    h,w=cut.shape[:2]
    ratio=min(sampling(info),1800/max(h,w),np.sqrt(1600000/(w*h)))
    if ratio<1.18:
        return cut
    file,mat=info
    W,H=round(w*ratio),round(h*ratio)
    local=np.array([[w/W,0,piece["x"]],[0,h/H,piece["y"]],[0,0,1.]])
    inv=cv2.invertAffineTransform(mat) @ local
    # Crop in the source frame first. Loading a full-body RGBA image for
    # each earring would otherwise dominate a high-resolution rebuild.
    corners=np.array([[0,0,1],[W,0,1],[W,H,1],[0,H,1]]) @ inv.T
    lo=np.floor(corners.min(axis=0)).astype(int)-4
    hi=np.ceil(corners.max(axis=0)).astype(int)+4
    with Image.open(file) as im:
        if np.any(lo>=im.size) or np.any(hi<=0):
            return cut
        region=im.crop((*lo,*hi)).convert("RGBa")
    inv[:,2]-=lo
    raw=np.array(region.transform((W,H),Image.Transform.AFFINE,inv.ravel(),
                                  Image.Resampling.BICUBIC).convert("RGBA"))
    # The alpha of a split may be deliberately smaller than the original.
    # Multiply by its ownership fraction only where support was actually
    # removed. Never send the same full cut to both sides of a depth seam.
    a=cut[:,:,3].astype(np.float32)
    coverage=cv2.resize(raw[:,:,3],(w,h),interpolation=cv2.INTER_AREA).astype(np.float32)
    remove=np.clip((coverage-a-14.)/38.,0.,1.)
    own=1.-remove*(1.-a/np.maximum(1.,coverage))
    own[(a==0)&(coverage>18)]=0.
    factor=cv2.resize(own,(W,H),interpolation=cv2.INTER_LINEAR)
    # Keep a completely removed region transparent even after interpolation.
    support=cv2.dilate((a>0).astype("uint8"),np.ones((3,3),np.uint8))
    factor*=cv2.resize(support,(W,H),interpolation=cv2.INTER_NEAREST)
    raw[:,:,3]=np.rint(raw[:,:,3]*np.minimum(1.,factor)).astype(np.uint8)
    return raw
