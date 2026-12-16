"""Detect repeated props crossing from a source crop into its continuation."""
import cv2
import numpy as np


def duplicate(image, placement, head):
    """A single high-contrast, detailed object repeated directly at a join.

    Compare silhouette, relative position, texture and original paint colour.
    Ignore regular trim, buttons and low-detail stripes. No limit is placed
    on the head's position or number of visible limbs.
    """
    if not placement or "original_box" not in placement or head<65:
        return None
    rgba=np.asarray(image)
    x,y,w,h=placement["original_box"]
    seam=y+h
    if seam>=len(rgba)-.08*head or w<.18*head:
        return None
    origin=max(y,seam-round(.93*head))
    strip=rgba[origin:seam+round(.6*head),x:x+w]
    if strip.ndim!=3 or strip.shape[-1]!=4:
        return None
    scale=min(1.,500/head)
    if scale<1.:
        strip=cv2.resize(strip,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    unit=head*scale
    line=(seam-origin)*scale
    r=max(2,round(.013*unit))
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,)*2)
    gray=cv2.cvtColor(strip[:,:,:3],cv2.COLOR_RGB2GRAY)
    fg=strip[:,:,3]>170
    if fg.sum()<.1*unit**2:
        return None
    level=cv2.threshold(gray[fg],0,255,cv2.THRESH_OTSU+cv2.THRESH_BINARY)[0]
    def match(channel):
        mask=cv2.morphologyEx((fg&channel).astype("uint8"),cv2.MORPH_OPEN,kernel)
        _,ids,stats,centres=cv2.connectedComponentsWithStats(mask)
        tiles=[]
        for i,(u,v,a,b,area) in enumerate(stats[1:],1):
            if (area<.019*unit**2 or area>.14*unit**2 or min(a,b)<.125*unit
                    or max(a,b)>.49*unit or min(a,b)<.49*max(a,b) or area<.32*a*b):
                continue
            roi=np.s_[v:v+b,u:u+a]
            tile=cv2.resize(gray[roi],(64,64),interpolation=cv2.INTER_AREA)
            if tile[9:-9,9:-9].std()<29:
                continue
            ink=ids[roi]==i
            colour=strip[roi][ink,:3].mean(0)
            shape=cv2.resize(ink.astype("uint8"),(64,64),interpolation=cv2.INTER_NEAREST)>0
            tiles.append((u,v,a,b,centres[i],colour,shape,tile))
        for u,v,a,b,c,colour,shape,tile in tiles:
            if abs(v+b-line)>.24*b or c[1]>line-.22*b:
                continue
            for l,t,p,q,z,paint,outline,part in tiles:
                if (z[1]<line+.25*q or abs(t-line)>.33*q or abs(z[0]-c[0])>.27*a
                        or not (.72<p/a<1.27 and .72<q/b<1.27)
                        or np.max(np.abs(colour-paint))>23):
                    continue
                iou=(shape&outline).sum()/(shape|outline).sum()
                corr=float(cv2.matchTemplate(tile,part,cv2.TM_CCOEFF_NORMED)[0,0])
                if iou<.61 or corr<.46:
                    continue
                if any(item[4][1]<v and abs(item[4][0]-c[0])<.25*a
                       and abs(item[2]/a-1)<.22 and abs(item[3]/b-1)<.22 for item in tiles):
                    continue
                def bounds(k,j,width,height):
                    return [x+round(k/scale),origin+round(j/scale),round(width/scale),round(height/scale)]
                return dict(original=bounds(u,v,a,b),repeated=bounds(l,t,p,q),
                            overlap=round(float(iou),4),texture=round(corr,4))
    for binary in (gray<=min(136,level),gray>max(level,165)):
        repeated=match(binary)
        if repeated:
            return repeated
    return None
