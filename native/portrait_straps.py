"""Restore narrow garment details before their owners get different deformers."""
import cv2
import numpy as np


def fill_straps(images, ref, depth=None):
    """Find hollow straps whose ink survived the split on both sides.

    A transparent opening in the original, or paint already owned by
    another layer, must stay open. Only borrow pixels from the aligned
    reference inside a short, elongated, mostly enclosed omission.
    """
    if "topwear" not in images or "face" not in images:
        return 0
    shirt=images["topwear"]
    width=cv2.boundingRect((images["face"][:,:,3]>120).astype("uint8"))[2]
    if width<24 or not np.any(ref[:,:,3]<16):
        return 0
    a=shirt[:,:,3]
    covered=np.zeros_like(a)
    for key,layer in images.items():
        if key!="topwear":
            np.maximum(covered,layer[:,:,3],out=covered)
    gaps=(a<40)&(ref[:,:,3]>155)&(covered<130)
    _,labels,stats,_=cv2.connectedComponentsWithStats(gaps.astype("uint8"))
    radius=max(1,round(.016*width))
    kernel=np.ones((2*radius+1,)*2,np.uint8)
    total=0
    for i,(x,y,w,h,area) in enumerate(stats[1:],1):
        if (area<max(16,.0025*width**2) or min(w,h)>.29*width or
                not .14*width<max(w,h)<.92*width or min(w,h)<3):
            continue
        box=np.s_[max(y-radius,0):y+h+radius,max(x-radius,0):x+w+radius]
        hole=labels[box]==i
        yy,xx=np.nonzero(hole)
        lo,hi=np.linalg.eigvalsh(np.cov([xx,yy]))
        if hi<6*max(lo,1):
            continue
        grown=cv2.dilate(hole.astype("uint8"),kernel)>0
        rim=grown&~hole
        if (not rim.any() or np.mean(a[box][rim]>23)<.69 or
                np.mean(a[box][rim]>100)<.18):
            continue
        # Work through the antialiased hollow outline, stopping at
        # neighbouring skin and at the actual outside contour.
        fill=grown&(covered[box]<130)&(ref[box][:,:,3]>a[box])
        shirt[box][fill]=ref[box][fill]
        total+=int(fill.sum())
        # Where the returning end disappears behind an arm, a model can
        # leave a second pale hook underneath. Follow the measured arm
        # contour only on the end of this same strip, preserving the clasp.
        if h>1.5*w:
            reach=max(2,round(.068*width))
            end=np.s_[y+h-h//3:y+h+reach,max(0,x-reach):x+w+reach]
            link=cv2.dilate((labels[end]==i).astype("uint8"),
                            np.ones((2*reach+1,)*2,np.uint8))>0
            for key in ("handwear-r","handwear-l","handwear"):
                if key not in images:
                    continue
                arm=images[key][end]
                alpha=a[end]
                sleeve=arm[:,:,3].astype(np.float32)/255.
                covered_end=link&(alpha>0)&(sleeve>.2)
                if not covered_end.any():
                    continue
                diff=cv2.absdiff(shirt[end],ref[end])[:,:,:3].max(2).astype(float)
                error=cv2.absdiff(arm,ref[end])[:,:,:3].max(2).astype(float)
                hidden=covered_end&(sleeve>.8)&(error+12<diff)
                if hidden.sum()>=max(4,.014*area):
                    alpha[covered_end]=np.rint(alpha[covered_end]*(1.-sleeve[covered_end]))
                    if depth is not None:
                        _under_sleeve(depth,end,shirt,fill,box,hidden,images[key][:,:,3],width)
    return total


def _under_sleeve(depth,end,shirt,fill,box,hidden,sleeve,width):
    """Continue the strap behind the cuff for the arm's range of motion."""
    yy=np.flatnonzero(hidden.any(axis=1))
    paint=shirt[box][fill,:3]
    if not len(paint):
        return
    color=np.median(paint,axis=0)
    # Extend along the return behind the sleeve, never across a clear gap.
    left=bool(sleeve[end][:,0].mean()>sleeve[end][:,-1].mean())
    edges=[np.flatnonzero(hidden[row])[-1 if left else 0] for row in yy]
    # Keep the fold inside the solid strap. Translucent fringe below
    # the last opaque row should not seed a square tab at the seam.
    root=cv2.dilate((shirt[:,:,3]>100).astype("uint8"),
                    np.ones((1,2*max(2,round(width*.035))+1),np.uint8))
    solid=yy[root[end][yy,edges]!=0]
    if len(solid)<max(3,.044*width):
        return
    start,stop=solid.min(),solid.max()+1
    reach=round(.15*width)
    arm=depth.get("strap_underlap")
    if arm is None:
        arm=depth["strap_underlap"]=np.zeros_like(shirt)
    for row,edge in enumerate(np.interp(np.arange(start,stop),yy,edges),start):
        y=end[0].start+row
        x=end[1].start+round(edge)
        cols=x+(-1 if left else 1)*np.arange(-2,reach+1)
        cols=cols[(cols>=0)&(cols<shirt.shape[1])]
        hidden_cols=np.flatnonzero(sleeve[y,cols]>126)
        if not len(hidden_cols) or hidden_cols[0]>3:
            continue
        breaks=np.flatnonzero(np.diff(hidden_cols)>1)
        if len(breaks):
            hidden_cols=hidden_cols[:breaks[0]+1]
        cols=cols[hidden_cols]
        cols=cols[shirt[y,cols,3]<100]
        arm[y,cols,:3]=color*(.65 if row in (start,stop-1) else 1.)
        arm[y,cols,3]=255


def sleeve_ties(images, rear, reference, extra, unit, registration=None):
    """Transfer fine tails emerging from a sleeve bow out of the hair rig.

    Test ownership on the original canvas. A strand travelling alongside
    an arm must start at a confirmed cuff and return to that same arm.
    Only the cut in the rear hair needs the head's roll transform.
    """
    moved={}
    for side,key in (("L","handwear-r"),("R","handwear-l")):
        cuffs=[(item,layer) for item,layer in extra if item["anchor"]=="cuff"+side
               and item.get("group")=="Dress"]
        if not cuffs or key not in images:
            continue
        arm=images[key][:,:,3]>76
        distance=cv2.distanceTransform((~arm).astype("uint8"),cv2.DIST_L2,5)
        inside=np.maximum.accumulate(arm,axis=1) if side=="L" else (
            np.maximum.accumulate(arm[:,::-1],axis=1)[:,::-1])
        # Use the complete original stroke to find both endpoints. The
        # separated rear plate often loses the faint half beside the arm.
        near=(~inside)&(distance<.85*unit)&(reference[:,:,3]>14)
        joined=cv2.morphologyEx(near.astype("uint8"),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        _,labels,stats,_=cv2.connectedComponentsWithStats(joined)
        for i,(x,y,w,h,area) in enumerate(stats[1:],1):
            if (not .49*unit<h<2.6*unit or w>1.22*unit or
                    not 1.<area/h<.17*unit or w<.11*unit):
                continue
            ys,xs=np.nonzero((labels==i)&near)
            if not len(ys) or np.mean(rear[ys,xs,3]>14)<.15:
                continue
            top=ys<y+.27*unit
            end=ys>y+h-.35*unit
            if (not top.any() or not end.any() or distance[ys[end],xs[end]].min()>.1*unit
                    or distance[ys,xs].max()>.81*unit):
                continue
            def separation(cuff):
                a=cuff[1][:,:,3]
                dist=cv2.distanceTransform((a<50).astype("uint8"),cv2.DIST_L2,5)
                return dist[ys[top],xs[top]].min()
            gap,(item,layer)=min(((separation(c),c) for c in cuffs),key=lambda q:q[0])
            if gap>.21*unit:
                continue
            # Include the faint antialiased edge, but never the arm itself.
            halo=cv2.dilate((labels==i).astype("uint8"),np.ones((3,3),np.uint8))>0
            take=halo&~inside&(reference[:,:,3]>0)
            for _,other in cuffs:
                if other is not layer:
                    take &= other[:,:,3]<25
            paint=take&(reference[:,:,3]>layer[:,:,3])
            if not paint.any():
                continue
            layer[paint]=reference[paint]
            cut=(halo&~inside).astype("uint8")
            if registration is not None:
                cut=cv2.warpAffine(cut,registration,cut.shape[::-1],flags=cv2.INTER_NEAREST)
            images["back hair"][cut>0,3]=0
            moved[item["name"]]=moved.get(item["name"],0)+int(paint.sum())
    return moved
