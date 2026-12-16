"""Repair broken lines confined to the texture of an individual facial feature."""
import cv2
import numpy as np


def lash_crease(paint):
    """Link small separated runs only when they trace a common upper fold."""
    h,w=paint.shape[:2]
    if w<48 or h<12:
        return 0
    alpha=paint[:,:,3]
    _,lab,stat,_=cv2.connectedComponentsWithStats(np.uint8(alpha>53))
    if len(stat)<4:
        return 0
    main=1+stat[1:,4].argmax()
    x,y,d,_,area=stat[main]
    if d<.60*w or area<.012*d*d:
        return 0
    heavy=lab==main
    bottom=h-1-heavy[::-1].argmax(0)
    cols=np.arange(w)
    region=heavy.any(0)&(cols>x+.075*d)&(cols<x+.93*d)
    if region.sum()<.45*d:
        return 0
    # The uninterrupted lower edge of the upper lash gives the fold
    # its curvature. A cut through the brow is not a reliable guide.
    u=(cols-x)/d-.5
    guide=np.polyval(np.polyfit(u[region],bottom[region],2),u)
    if np.abs(guide[region]-bottom[region]).mean()>.044*d:
        return 0
    k=np.arange(len(stat))
    small=(k>0)&(k!=main)&(stat[:,2]<.226*d)&(stat[:,4]<.04*area)
    iy,ix=np.where(small[lab]&region[None,:])
    dist=(guide[ix]-iy)/d
    good=(dist>.045)&(dist<.26)
    if good.sum()<max(4,.06*d):
        return 0
    iy,ix,dist=iy[good],ix[good],dist[good]
    if np.unique(ix).size<max(4,.08*d):
        return 0
    strength=alpha[iy,ix].astype(float)
    # Select one curve, even in a double eyelid. Each column votes once.
    weights=np.minimum(1.,strength/164.)/np.bincount(ix)[ix]
    base=np.median(dist)
    slope=0.
    for _ in range(4):
        score=weights/np.hypot(1.,(dist-base-slope*u[ix])/.014)**2
        slope,base=np.polyfit(u[ix],dist,1,w=np.sqrt(score))
        slope=np.clip(slope,-.15,.15)
        base=np.average(dist-slope*u[ix],weights=score)
    match=np.abs(dist-base-slope*u[ix])<.022
    linked=np.unique(lab[iy[match],ix[match]])
    xs=np.unique(ix[match])
    if len(linked)<3 or len(xs)<.095*d or np.ptp(xs)<.20*d or np.max(np.diff(xs))>.22*d:
        return 0
    arc=guide-d*(base+slope*u)
    # Do not trace a second line through an existing separation or
    # darken the main contour. Only replace the disconnected fragments.
    # A spot meeting the path only at its corner may be deliberate ink.
    if match.sum()<.60*np.count_nonzero(np.isin(lab,linked)):
        return 0
    keep=(lab>0)&~np.isin(lab,linked)
    orig=np.isin(lab,linked)
    radius=max(1,int(round(.012*d)))
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(radius*2+1,)*2)
    update=cv2.dilate(orig.astype(np.uint8),kernel).astype(bool)&~keep
    xx=cols[None,:]
    yy=np.arange(h)[:,None]
    taper=np.clip((np.minimum(xx-xs[0],xs[-1]-xx)+.036*d)/(.089*d),0.,1.)
    offset=(yy-arc[None,:])/np.hypot(1.,np.gradient(arc))
    line=np.exp(-.5*(offset/max(.66,.0048*d))**2)*taper
    hot=orig&(alpha>=np.percentile(alpha[orig],65))
    pigment=np.median(paint[:,:,:3][hot],axis=0)
    if np.mean(pigment)>205:
        return 0
    a=np.clip(np.percentile(alpha[orig],76),90,183)
    line=np.where((line>.02)&~keep,line*a,0.)
    alpha[update]=0
    add=line>alpha
    alpha[add]=line[add]
    paint[:,:,:3][add]=pigment
    return len(linked)


def bridge_strand(paint,unit):
    """Reconnect interrupted narrow tufts inside *one* moving hair layer.

    A speck can be evidence of a real stroke. Require two thin, opposed
    continuations of matching colour. Never span a gap between solid walls.
    """
    h,w=paint.shape[:2]
    alpha=paint[:,:,3]
    if unit<27 or min(w,h)<10:
        return 0
    count,labels,stats,centers=cv2.connectedComponentsWithStats(np.uint8(alpha>=49))
    if count<=2:
        return 0
    radius=int(np.clip(.146*unit,9,74))
    width=np.clip(.020*unit,2.75,9)
    area=stats[:,4]
    islands=(area<max(12.,(.038*unit)**2))&(stats[:,2:4].max(1)<.067*unit)
    roots=(area>=max(.004*unit**2,32.))&~islands
    roots[0]=islands[0]=False
    if not roots.any() or not islands.any() or islands.sum()>60:
        return 0
    angles=np.arange(72)*np.pi/72.
    direction=np.stack((np.cos(angles),np.sin(angles)),1)
    normal=np.stack((-direction[:,1],direction[:,0]),1)
    run=max(4,round(.028*unit))
    depth=radius+run
    ray=np.arange(1,depth+1)
    probe=direction[:,None,:]*ray[None,:,None]
    delta=normal[:,None,:]*width
    offsets=np.stack([probe,probe+delta,probe-delta],0)
    offsets=np.stack([offsets,-offsets])
    linked=0
    addressed=set()
    for i in np.flatnonzero(islands):
        if i in addressed: continue
        cx,cy=centers[i]
        inset=depth+int(np.ceil(width))+2
        l=max(0,int(cx)-inset);t=max(0,int(cy)-inset)
        crop=np.s_[t:int(cy)+inset+1,l:int(cx)+inset+1]
        lab=labels[crop]
        a=alpha[crop]
        island=lab==i
        yy,xx=np.where(island)
        if not len(yy) or a[island].max()<83 or not roots[lab].any():
            continue
        pos=offsets+np.array([cx-l,cy-t])
        uv=pos.reshape(-1,depth,2).astype(np.float32)
        src=np.where(roots[lab],a,0).astype(np.float32)
        samp=cv2.remap(src,uv,None,cv2.INTER_LINEAR).reshape(pos.shape[:-1])/255.
        brightness=samp[:,0]
        flank=samp[:,1:].max(1)
        line=brightness*(1.-flank)
        sums=np.cumsum(np.pad(line,((0,0),(0,0),(1,0))),axis=2)
        evidence=(sums[:,:,run:]-sums[:,:,:-run])/run
        score=evidence-.13*np.arange(evidence.shape[-1])/radius
        both=score.max(-1)
        j=(both.min(0)+.35*both.mean(0)).argmax()
        if min(both[:,j])<.42:
            continue
        starts=score[:,j].argmax(1)
        if np.sum(starts)>1.42*radius or np.sum(starts)<.26*run:
            continue
        rgb=paint[crop][:,:,:3]
        anchors=[]
        for k,start in enumerate(starts):
            ids=np.arange(start,start+run)
            ok=brightness[k,j,ids]>.36
            if ok.sum()<3:break
            q=pos[k,0,j,ids[ok]]
            chunk=np.rint(q).astype(int)
            u,v=chunk.T
            if min(u)<0 or min(v)<0 or max(u)>=lab.shape[1] or max(v)>=lab.shape[0]:break
            shade=np.median(rgb[v,u],axis=0)
            anchors.append((np.mean(q,0),shade))
        if len(anchors)!=2:continue
        (p1,col1),(p2,col2)=anchors
        tone=np.median(rgb[island],0)
        if np.mean(abs(col1-col2))>47 or np.mean(abs(.5*(col1+col2)-tone))>50:
            continue
        # Match this fragment's measured ink width and the premultiplied
        # colours of both ends. Taper the gap into the two existing strokes.
        vector=direction[j]
        across=normal[j]
        x0=(p1+p2)*.5
        dist=np.linalg.norm(p1-p2)
        spread=np.ptp((np.column_stack((xx,yy))-x0)@across)+.8
        thick=np.clip(.415*spread,.7,.422*width)
        y,x=np.ogrid[:lab.shape[0],:lab.shape[1]]
        u=(x-x0[0])*vector[0]+(y-x0[1])*vector[1]
        v=(x-x0[0])*across[0]+(y-x0[1])*across[1]
        along=np.clip((.5*dist+1.-abs(u))/(.6*run),0.,1.)
        radius_px=thick*(.87+.20*abs(u)/dist)
        coverage=along*np.clip((radius_px+.83-abs(v))/1.49,0.,1.)*np.percentile(a[island],93)
        add=coverage>a.astype(np.float32)+3.
        if not add.any():continue
        tone=(.5+u[add,None]/dist)*col1+(.5-u[add,None]/dist)*col2
        rgb[add]=np.clip(tone,0.,255.)
        a[add]=coverage[add]
        addressed.update(np.unique(lab[coverage>61]))
        linked+=1
    return linked


def support_fine_ink(paint,unit,source=None):
    """Retain a thin stroke through filtering at full-body preview scale.

    A long tip may be connected at low opacity but split off at mid
    opacity. Require an existing pigment path to a substantial root on
    this *same* mesh. Do not add any coverage to clear texels.
    """
    alpha=paint[:,:,3]
    if unit<40 or min(alpha.shape)<8:
        return 0
    n,ids,stats,_=cv2.connectedComponentsWithStats((alpha>=135).astype("uint8"))
    if n<3:
        return 0
    span=stats[:,2:4].max(1)
    area=stats[:,4]
    tips=(span>.24*unit)&(area<.045*unit*span)&(area>span)
    roots=(area>.05*unit**2)&~tips
    tips[0]=roots[0]=False
    if not tips.any() or not roots.any():
        return 0
    _,faint=cv2.connectedComponents((alpha>52).astype("uint8"))
    attached=np.unique(faint[roots[ids]])
    weak=tips[ids]&np.isin(faint,attached)
    if not weak.any():
        return 0
    reach=cv2.distanceTransform((~weak).astype("uint8"),cv2.DIST_L2,5)
    core=cv2.distanceTransform((alpha>40).astype("uint8"),cv2.DIST_L2,5)
    # Avoid a hard ring at the join. Retain the translucent edge and
    # taper to the original alpha in thick paint and at the trailing tip.
    width=np.clip(unit*.016,1.5,7.)
    root_gap=cv2.distanceTransform((~roots[ids]).astype("uint8"),cv2.DIST_L2,5)
    bridge=np.clip(7.-(reach+root_gap)/width,0.,1.)*(alpha<135)
    weight=np.maximum(bridge,np.clip(1.-reach/(3*width),0.,1.))*np.clip(2.-core/width,0.,1.)
    weight*=np.clip((alpha.astype(np.float32)-25.)/55.,0.,1.)
    weight*=np.isin(faint,attached)
    changed=weight>.001
    if source is not None and source.size:
        # A pale matte can bleach a one-pixel line even when the strand
        # survives. Read through premultiplied alpha on that same stroke,
        # away from opaque skin, sleeves, and adjacent broad hair.
        shape=alpha.shape[::-1]
        evidence=source.astype(np.float32)
        evidence[:,:,:3]*=evidence[:,:,3:]
        local=cv2.resize(evidence,shape,interpolation=cv2.INTER_LINEAR)
        confidence=local[:,:,3]
        rgb=local[:,:,:3]/np.maximum(1.,confidence[:,:,None])
        thin=(confidence>62)&(confidence<207)&changed
        delta=rgb[thin]-paint[thin,:3]
        similar=(np.ptp(delta,axis=1)<52)&(delta.mean(1)<-12)
        amount=weight[thin]*similar
        paint[thin,:3]=np.rint(paint[thin,:3]+amount[:,None]*delta).clip(0,255)
    a=alpha[changed].astype(np.float32)/255.
    alpha[changed]=np.rint(255*(1-(1-a)**(1+2.1*weight[changed])))
    return int(changed.sum())


def mend_locks(pieces,unit):
    """Use final isolated texels, including recuts and restored backing."""
    repaired={}
    for p in pieces:
        key=p["name"]
        if not key.startswith(("FrontHair","BackHair")) or not key[-1].isdigit():
            continue
        tex=p.get("texels",p["rgba"])
        n=bridge_strand(tex,unit*p.get("density",1))
        if n:
            repaired[key]=n
    return repaired
