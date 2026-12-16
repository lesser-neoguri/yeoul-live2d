"""Material-aware separation of a registered hair clip or layered ribbon."""
import cv2
import numpy as np


def trim_spill(cut,source,bare):
    """Remove a strip of background that is connected through a head ornament mask."""
    if source.shape!=cut.shape or bare.shape!=cut.shape or cut.shape[-1]!=4:
        return 0
    x,y,w,h=cv2.boundingRect((cut[:,:,3]>0).astype('uint8'))
    if min(w,h)<10:
        return 0
    pad=max(3,min(11,round(min(w,h)*.04)))
    sl=np.s_[max(0,y-pad):y+h+pad,max(0,x-pad):x+w+pad]
    aa=cut[sl][:,:,3]
    dominant=aa>85
    count=int(dominant.sum())
    if count<32 or w*h>4_800_000:
        return 0
    obs=source[sl][:,:,3]>105
    real=bare[sl][:,:,3]>123
    src=source[sl][:,:,:3].astype(np.float32)
    bg=bare[sl][:,:,:3].astype(np.float32)
    # Learn the hidden material's local tint from its registered paint.
    # A dark stroke, bright filigree and the centre of a multicolour
    # accessory must not be mistaken for neighbouring hair.
    def tone(c):
        return c-c.mean(axis=2,keepdims=True)
    def norm(c):
        return np.sqrt(np.sum(c*c,axis=2))
    a=tone(src)
    b=tone(bg)
    na=norm(a)
    nb=norm(b)
    error=norm(a-b)
    hue=(a*b).sum(2)/np.maximum(1.,na*nb)
    lerr=abs((src-bg).mean(axis=2))
    stable=obs&real
    agree=stable&(lerr<65)&(hue>.875)&(error<10.+.38*nb)&(na>9)&(nb>10)
    reliable=agree&(hue>.93)&(lerr<39)&(error<6.+.26*nb)
    # A region is background only if that colour can actually be traced
    # outside this cut. This protects inset gems with the hair's hue.
    disk=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))
    boundary=cv2.dilate(dominant.astype('uint8'),disk)>0
    near=cv2.dilate(boundary.astype('uint8'),disk)>0
    connected=(near&agree).astype('uint8')
    n,labels,stats,_=cv2.connectedComponentsWithStats(connected)
    if n<=1:
        return 0
    actual=np.bincount(labels[dominant],minlength=n)
    conf=np.bincount(labels[dominant&reliable],minlength=n)
    link=np.bincount(labels[~dominant&agree],minlength=n)
    remove=(actual>=max(8,.00012*count))&(conf>.40*actual)&(link>=np.maximum(4,.46*np.sqrt(actual)))
    remove[0]=False
    if not remove.any():
        return 0
    trim=remove[labels]&(aa>0)
    # Keep narrow ribbons and black hairpin outlines connected across
    # a bright highlight, even when their hue is close to the hair.
    strength=np.clip((.81-hue)/.31,0.,1.)*np.clip((na-10.)/14.,0.,1.)
    other=(strength>.65)&dominant
    scale=min(7,max(2,int(np.sqrt(count)*.041)))
    band=cv2.dilate(other.astype('uint8'),disk,iterations=scale)>0
    trim &= ~((hue<.955)&band)
    # Never discard an entire accessory just because its shade matches a
    # hairstyle. There must be a coherent second, contrasting material.
    if trim.sum()>.62*count:
        return 0
    intact=dominant&~trim
    body=cv2.erode(intact.astype("uint8"),disk)>0
    contrast=(error>23)|(lerr>52)|~real
    if (body&contrast).sum()<max(5,.15*count):
        return 0
    # Extend over a shade of the same hair even where the newly drawn
    # plate has different lighting. A sufficiently distinct coherent
    # colour is required on both sides of the boundary.
    unit=a/np.maximum(na[:,:,None],1.)
    dist=cv2.distanceTransform((~trim).astype("uint8"),cv2.DIST_L2,5)
    spill=unit[trim&reliable]
    paint=unit[body&(na>22)&(dist>2.4)]
    if len(spill)>15 and len(paint)>25 and count<.016*min(cut.shape[:2])**2:
        ink=np.median(spill,axis=0)
        cloth=np.median(paint,axis=0)
        hair_match=unit@ink
        pin_match=unit@cloth
        distinct=np.linalg.norm(ink-cloth)>.65 and (paint@cloth>.82).mean()>.63
        if distinct and (spill@ink>.85).mean()>.67:
            # Connected tints may include picked-up shadows or highlights.
            core=(pin_match>.84)&(hair_match<pin_match-.09)&(na>12)&dominant
            proximity=cv2.distanceTransform((~core).astype("uint8"),cv2.DIST_L2,5)
            keep=(proximity<1.5)|((proximity<3.2)&(pin_match>hair_match))
            trim |= (hair_match>.92)&(na>7)&(pin_match<hair_match-.2)&(dist<9.)&obs&(aa>0)
            trim &= ~keep
            band|=keep
    loose=cv2.dilate(trim.astype("uint8"),disk)>0
    trim |= loose&agree&~band&(aa>0)
    # Follow the same streak through shaded pixels and specular highlights.
    # The two colour models are trained separately per registered cut.
    reach=np.clip(np.sqrt(trim.sum())*.32,1.8,14.)
    distance=cv2.distanceTransform((~trim).astype("uint8"),cv2.DIST_L2,5)
    seed=dominant&((distance>=reach)|((hue<.61)&(na>20)&(lerr>12))|(band&(hue<.84)&(na>18)))
    if (seed&~trim).sum()>=10 and trim.sum()>max(19,.009*count):
        state=np.zeros_like(aa)
        state[aa>0]=cv2.GC_PR_FGD
        state[(aa>0)&(distance<=reach)&real&((hue>.75)|(lerr<44))]=cv2.GC_PR_BGD
        state[trim|~obs]=cv2.GC_BGD
        state[seed&~trim]=cv2.GC_FGD
        try:
            cv2.grabCut(src.astype("uint8"),state,None,None,None,3,cv2.GC_INIT_WITH_MASK)
        except cv2.error:
            return 0
        refine=trim|((state&1)==0)&(aa>0)&(distance<reach)&stable&~(band&(hue<.92)&(na>14))
        if refine.sum()<min(.76*count,2.4*trim.sum()):
            trim=refine
    elif trim.sum()<max(10,.0025*count):
        return 0
    n,ids,stats,_=cv2.connectedComponentsWithStats(((aa>68)&~trim).astype("uint8"))
    for i,(xx,yy,ww,hh,area) in enumerate(stats[1:],1):
        if area>min(90,.02*count):
            continue
        take=ids==i
        if (distance[take]<reach).mean()>.87 and (distance[take]<3).mean()>.22:
            trim|=cv2.dilate(take.astype("uint8"),disk)>0
    trim &= (aa>0)&~(band&(na<17))
    # Never open the tiny dark knot between the loops of a bow. Reject
    # doubtful damage to a contrasting detail in a crowded ornament.
    edge=cv2.distanceTransform((~trim&dominant).astype("uint8"),cv2.DIST_L2,5)
    join=cv2.morphologyEx((edge>1.).astype("uint8"),cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))>0
    trim &= ~(join&((na<16)|(lerr>69)))
    if (dominant&trim).sum()>.70*count or trim.sum()<max(10,.006*count):
        return 0
    # One subpixel coverage step on the accessory side. Never carry a
    # coloured halo from the rejected material out onto the moving piece.
    coverage=cv2.GaussianBlur((~trim).astype(np.float32),(3,3),.53)
    aa[trim]=0
    aa[:]=np.rint(aa*coverage)
    return int(trim.sum())


def finish_contact(layer,source,base,coverage):
    """Restore exposed ink that belongs to a removable piece.

    Work on the *registered final* bare plate. An occluding tip outside
    that base rides the accessory only if it is physically connected to
    the mask, separate from the bare silhouette and touches the exterior.
    Inside the figure, allow repairs only across short, enclosed cuts in
    which the two paintings clearly disagree.
    """
    if layer.shape!=source.shape or layer.shape!=base.shape or coverage.shape!=base.shape[:2]:
        return {}
    x,y,w,h=cv2.boundingRect(layer[:,:,3])
    count=np.count_nonzero(layer[:,:,3]>128)
    if count<max(280,.008*min(coverage.shape)**2):
        return {}
    scale=np.sqrt(count)
    reach=int(np.ceil(.18*scale))
    box=np.s_[max(0,y-reach):y+h+reach,max(0,x-reach):x+w+reach]
    out=layer[box]
    src=source[box]
    under=base[box]
    occupied=coverage[box]
    alpha=out[:,:,3]
    mask=alpha>128
    def distance(m):
        return cv2.distanceTransform((~m).astype("uint8"),cv2.DIST_L2,5)
    d=distance(mask)
    near=(d<.164*scale)
    lost=(under[:,:,3]<78)&(src[:,:,3]>148)&(occupied<134)&near
    error=cv2.absdiff(src[:,:,:3],under[:,:,:3]).max(axis=2)
    cut=(under[:,:,3]>219)&(src[:,:,3]>190)&(occupied<75)&(d<.105*scale)&(error>50)
    margin=max(2,min(6,round(.011*scale)))
    rim=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*margin+1,)*2)
    attached=np.zeros_like(mask)
    crossing=np.zeros_like(mask)
    outside=distance(src[:,:,3]<84)
    backing=distance(under[:,:,3]>155)
    for boundary,group,keep in ((True,lost,attached),(False,cut,crossing)):
        _,ids,stats,_=cv2.connectedComponentsWithStats(group.astype("uint8"))
        for i,(l,t,a,b,area) in enumerate(stats[1:],1):
            if area<max(6,.0001*count) or area>.072*count or max(a,b)>.64*scale:
                continue
            sl=np.s_[max(0,t-margin):t+b+margin,max(0,l-margin):l+a+margin]
            m=ids[sl]==i
            edge=(cv2.dilate(m.astype("uint8"),rim)>0)&~m
            if not edge.any() or d[sl][m].min()>1.6:
                continue
            border=(d[sl][edge]<2.).mean()
            if boundary:
                if border<.29 or (outside[sl][edge]<2.).mean()<.09:
                    continue
                if backing[sl][m].min()<max(2.,.014*scale) or (d[sl][m]>.15*scale).any():
                    continue
            else:
                if border<.69 or area<.0008*count or area>.018*count:
                    continue
                if max(a,b)>.18*scale or min(a,b)*3.<max(a,b):
                    continue
                # A wide, open notch can still have three sides of
                # matching ink. Leave the exposed backing visible when
                # the notch opens into a larger dissimilar area.
                if (d[sl][edge]>max(3.,.04*scale)).any():
                    continue
                if d[sl][m].max()>max(4.,.044*scale):
                    continue
            keep[sl]|=m
    if attached.sum()+crossing.sum()>.14*count:
        return {}
    free=(occupied<=alpha)|(occupied<25)
    signs=distance(attached)
    tips=(signs<=margin)&(backing>margin)&free&(src[:,:,3]>0)
    # An internal crossing needs no outward expansion into a moving
    # strand. Fade inside the supported colour transition.
    cut_dist=distance(crossing)
    gain=np.clip((margin+1.-cut_dist)/margin,0.,1.)*free*(under[:,:,3]>180)
    gain[tips]=1.
    add=np.rint(src[:,:,3]*gain)
    extend=add>alpha
    if not extend.any():
        return {}
    out[extend,:3]=src[extend,:3]
    alpha[extend]=add[extend]
    occupied[extend]=np.maximum(occupied[extend],alpha[extend])
    return dict(exterior_px=int(np.sum(extend&tips)),crossing_px=int(np.sum(extend&~tips)))


def finish_headwear(folder,parts,source):
    """Reconcile visible tips after both hair and hand edits have finished."""
    from PIL import Image
    heads=[part for part in parts if part["role"]=="head"]
    if not heads:
        return {}
    coverage=np.zeros(source.shape[:2],"uint8")
    large=[]
    for part in parts:
        with Image.open(folder/(part["name"]+".png")) as im:
            alpha=np.asarray(im.getchannel("A"))
        np.maximum(coverage,alpha,out=coverage)
        if part["role"]=="head" and np.count_nonzero(alpha>128)>.008*min(coverage.shape)**2:
            large.append(part["name"])
    if not large:
        return {}
    with Image.open(folder/"underpaint.png") as im:
        bare=np.asarray(im.convert("RGBA"))
    report={}
    for name in large:
        path=folder/(name+".png")
        with Image.open(path) as im:
            paint=np.array(im.convert("RGBA"))
        update=finish_contact(paint,source,bare,coverage)
        if update:
            Image.fromarray(paint).save(path)
            report[name]=update
    return report
