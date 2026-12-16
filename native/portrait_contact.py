"""Separate a recovered broad prop from the supporting hand, in canvas space."""
import cv2
import numpy as np


def _lower_edge(image,a,unit,*,side=False):
    x,y,w,h=cv2.boundingRect(a.astype('uint8'))
    if w<18 or h<7 or (not side and (w<1.13*h or w<1.6*unit)):
        return None
    # Work in a tight contact crop. Follow a continuous ink ridge through
    # regions that the amodal segmenter also painted onto the hand.
    l=x+round((.17 if side else .058)*w)
    r=x+w-round((.115 if side else .058)*w)
    left=a[y:y+h,l:r]
    if np.mean(left.any(0))<.98:
        return None
    end=h-1-np.argmax(left[::-1],axis=0)
    margin=max(3,round(.34*unit))
    bottom=min(image.shape[0],y+h+margin)
    row=np.arange(bottom-y,dtype=np.float32)[:,None]
    ink=cv2.cvtColor(image[y:bottom,l:r,:3],cv2.COLOR_RGB2GRAY).astype(np.float32)
    soft=cv2.GaussianBlur(ink,(0,0),.61)
    edge=np.maximum(cv2.GaussianBlur(ink,(0,0),max(1.,.016*unit))-soft,
                    np.abs(cv2.Sobel(soft,cv2.CV_32F,0,1,ksize=3,scale=.125))*.9)
    signal=np.minimum(edge/37.,1.25)
    gap=abs(row-end)
    penalty=.32*np.minimum(1,gap/margin)+.28*np.minimum(1,gap/4.)
    cost=penalty-signal
    if side:
        # If there are several competing outlines, prefer the one
        # enclosing continuous material on its inner side.
        radius=max(4,round(.12*unit))
        src=image[y:bottom,l:r,:3].astype(np.float32)
        def inner(paint):
            avg=cv2.blur(paint,(3,radius),anchor=(1,radius-1))
            return np.vstack((avg[:2],avg[:-2]))
        mean=inner(src)
        variation=np.sqrt(np.maximum(0.,inner(src*src)-mean*mean)).mean(2)
        outside=image[np.minimum(y+end+3,image.shape[0]-1),np.arange(l,r),3]
        cost+=1.45*np.minimum(1.,variation/24.)
        cost+=.24*gap/margin
        cost+=np.minimum(gap,5.)*(outside<83)
        cost[row>end+2]=999.
    cost[gap>margin]=999.
    cost[:,:3]+=np.minimum(gap[:,:3]*.25,6)
    cost[:,-3:]+=np.minimum(gap[:,-3:]*.25,6)
    # 2nd order dynamic programming. Abrupt turns usually follow fingers or
    # a fold on a sleeve, rather than the outer rim of a held object.
    steps=np.arange(-2,3)
    scores=cost[:,0,None]+.09*abs(steps)
    back=[]
    trans=(.55 if side else .31)*abs(steps[:,None]-steps)+.09*abs(steps)
    for i in range(1,r-l):
        delta=scores[:,:,None]+trans
        choices=delta.argmin(1).astype(np.uint8)
        block=delta.min(1)
        for j,d in enumerate(steps):
            if d:
                block[:,j]=np.roll(block[:,j],d)
                if d>0:block[:d,j]=999.
                else:block[d:,j]=999.
        scores=block+cost[:,i,None]
        back.append(choices)
    line=np.zeros(r-l,np.int32)
    line[-1],j=np.unravel_index(np.argmin(scores),scores.shape)
    for i in range(len(back)-1,-1,-1):
        line[i]=line[i+1]-steps[j]
        j=back[i][line[i],j]
    return np.arange(l,r),y+line,y+end,signal[line,np.arange(r-l)]

def settle_prop(prop,reference,hands,unit):
    """Repair a contact only where the drawing shows a continuous lower edge.

    A large detached object may be missing from the segmentation labels.
    The visible-pixel fallback can leave the rim across the empty palm, or
    glue a shelf of sleeve pixels to the object. A hand in front of a prop,
    e.g. a fist holding a microphone, should interrupt the edge and veto it.
    """
    trace=_lower_edge(reference,prop[:,:,3]>112,unit)
    if trace is None or not hands:
        return 0
    x,y,previous,evidence=trace
    changed=abs(y-previous)>max(2,.035*unit)
    if (np.mean(evidence>.34)<.72 or changed.sum()<.26*unit or
            np.mean(evidence[changed]>.34)<.84):
        return 0
    # Require an actual change at a supported palm. Don't complete a shape
    # over a hand with no visible boundary or over free space.
    low=np.minimum(y+max(2,round(.04*unit)),len(prop)-1)
    hand=max(hands,key=lambda a:np.count_nonzero(a[low,x,3]>110))
    touch=(hand[low,x,3]>110)&(reference[low,x,3]>110)
    if (touch & changed).sum()<.20*unit:
        return 0
    # Stop if a break in the stroke would cut across a finger.
    breaks=np.flatnonzero(np.diff(np.r_[False,(evidence<.20)&changed,False])).reshape(-1,2)
    if len(breaks) and np.diff(breaks,axis=1).max()>.052*unit:
        return 0
    # A short palm stroke can turn the traced rim down at the last finger.
    # Remove only abrupt outward spikes from that otherwise continuous arc.
    sigma=max(1.3,.057*unit)
    def blur(values):
        return cv2.GaussianBlur(values[None,:],(0,0),sigma,borderType=cv2.BORDER_REFLECT)[0]
    smooth_y=y.astype(np.float32)
    predicted=blur(smooth_y)
    for _ in range(2):
        robust=1./(1.+((predicted-smooth_y)/1.6)**2)
        predicted=blur(smooth_y*robust)/np.maximum(blur(robust),1.e-4)
    inner=np.minimum(x-x.min(),x.max()-x)>sigma
    y=np.where(inner&(smooth_y>predicted+1.1),np.rint(predicted).astype(int),y)
    top=max(0,min(y.min(),previous.min())-round(.24*unit))
    bottom=min(len(prop),max(y.max(),previous.max())+round(.145*unit))
    box=np.s_[top:bottom,x[0]:x[-1]+1]
    yy=np.arange(top,bottom)[:,None]
    layer=prop[box]
    art=reference[box]
    skin=hand[box]
    lost=(yy>y)&(yy<=previous)&(layer[:,:,3]>0)
    add=(yy>np.minimum(previous,y-round(.20*unit)))&(yy<=y)&(art[:,:,3]>20)
    add&=(layer[:,:,3]<230)
    layer[lost]=0
    layer[add]=art[add]
    # Remove only the matching duplicated stroke from the *underlying* palm.
    # The separate hand remains usable with the prop switched off.
    delta=np.abs(art[:,:,:3].astype(np.int16)-skin[:,:,:3]).max(2)
    reach=max(1,round(.086*unit))
    area=cv2.dilate(touch.astype(np.uint8)[None],np.ones((1,2*reach+1),np.uint8))>0
    rim=np.minimum(previous,y)
    rim=cv2.erode(rim.astype(np.float32)[None],np.ones((1,2*reach+1),np.uint8))
    band=(yy>=rim-.036*unit)&(yy<=y+1)&area
    same=band&(skin[:,:,3]>35)&(delta<55)
    if same.any():
        from portrait_fringe import _nearest
        # Smooth the inner plate but retain creases perpendicular to its
        # rim. Where there are fingers on both sides interpolate the skin
        # from both banks. Never sample the dark outer contour as a fill.
        radius=max(.70,.016*unit)
        core=cv2.distanceTransform((skin[:,:,3]>160).astype("uint8"),cv2.DIST_L2,5)
        valid=(core>max(1.,.038*unit))
        below=valid&(yy>y+.035*unit)
        above=valid&(yy<rim-.047*unit)
        if below.any():
            def pigment(mask):
                field=_nearest(skin[:,:,:3],mask)
                return cv2.GaussianBlur(field,(0,0),2.4*radius)
            tone=pigment(below)
            if above.any():
                gap=cv2.distanceTransform((~above).astype(np.uint8),cv2.DIST_L2,5)
                blend=np.clip((y-yy)/np.maximum(y-rim,1.),0.,1.)
                blend*=np.clip(1.-(gap-.17*unit)/(.19*unit),0.,1.)
                tone+=(pigment(above)-tone)*blend[:,:,None]
            same=cv2.morphologyEx(same.astype(np.uint8),cv2.MORPH_CLOSE,
                                  np.ones((3,3),np.uint8))
            weight=cv2.GaussianBlur(same.astype(np.float32),(0,0),.52)
            weight=np.maximum(weight,same*.93)[:,:,None]
            rgb=skin[:,:,:3]
            rgb[:]=np.rint(rgb+(tone-rgb)*weight).clip(0,255)
    count=int(np.count_nonzero(add|lost))
    # The short side can also have picked up the end of a neighbouring
    # ribbon. Only retract a sustained spur with a separate contour in the
    # actual drawing. Never grow a prop over a second hand or a hair tip.
    for direction in (1,-1):
        edge=np.rot90(prop,direction)
        path=_lower_edge(np.rot90(reference,direction),edge[:,:,3]>112,unit,side=True)
        if path is None:
            continue
        u,v,outer,response=path
        delta=outer-v
        canvas_y=u if direction==1 else len(prop)-1-u
        spur=(delta>max(2,.038*unit)) & (canvas_y>=np.min(y[touch])-.23*unit)
        if (spur.sum()<.12*unit or spur.mean()>.39 or
                np.mean(response[spur]>.20)<.62):
            continue
        near=cv2.dilate(spur.astype(np.uint8).reshape(1,-1),
                        np.ones((1,max(3,round(.21*unit))),np.uint8)).ravel()
        ids=(near>0)&(delta>0)
        yy=np.arange(1,1+int(delta.max()))[:,None]+v[ids]
        ii,jj=np.nonzero(yy<=outer[ids])
        edge[yy[ii,jj],u[ids][jj]]=0
        count+=len(ii)
    return count


def solid_rim(layer, d, *, prop=False):
    """Clean resampling islands on a solid carried object or supporting hand.

    A cutout can retain isolated bright coverage outside the rim and erase
    subpixel notches just inside it. Estimate a local coverage contour only
    for broad material. No erosion of the body, hair or separate ornaments.
    """
    x, y, w, h = cv2.boundingRect(layer[:, :, 3])
    if min(w, h) < max(32, .46*d):
        return 0
    a = layer[y:y+h, x:x+w]
    alpha = a[:, :, 3].astype("f")/255.
    solid = (alpha > .51).astype(np.uint8)
    sigma = float(np.clip(d*(.024 if prop else .021), 1.12, 4.35))
    # Keep small independent buttons, narrow fingers and negative spaces
    # between them. Only detached debris near the main rim can disappear.
    n, ids, stats, _ = cv2.connectedComponentsWithStats(solid)
    if n < 2:
        return 0
    # Detached details (small emblems and cuff buttons) are solid too.
    # Treat only components large enough to have a broad surface as rims.
    good = stats[:, 4] > max(24, min((.21*d)**2, .04*stats[1:, 4].max()))
    good[0] = False
    main = good[ids]
    if not main.any():
        return 0
    signed = cv2.GaussianBlur(main.astype("f"), (0, 0), sigma, borderType=cv2.BORDER_CONSTANT)
    target = np.clip((signed-.49)*sigma*2.38+.5, 0, 1)
    dist = cv2.distanceTransform((~main).astype("uint8"), cv2.DIST_L2, 5)
    separate = (dist > max(3, sigma*2.65)) & (alpha > .15)
    if not prop:
        # Do not trim pencil-thin hand details or bridge adjacent fingers.
        bone = cv2.distanceTransform(main.astype("uint8"), cv2.DIST_L2, 5)
        core = bone > 2.4*sigma
        gap = cv2.distanceTransform((~core).astype("uint8"), cv2.DIST_L2, 5)
        separate |= gap > 3.9*sigma
    weight = np.clip(.60+np.abs(alpha-target), 0., 1.)
    if not prop:
        weight *= .95
    result = np.where(separate, alpha, alpha+(target-alpha)*weight)
    result[(result < .05) & ~separate] = 0.
    holes = (result > alpha+.03) & (alpha < .48)
    if holes.any():
        core = main & (alpha > .82)
        if core.any():
            _, labels = cv2.distanceTransformWithLabels((~core).astype("uint8"), cv2.DIST_L2, 5,
                                                        labelType=cv2.DIST_LABEL_PIXEL)
            pigment = np.empty((labels.max()+1, 3), np.uint8)
            pigment[labels[core]] = a[core, :3]
            a[holes, :3] = pigment[labels[holes]]
    a[:, :, 3] = np.rint(255*result)
    return int(np.count_nonzero(np.abs(result-alpha) > .25))


def put_in_hand(pieces, p):
    """A supported plate occludes loose hair, unless it is behind a face."""
    index = next((i for i, v in enumerate(pieces) if v["name"] == "objects" and
                  "ParamShowProp" in v.get("params", ()) and v.get("limb") in p.joints), None)
    if index is None:
        return False
    obj = pieces[index]
    side = obj["limb"]
    wrist = p.joints[side]["wrist"]
    h, w = obj["rgba"].shape[:2]
    d = p.body_frame.unit
    if w < max(1.58*d, 1.20*h) or h < .55*d:
        return False
    u, v = np.subtract(wrist, [obj["x"], obj["y"]])
    if not (0 < u < w and .68*h < v < h+1.28*d):
        return False
    # In an upright pose p.body_frame is the original canvas too.
    x0, y0, x1, y1 = p.body_frame.face_box
    overlap = (max(0, min(x1, obj["x"]+w)-max(x0, obj["x"])) *
               max(0, min(y1, obj["y"]+h)-max(y0, obj["y"])))
    if overlap > .06*d*d:
        return False
    pieces.append(pieces.pop(index))
    return True
