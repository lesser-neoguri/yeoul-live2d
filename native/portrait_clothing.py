"""Extract clothing and jewellery from one-piece portrait layers."""
import cv2
import numpy as np

from export import smooth

BODY = ["ParamBodyAngleX", "ParamBodyAngleZ", "ParamBreath"]


def complete_collar(images,ref):
    """Trace a contrasting neckline through hair in a recovered torso plate."""
    cloth,neck=images["topwear"],images["neck"]
    nx,ny,nw,nh=cv2.boundingRect((neck[:,:,3]>128).astype("uint8"))
    if nw<30 or nh<20:
        return
    cx=nx+nw/2
    left=max(0,round(cx-.65*nw))
    top=max(0,round(ny+nh-.53*nw))
    sl=np.s_[top:min(len(ref),ny+nh+int(.17*nw)),left:round(cx+.65*nw)]
    layer=cloth[sl]
    source=ref[sl]
    visible=(source[:,:,3]>190)&(images["front hair"][sl][:,:,3]<48)
    # Learn the trim and fabric colours from the exposed front of the shirt.
    lum=cv2.cvtColor(source[:,:,:3],cv2.COLOR_RGB2GRAY)
    middle=np.abs(np.arange(lum.shape[1])+left-cx)<.24*nw
    sample=visible&middle[None,:]&(layer[:,:,3]>120)
    if sample.sum()<.015*nw*nw:
        return
    dark,light=np.percentile(lum[sample],[12,78])
    if light-dark<75:
        return
    ink=visible&(lum<dark+.34*(light-dark))
    ys=[]
    for x in np.flatnonzero(middle):
        ends=np.flatnonzero(np.diff(np.r_[0,ink[:,x],0]))
        for start,end in ends.reshape(-1,2):
            if not (.024*nw<end-start<.14*nw and start>.17*nw):
                continue
            if end+3>=len(lum) or lum[end+3,x]<dark+.57*(light-dark):
                continue
            ys.append([x,start,end-start])
            break
    if len(ys)<.22*nw:
        return
    x,y,thickness=np.asarray(ys).T
    if np.ptp(x)<.29*nw:
        return
    fit=np.polyfit(x,y,2)
    keep=np.abs(y-np.polyval(fit,x))<.019*nw
    if keep.sum()<.20*nw:
        return
    fit=np.polyfit(x[keep],y[keep],2)
    if not -2.1<fit[0]*nw<.019:
        return
    width=float(np.median(thickness[keep]))
    yy,xx=np.indices(lum.shape)
    u=(xx+left-cx)/nw
    # Extend the observed tangent at each end, bounding extrapolation.
    z=np.clip(xx,x[keep].min(),x[keep].max())
    slope=np.clip(2*fit[0]*z+fit[1],-.64,.64)
    along=yy-np.polyval(fit,z)-slope*(xx-z)
    trim=np.median(source[(y+thickness//2)[keep],x[keep],:3],axis=0)
    fabric=source[sample&(lum>light-18),:3]
    if not len(fabric):
        return
    # Require colour-matched outer material at both shoulders before joining.
    matches=(layer[:,:,3]>128)&(np.linalg.norm(layer[:,:,:3]-trim,axis=2)<68)
    for sign in (-1,1):
        if np.count_nonzero(matches&(u*sign>.38)&(abs(along)<.18*nw))<.01*nw*nw:
            return
    fade=max(.8,.0035*nw)
    distance=cv2.distanceTransform((~visible).astype("uint8"),cv2.DIST_L2,5)
    blend=smooth((.57-np.abs(u))/.072)
    stripe=smooth((along+fade)/(2*fade))*smooth((width-along+fade)/(2*fade))
    # Lay fabric under the new trim, keeping any buttons and the zip outside
    # the hidden interval. The upper boundary is sewn to the neck texture.
    missing=np.maximum(smooth(distance/(.027*nw)),1.-layer[:,:,3]/255.)
    fill=missing*smooth((.43-abs(u))/.08)*smooth((.22*nw-along)/(.105*nw))
    paint=layer[:,:,:3].astype(float)
    paint+=fill[:,:,None]*(np.median(fabric,axis=0)-paint)
    cover=smooth((along+fade)/(2*fade))
    alpha=layer[:,:,3].astype(float)
    paint+=(blend*stripe)[:,:,None]*(trim-paint)
    alpha+=(255.-alpha)*blend*cover
    # Where the collar is revealed during a turn, continue the existing skin
    # up to the inner edge. Keep the dark jacket outside the neckline.
    skin=neck[sl]
    inside=(skin[:,:,3]>160)*smooth((.42-abs(u))/.08)*smooth((along+.12*nw)/(.065*nw))
    alpha*=1-inside*(1-cover)
    layer[:,:,:3]=np.rint(paint).astype("uint8")
    layer[:,:,3]=np.rint(alpha).astype("uint8")
    print(f"Recovered neckline from {keep.sum()} columns, width {width:.1f}px",flush=True)
    return dict(samples=int(keep.sum()),width=width)


def _seam(g, allowed, prior, collar=False):
    # Measure a long seam instead of a single dark pixel or cable-knit motif.
    blurred = cv2.GaussianBlur(g, (3,3), .72)
    if collar:
        ridge = .5*np.abs(cv2.Sobel(blurred, -1, 1, 0, ksize=3))
    else:
        ridge = np.maximum(cv2.GaussianBlur(g, (0,0), 3.5)-blurred, 0)
    ridge[~allowed] = 0
    signal=np.minimum(ridge,58 if collar else 28)
    distance = (np.arange(g.shape[1])-prior[:,None])**2
    scores = np.where(allowed, signal-.013*distance, -7-.006*distance)
    links=np.empty_like(scores,dtype=np.int8)
    for j in range(1,len(scores)):
        r=np.pad(scores[j-1],1,constant_values=-1e6)
        nxt=np.stack((r[:-2]-1.5,r[1:-1],r[2:]-1.5))
        scores[j]+=nxt.max(axis=0)
        links[j]=nxt.argmax(axis=0)-1
    s=np.empty(len(scores),int)
    s[-1]=np.argmax(scores[-1])
    for j in range(len(s)-1,0,-1):s[j-1]=s[j]+links[j,s[j]]
    return cv2.GaussianBlur(s.astype('float32')[:,None],(1,17),3)[:,0],ridge[np.arange(len(s)),s]


def _cuts(rgba):
    """Trace in a fixed-size image to keep path regularization resolution independent."""
    r=cv2.resize(rgba,(256,200),interpolation=cv2.INTER_AREA)
    a=r[:,:,3]
    bright=cv2.cvtColor(r[:,:,:3],cv2.COLOR_RGB2GRAY).astype('float32')
    mid = np.median(bright[45:175,117:135],axis=1)
    jacket = all(np.median(np.abs(np.median(g[45:175,66:76],axis=1)-mid)) > 50
                 for g in (bright, bright[:,::-1]))
    y,x=np.indices((200,128))
    def prior(points):return np.interp(np.arange(200),*zip(*points))
    result=[]
    for g,mask in [(bright,a),(bright[:,::-1],a[:,::-1])]:
        g=g[:,:128]
        valid=cv2.erode(mask[:,:128],np.ones((7,7),np.uint8))>160
        edge=np.full(200,92)
        if jacket:
            edge,quality=_seam(g,(y>=20)&(y<185)&valid&(x>=74)&(x<=117),prior([(10,91),(100,102),(190,99)]),True)
            if np.median(quality[40:175]) < 35: return []
        aim=prior([(10,41),(95,52),(160,63),(199,74)]) if jacket else prior([(40,17),(95,37),(150,40),(199,59)])
        sleeve,quality=_seam(g,(y>=42)&valid&(x>=9)&(x<edge[:,None]-13),aim)
        if np.median(quality[58:185]) < 9: return []
        result.append([sleeve,edge] if jacket else [sleeve])
    return result


def _take(back, fraction):
    # Solve the over operator for the lower alpha. Reusing the painted RGB on
    # both sides of a soft cut preserves partially transparent source pixels.
    front = back.copy()
    a = back[:,:,3].astype(np.float32)
    f = np.rint(a*fraction)
    front[:,:,3] = f
    back[:,:,3] = np.rint((a-f)*255/np.maximum(255-f,1))
    return front


def _part(name, rgba, base, bend, controls, cell):
    # Include the soft edge inside the original source crop.
    x,y,w,h = cv2.boundingRect(rgba[:,:,3])
    if not w or not h:
        return None
    return dict(name=name, rgba=rgba[y:y+h,x:x+w].copy(), x=base["x"]+x, y=base["y"]+y,
                cell=cell, params=BODY+controls, parent=-1, deform=bend)


def _spring(params, chains, tag, length, lag, channels, pendulum):
    chain = pendulum(channels, length, lag)
    chain["Input"] = [dict(Source=dict(Target="Parameter",Id=k),Type=t,Weight=w,Reflect=True)
                      for k,t,w in [("ParamBodyAngleX","X",54),("ParamBodyAngleZ","Angle",24),
                                    ("ParamAngleX","X",22)]]
    chains.append((tag,chain))
    for i,c in enumerate(channels):
        # The second joint rotates. Interpolating only the two extremes
        # would shorten its radius at rest. Translations need just two keys.
        params[c] = ([-1,0,1] if i else [-1,1],0)


def _necklace(base, portrait, body):
    rgba=base["rgba"]
    h,w=rgba.shape[:2]
    if min(w,h)<24 or not .38*portrait.unit<w<3*portrait.unit:
        return []
    # Look for the narrow bail between a V-shaped chain and a compact charm.
    solid=rgba[:,:,3]>96
    if solid.mean()>.26 or solid.mean()<.008:
        return []
    wide=solid.any(axis=1)
    span=w-np.argmax(solid,axis=1)-np.argmax(solid[:,::-1],axis=1)
    candidates=np.flatnonzero(wide & (np.arange(h)>.45*h) & (np.arange(h)<.91*h))
    if not len(candidates):
        return []
    j=candidates[np.argmin(span[candidates])]
    cx=np.mean(np.flatnonzero(solid[j]))
    charm=np.flatnonzero(solid[j:].any(axis=0))
    if not (.28*w<cx<.72*w and span[j]<.09*w and span[j]*2.2<np.ptp(charm)<.49*w
            and .35<np.ptp(charm)/(h-j)<1.65 and np.max(span[:j])>.6*w
            and abs(cx-np.mean(charm))<.2*np.ptp(charm)):
        return []
    link="ParamClothChain"
    swing="ParamClothPendant"
    split=base["y"]+j
    def bend(pendant):
        def deform(xy,v):
            p=xy.copy()
            fall=smooth((xy[:,1]-base["y"])/j)
            p[:,0]+=.026*w*fall*v[link]
            if pendant:
                x,y=xy.T
                a=.21*v[swing]*smooth((y-split-2)/max(4,.28*(h-j)))
                dx,dy=x-base["x"]-cx,y-split
                p[:,0]+=(np.cos(a)-1)*dx-np.sin(a)*dy
                p[:,1]+=np.sin(a)*dx+(np.cos(a)-1)*dy
            return body(p,v)
        return deform
    chain=rgba.copy()
    pendant=_take(chain,smooth((np.arange(h)[:,None]-j+2)/4))
    return [_part("neckwear",chain,base,bend(False),[link],6),
            _part("neckwearPendant",pendant,base,bend(True),[link,swing],4)]


def _shirt(base, portrait, body):
    shirt=base["rgba"].copy()
    h,w=shirt.shape[:2]
    if w<2.2*portrait.unit or h<1.38*portrait.unit or not .58<w/h<2.15:
        return []
    sides=_cuts(shirt)
    if not sides:
        return []
    scale=min(h,w,4*portrait.unit)
    def movement(channel,side,boundary,outer):
        def deform(xy,v):
            x,y=xy.T
            t=(y-base["y"])/h
            u=x-base["x"] if side<0 else base["x"]+w-1-x
            # Hold the shoulder and both edges of each join. Keep the
            # movement tangential to the bottom where the frame truncates it.
            margin=np.interp(y-base["y"],np.arange(h),boundary)-u
            amount=smooth((margin-.024*scale)/(.102*scale))
            if outer is not None:
                gap=u-np.interp(y-base["y"],np.arange(h),outer)
                amount*=smooth((gap-.024*scale)/(.088*scale))
            amplitude=.014 if outer is None else .0075
            dx=scale*amplitude*v[channel]*amount*smooth((t-.11)/.64)
            p=xy.copy()
            p[:,0]+=dx
            p[:,1]+=side*dx*.5*smooth((portrait.h-y)/(.16*scale))
            return body(p,v)
        return deform
    layers=[]
    for side,paths in zip((-1,1),sides):
        letter="L" if side<0 else "R"
        x=np.arange(w,dtype=np.float32)[None,::(-side)]
        outer=None
        for tag,curve in zip(("Sleeve","Jacket"),paths):
            edge=np.interp((np.arange(h)+.5)*200/h-.5,np.arange(200),curve+.5)*w/256-.5
            front=_take(shirt,smooth(.5+(edge[:,None]-x)/(.022*scale)))
            control="ParamCloth"+tag+letter
            layers.append(_part("topwear"+tag+letter,front,base,
                                movement(control,side,edge,outer),[control],16))
            outer=edge
    return [_part("topwear",shirt,base,body,[],18),*reversed(layers)]


def split_clothing(key,rgba,portrait,params,chains,body,*,crop,pendulum):
    """Keep the original body rig when the garment has no reliable seams."""
    base=dict(crop(key,rgba),parent=-1,cell=19,params=BODY,deform=body)
    splitter = {"topwear":_shirt, "neckwear":_necklace}.get(key)
    parts=splitter(base,portrait,body) if splitter else []
    if not parts or not all(parts):
        return [base]
    if key=="neckwear":
        _spring(params,chains,"Necklace",.94,-.3,parts[-1]["params"][3:],pendulum)
    else:
        for p in parts[1:]:
            sleeve="Sleeve" in p["name"]
            sign=-1 if p["name"].endswith("L") else 1
            _spring(params,chains,p["name"],1.48 if sleeve else .74,
                    (.37 if sleeve else -.52)+sign*.13,p["params"][3:],pendulum)
    return parts
