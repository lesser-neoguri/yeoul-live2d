"""Build overlapping hair, shadow and light surfaces from a single portrait."""
import cv2
import numpy as np

from export import smooth


class Scalp:
    """A shared curved surface for the roots, fitted in source canvas units."""
    def __init__(self,d,x,top,rx,ry):
        self.d,self.x,self.top,self.rx,self.ry = map(float,(d,x,top,rx,ry))
        self.y = self.top+self.ry

    @classmethod
    def fit(cls,p,layers):
        # Use the union: the illustrator may place the parting on either sheet.
        # Remove narrow flyaways only for the fit, never from the exported art.
        d = p.unit
        mask = np.maximum(layers["front hair"][:,:,3],layers["back hair"][:,:,3])
        k = 2*max(1,round(.045*d))+1
        solid = cv2.morphologyEx((mask>127).astype("uint8"),cv2.MORPH_OPEN,
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))
        yy,xx = np.ogrid[:p.h,:p.w]
        middle = abs(xx[0]-p.cx)<.3*d
        rows = np.flatnonzero(solid[:,middle].mean(axis=1)>.4)
        top = rows[0] if len(rows) else p.cy-p.dome_height*d
        rise = np.clip(p.cy-top,1.15*d,2.55*d)
        top = p.cy-rise
        # Sample the upper dome, avoiding long side locks, ribbons and ears.
        y,x = np.nonzero(solid & (yy>top+.31*rise) & (yy<top+.63*rise)
                         & (abs(xx-p.cx)<1.85*d))
        center = (p.face_box[0]+p.face_box[2])*.5
        radius = .68*(p.face_box[2]-p.face_box[0])
        if len(x):
            lo,hi = np.percentile(x,[2,98])
            center += np.clip((lo+hi)*.5-center,-.12*d,.12*d)
            radius = .56*(hi-lo)
        return cls(d,center,top,np.clip(radius,1.13*d,1.70*d),.60*rise)

    def cap(self,x,y,a,b):
        # A latitude becomes shorter toward the silhouette. Recompute the
        # pitch chord after yaw to preserve the rim even on diagonal turns.
        u,v = (x-self.x)/self.rx,(y-self.y)/self.ry
        chord = np.maximum(0.,1-u*u-v*v)
        yaw = .36*a
        dx = yaw*chord/np.maximum(.49,1+yaw*u)
        chord = np.maximum(0.,1-(u+dx)**2-v*v)
        pitch = -.215*b
        dy = pitch*chord/np.maximum(.55,1+pitch*v)
        return self.rx*dx/self.d,self.ry*dy/self.d

    def fall(self,x,y,a,b,wrap):
        # A loose cut curves behind the cheeks. Unlike a pair of tied tails,
        # it keeps a continuous lining across the nape.
        u = np.clip((x-self.x)/self.rx,-1.4,1.4)
        low = smooth(((y-self.top)/self.ry-1.)/1.3)
        side = smooth((np.abs(u)-.24)/.65)
        recess = (.10+.066*low)*(.72+.28*side)
        dx = -a*recess-(.068-.025*wrap)*a*a*u
        dy = b*recess*.68+.052*a*u*(1-.40*low)
        return dx,dy


def _crop(name, alpha, rgb, x, y):
    a = np.clip(np.rint(alpha*255),0,255).astype(np.uint8)
    l,t,w,h = cv2.boundingRect(a)
    if not w or not h:
        return None
    rgba = np.empty((h,w,4),np.uint8)
    rgba[:,:,:3] = rgb[t:t+h,l:l+w] if isinstance(rgb,np.ndarray) else rgb
    rgba[:,:,3] = a[t:t+h,l:l+w]
    return dict(name=name,x=x+l,y=y+t,rgba=rgba,hidden=True)


def _owners(front, x, y, shape):
    """Find the foremost contributing strand at each source pixel."""
    alpha = np.zeros(shape,np.float32)
    labels = np.zeros(shape,np.int32)
    for i,p in enumerate(front,1):
        a=p["rgba"][:,:,3]
        u,v=p["x"]-x,p["y"]-y
        l,t,r,b=max(0,u),max(0,v),min(shape[1],u+a.shape[1]),min(shape[0],v+a.shape[0])
        if r<=l or b<=t:
            continue
        weight=a[t-v:b-v,l-u:r-u].astype(np.float32)/255
        best=alpha[t:b,l:r]
        best*=1-weight
        labels[t:b,l:r][weight>best]=i
        np.maximum(best,weight,out=best)
    return labels


def lock_shadows(images,portrait,front,rear,face):
    """Each section of the visible contour follows its own mesh and parents.

    Allocate penumbra by nearest contributing lock. Partition the optical
    density of the original soft edge so seams don't double the shadow.
    """
    if not front or (not face and not rear):
        return []
    d=portrait.unit
    x,y,w,h=cv2.boundingRect(images["front hair"][:,:,3])
    pad=max(5,round(.13*d))
    l,t=max(0,x-pad),max(0,y-pad)
    r,b=min(portrait.w,x+w+pad),min(portrait.h,y+h+pad)
    if face:
        x0,y0,x1,_=portrait.face_box
        l,t,r,b=max(l,x0-pad),max(t,y0-pad),min(r,x1+pad),min(b,round(portrait.cy+.47*d))
    if l>=r or t>=b:
        return []
    a=images["front hair"][t:b,l:r,3].astype(np.float32)/255
    yy,xx=np.ogrid[t:b,l:r]
    u=(xx-portrait.cx)/d
    v=(yy-portrait.cy)/d-portrait.slope*u
    sigma=max(.8,(.021 if face else .034)*d)
    blurred=cv2.GaussianBlur(a,(0,0),sigma)
    inside=cv2.distanceTransform((a>.66).astype(np.uint8),cv2.DIST_L2,5)
    # Keep a band on both sides of the edge, with enough overlap for
    # the light to rake across the forehead during a nod.
    band=blurred*(1-smooth((inside/d-.065)/.115))
    if face:
        band*=smooth((.26-v)/.37)*smooth((v+portrait.fringe_span+.24)/.42)
        band*=smooth((1.19-np.abs(u))/.36)
        color=(102,48,51)
    else:
        band*=smooth((1.30-v)/.69)
        color=(44,24,43)
    if band.max()<.04:
        return []
    owners=_owners(front,l,t,a.shape)
    strength=np.bincount(owners.ravel(),weights=(band*a).ravel(),minlength=len(front)+1)
    strength[0]=0
    chosen=[i for i in np.argsort(-strength)[:12] if strength[i] > max(.25,.003*strength.sum())]
    seed=(a>.22)&np.isin(owners,chosen)&(band>.006)
    if not seed.any():
        return []
    _,near=cv2.distanceTransformWithLabels((~seed).astype(np.uint8),cv2.DIST_L2,5,
                                            labelType=cv2.DIST_LABEL_PIXEL)
    lut=np.zeros(near.max()+1,np.int32)
    lut[near[seed]]=owners[seed]
    owner=lut[near]
    result=[]
    blend=max(.85,.016*d)
    for label in chosen:
        lock=front[label-1]
        portion=cv2.GaussianBlur((owner==label).astype(np.float32),(0,0),blend)
        # A smaller penumbra and a little more lift on the central fringe.
        central=lock["zone"]=="bangs"
        amount=.116 if face else .228
        shift=np.array([.012*d,(.068 if face and central else .049)*d]).round()
        alpha=(1-np.maximum(1-band*amount,0.)**portion)/amount
        name=("fringeShadow" if face else "hairShadow")+("%02d"%len(result) if result else "")
        piece=_crop(name,alpha,color,l+int(shift[0]),t+int(shift[1]))
        if not piece or piece["rgba"][:,:,3].max()<12:
            continue
        def follow(xy, values, move=lock.get("deform"),offset=shift,opacity=amount):
            pitch=values["ParamAngleY"]/30
            source=xy-offset
            moved=move(source,values)[0] if move else source
            return moved+offset*[1,1+.24*pitch],opacity*(1+.11*pitch)
        # Sharing the same deformer is what keeps a shadow locked to its
        # parent when this strand is a branch on a larger clump.
        piece.update(parent=lock["parent"],params=[*lock["params"],"ParamAngleY"],
                     deform=follow,cell=14,casts_from=lock["name"])
        if face:
            piece["mask"]="jaw"
        else:
            piece["masks"]=[p["name"] for p in rear]
        result.append(piece)
    return result


def crown_surfaces(images,portrait,front,rear,parents):
    """Carry a second band of hair grain under the parting during rotation.

    Stay within the actual rear silhouette. Only low-contrast, originally
    hidden areas borrow grain from the source. No mirrored lines or painted
    extensions outside the hair. Highlights are clipped to front paint.
    """
    under,over=[],[]
    d=portrait.unit
    if not front or not rear:
        return under,over
    x,y,w,h=cv2.boundingRect(images["front hair"][:,:,3])
    h=min(h,max(0,round(portrait.cy-.02*d-y)))
    if not h:
        return under,over
    area=np.s_[y:y+h,x:x+w]
    f=images["front hair"][area].astype(np.float32)
    b=images["back hair"][area].astype(np.float32)
    yy,xx=np.ogrid[y:y+h,x:x+w]
    u=(xx-portrait.cx)/d
    v=(yy-portrait.cy)/d-portrait.slope*u+portrait.dome_height
    solid=cv2.distanceTransform((f[:,:,3]>220).astype(np.uint8),cv2.DIST_L2,5)
    common=smooth((solid/d-.019)/.10)*smooth((b[:,:,3]-160)/85)
    grain=f[:,:,:3]-cv2.GaussianBlur(f[:,:,:3],(0,0),max(2,.09*d))
    rear_texture=np.abs(b[:,:,:3]-cv2.GaussianBlur(b[:,:,:3],(0,0),max(2,.07*d))).mean(2)
    flat=1-smooth((cv2.GaussianBlur(rear_texture,(0,0),max(1,.035*d))-2)/12)
    # Transfer local luminance only, leaving the rear palette intact.
    tone=np.clip(grain.mean(2),-34,28)
    rgb=np.clip(b[:,:,:3]+.65*tone[:,:,None]-3,0,255).astype(np.uint8)
    fill=common*flat*smooth((1.6-v)/.7)*smooth((1.51-np.abs(u))/.55)
    light=smooth((tone-2)/22)*smooth((solid/d-.015)/.08)
    light*=smooth((v+.07)/.46)*smooth((1.28-v)/.49)*smooth((1.38-np.abs(u))/.5)
    for side,tag in ((-1,"L"),(1,"R")):
        half=smooth((.11+side*u)/.22)
        lining=_crop("innerCrown"+tag,fill*half,rgb,x,y)
        if lining and lining["rgba"][:,:,3].max()>18:
            def roll(xy,values):
                a=values["ParamAngleX"]/30
                b=values["ParamAngleY"]/30
                return xy+d*np.array([.088*a,-.036*b]),min(.92,.55*abs(a)+.8*abs(b))
            lining.update(parent=parents["BackVolume"],params=["ParamAngleX","ParamAngleY"],
                          cell=14,deform=roll,masks=[s["name"] for s in rear])
            under.append(lining)
        sheen=_crop("crownLight"+tag,light*half,(255,247,226),x,y)
        if sheen and sheen["rgba"][:,:,3].max()>32:
            def glint(xy,values,sign=side):
                a=values["ParamAngleX"]/30
                b=values["ParamAngleY"]/30
                return xy+d*np.array([-.052*a,.029*b]),.14*max(0,-sign*a)+.055*max(0,-b)
            sheen.update(parent=parents["Crown"],params=["ParamAngleX","ParamAngleY"],
                         cell=12,deform=glint,masks=[s["name"] for s in front])
            over.append(sheen)
    return under,over
