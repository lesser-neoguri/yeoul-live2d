"""Facial details for automatically fitted portraits, in unwarped canvas pixels.

The neutral eye uses the source paint. Independently moving pupil and catchlight
patches cover small inpainted areas, so looking around never leaves a duplicate.
"""
import cv2
import numpy as np

from draft_face import _bounds, _draw, _eye, _mouth, _piece, _smooth
from portrait_motion import eye_response
from portrait_optics import pupil_fit, reflections, _soft_fill


def _iris_layers(iris, side):
    rgba = iris["rgba"]
    h,w = rgba.shape[:2]
    under,shine=reflections(rgba)
    fit=pupil_fit(under,rgba[:,:,3])
    origin = (iris["x"],iris["y"])
    follow = iris["deform"]
    layers = [iris]
    rgba[:,:,:3]=under
    if fit:
        cx,cy,rx,ry=fit
        y,x=np.indices((h,w))
        radius=np.hypot((x+.5-cx)/rx,(y+.5-cy)/ry)
        opaque=rgba[:,:,3]>190
        erase=((radius<.92)&opaque).astype(np.uint8)
        pivot=np.array(origin)+[cx,cy]
        def focus(xy,p):
            return follow(pivot+(xy-pivot)*(1+.14*p["ParamPupil"]),p)
        if erase.any():
            pupil=np.dstack((under,np.rint(255*_smooth((1.16-radius)/.23)*opaque).astype('uint8')))
            rgba[:,:,:3]=_soft_fill(under,(radius<1.05)&opaque,opaque,max(1.15,rx*.85))
            layers.append(_piece("pupil"+side,pupil,iris["params"]+["ParamPupil"],focus,origin,iris["mask"]))
            piece=layers[-1]
            piece["optical_fit"]=(pivot[0]-piece["x"],pivot[1]-piece["y"],rx,ry)
            iris["pupil_fit"]=np.round(fit,3).tolist()
    if shine is not None:
        def reflection(xy,p):
            points,alpha=follow(xy,p)
            # Move the reflection only with actual travel, including the
            # asymmetric stop at the near edge of the sclera.
            gains=iris.get("gaze_limits")
            x,y=p["ParamEyeBallX"],p["ParamEyeBallY"]
            if gains is not None:
                x*=gains[int(x>0),0]
                y*=gains[int(y<0),1]
            return points+np.array([-.021*w*x,.018*h*y]),float(alpha*p["ParamEyeLight"])
        light=_piece("eyeLight"+side,shine,iris["params"]+["ParamEyeLight"],
                     reflection,origin,iris["mask"])
        # One pixel of clear padding lets a subpixel disc breathe at full SR.
        light["rgba"]=np.pad(light["rgba"],((1,1),(1,1),(0,0)))
        light["x"]-=1
        light["y"]-=1
        layers.append(light)
    for item in layers[1:]:
        item["cell"] = 3
    return layers


def _rim_layers(white, lash, side):
    """Separate the lower rim through the transparent middle of the eye."""
    image = lash["rgba"]
    y,x = np.mgrid[:image.shape[0],:image.shape[1]]
    x = x+lash["x"]
    y = y+lash["y"]
    cut = white["rgba"][:,:,3]>100
    columns = np.flatnonzero(cut.any(axis=0))
    top = white["y"] + np.argmax(cut[:,columns],axis=0)
    bottom = white["y"]+len(cut)-np.argmax(cut[::-1,columns],axis=0)
    boundary = np.interp(x,white["x"]+columns,.4*top+.6*bottom)
    lower = y>=boundary
    if not (image[lower,3].any() and image[~lower,3].any()):
        return [lash]
    data = image.copy()
    data[~lower,3] = 0
    image[lower,3] = 0
    key = lash["params"][0]

    def follow(xy,p):
        moved,_ = white["deform"](xy,p)
        return moved,float(_smooth((p[key]-.09)/.29))

    rim = _piece("lidLower"+side,data,[key],follow,(lash["x"],lash["y"]),"jaw")
    rim["cell"] = 4
    return [rim,lash]


def _cheek_effects(white, side, unit):
    direction = -1 if side=="L" else 1
    h,w = white["rgba"].shape[:2]
    cx,cy = white["x"]+.5*w,white["y"]+.5*h
    width = max(8,round(.69*unit))
    high = max(4,round(.36*unit))
    y,x = np.mgrid[:high,:width]
    u,v = (x+.5)/width-.5,(y+.5)/high-.5
    falloff = np.exp(-((u/.30)**2+((v+.16*direction*u)/.295)**2)*1.5)
    rgba = np.zeros((high,width,4),np.uint8)
    rgba[:,:,:3] = [244,102,98]
    rgba[:,:,3] = np.rint(83*falloff)
    blush = _piece("cheek"+side,rgba,["ParamCheek"],lambda xy,p:(xy,p["ParamCheek"]),
                   (round(cx+direction*.045*unit-width/2),round(cy+.31*unit-high/2)),"jaw")

    # A small pool at the outer lower eyelid follows its painted boundary.
    key = white["params"][0]
    column = round(w*(.5+direction*.28))
    edge = np.flatnonzero(white["rgba"][:,column,3]>100)
    anchor = np.array([[white["x"]+column,white["y"]+edge[-1] if len(edge) else cy+.45*h]])
    tw,th = max(7,round(.21*w)),max(5,round(.126*w))
    yy,xx = np.mgrid[:4*th,:4*tw]
    u,v = (xx+.5)/(4*tw)-.5,(yy+.5)/(4*th)-.5
    dist = np.hypot(u/.48,(v+.42*direction*u)/.38)
    shine = np.exp(-((u+.16)/.105)**2-((v+.05)/.14)**2)
    gleam = np.exp(-((dist-.81)/.12)**2)
    rgb = [117,174,199]+(gleam*.85+shine)[:,:,None]*[150,87,58]
    pool = _draw(rgb,(dist<=1)*np.minimum(.98,.40+.42*gleam+.77*shine))

    def tear(xy,p):
        moved,_ = white["deform"](anchor,p)
        return xy+(moved-anchor)+[0,.016*w*p["ParamTear"]],p["ParamTear"]

    bead = _piece("tear"+side,pool,[key,"ParamTear"],tear,
                  (round(anchor[0,0]-tw/2),round(anchor[0,1]-.42*th)),"jaw")
    bead["cell"] = 3
    return blush,bead


def _star(layers,side):
    """A gold reflection centered on the moving pupil, inside the eye mask."""
    iris = layers[0]
    pupil = next((layer for layer in layers if layer["name"]=="pupil"+side),iris)
    h,w = pupil["rgba"].shape[:2]
    cx,cy = pupil["x"]+.5*w,pupil["y"]+.5*h
    size = max(12,round(.86*min(iris["rgba"].shape[:2])))
    y,x = np.mgrid[:4*size,:4*size]
    u,v = (x+.5)/(4*size)-.5,(y+.5)/(4*size)-.5
    radius = np.hypot(u,v)
    point = (np.abs(u/.32)**.56+np.abs(v/.415)**.56)
    halo = .72*np.exp(-(radius/.235)**2)
    shine = _smooth((1.10-point)/.28)
    rgb = [255,154,29]+shine[:,:,None]*[0,94,112]
    core = _smooth((.73-point)/.40)
    rgb += core[:,:,None]*[0,7,100]
    star = _draw(rgb,np.where(point<=1.02,1,halo))
    def glow(xy,p):
        moved,alpha = iris["deform"](xy,p)
        return moved,float(alpha*p["ParamStarEye"])
    item = _piece("starEye"+side,star,iris["params"]+["ParamStarEye"],glow,
                  (round(cx-.5*size),round(cy-.5*size)),iris["mask"])
    item["cell"] = 5
    return item


def _smile(white,lash,blink,angle,direction):
    # Shift the lash, its stencil and the closed stroke by one continuous
    # arc. The lower rim and tear inherit the stencil's movement below.
    key = white["params"][0]
    w = white["rgba"].shape[1]
    center = white["x"]+.5*w
    for item in (white,lash,blink):
        def arc(xy,p,base=item["deform"]):
            moved,alpha = base(xy,p)
            bend = p["ParamEyeSmile"]*(1-_smooth(p[key]/.76))
            shape = np.maximum(0,1-((xy[:,0]-center)/(.53*w))**2)
            moved = moved.copy()
            moved[:,1] -= .078*w*bend*shape**2
            # Mirror the brow tension at the lids even under heavy bangs.
            moved[:,1] += .145*direction*p[angle]*(xy[:,0]-center)*min(1,p[key]*1.6)
            return moved,alpha
        item.update(params=item["params"]+["ParamEyeSmile",angle],deform=arc)


def _eye_details(images, suffix, portrait):
    white,iris,lash,blink,brow = _eye(images,suffix)
    side = white["name"][-1]
    painted=images.get("wink-"+suffix)
    if painted is not None:
        key_open=white["params"][0]
        base_lash=lash["deform"]
        def fade(xy,p):
            points,opacity=base_lash(xy,p)
            return points,opacity*float(_smooth((p[key_open]-.08)/.13))
        lash["deform"]=fade
        def wink(xy,p):
            return xy,float(1.-_smooth((p[key_open]-.08)/.13))
        blink=_piece("blink"+side,painted,[key_open],wink)
    for item in (white,lash,blink,brow):
        item["mask"] = "jaw"
    key = "ParamBrow"+suffix.upper()+"Angle"
    base = brow["deform"]
    cx = brow["x"]+.5*brow["rgba"].shape[1]
    direction = -1 if side=="L" else 1
    def angle(xy,p):
        moved,alpha = base(xy,p)
        moved[:,1] += .19*direction*p[key]*(xy[:,0]-cx)
        return moved,alpha
    brow.update(deform=angle,params=brow["params"]+[key])
    _smile(white,lash,blink,key,direction)
    eye_response(iris,white,getattr(getattr(portrait,"options",None),"gaze",60))
    lens = _iris_layers(iris,side)
    blush,bead = _cheek_effects(white,side,portrait.unit)
    rims = _rim_layers(white,lash,side)
    for part in (bead,*rims):
        for control in ("ParamEyeSmile",key):
            if control not in part["params"]:
                part["params"].append(control)
    return [blush,white,*lens,_star(lens,side),*rims,blink,bead,brow]


def _open_smile(source,face_box):
    """Treat a filled, open source mouth as the maximum aperture, not the rest line."""
    l,t,r,b=_bounds(source,100)
    w,h=r-l,b-t
    tex=source[t:b,l:r]
    if (w<max(14,.12*(face_box[2]-face_box[0])) or h<.31*w or
            (tex[:,:,3]>130).mean()<.50):
        return None
    cx=l+.5*w
    y,x=np.mgrid[:h,:w]
    alpha=tex[:,:,3]>118
    cols=np.flatnonzero(alpha.any(0))
    roof=alpha[:,cols].argmax(axis=0).astype(float)
    roof=cv2.GaussianBlur(roof[None,:],(0,0),max(.7,w*.045))[0]
    # Preserve enamel only when present in the painted mouth. In particular
    # don't turn a soft, low-resolution upper lip into a dotted white line.
    inside=(y>=np.interp(x,cols,roof)) & (y<np.interp(x,cols,roof)+.3*h)
    pigment=tex[:,:,:3].min(2)[inside & (tex[:,:,3]>210)]
    enamel=float(_smooth((np.percentile(pigment,90)-160.)/60.)) if len(pigment) else 0.
    tilt=np.clip(np.polyfit(cols,roof,1)[0],-.18,.18)
    cy=t+np.median(roof)+.14*h
    params=["ParamMouthOpenY","ParamMouthForm"]
    def pose(part):
        def morph(xy,v):
            a,s=[v[k] for k in params]
            o=max(0,-s)*_smooth(a/.46)
            u=(xy[:,0]-cx)/(.5*w)
            mid=cy+tilt*(xy[:,0]-cx)
            # Negative forms must also lower the corners of a painted smile.
            bend=(.078+.066*s-.1*max(0,-s))*(1-a)*w*(1-u*u)
            dx=(xy[:,0]-cx)*(.86+.14*a+.05*s-.34*o)
            height=.052+.948*a
            dy=(xy[:,1]-mid)*(1 if part=="line" else height)+bend
            if part=="tongue":
                dy+=h*.18*a*(1-a)
            fade=_smooth((a-.08)/.057)
            if part=="line":
                fade=1-fade
            if part=="teeth":
                fade*=enamel*_smooth((a-.2)/.3)*(1-o)
            return np.stack((cx+dx,cy+tilt*dx+dy),axis=-1),float(fade)
        return morph
    ink=np.percentile(tex[alpha,:3],7,axis=0)
    color=tex[:,:,:3].astype(float)
    # Keep the original shading of the tongue. Add a deeper lining under
    # the moving paint, so the smile can round without exposing skin.
    cavity=tex.copy()
    lining=np.minimum(color,ink+[38,13,14])

    lit=(color[:,:,1]-np.percentile(color[alpha,1],7))
    tongue=tex.copy()
    # Move only the painted interior. Copying the rim into this moving
    # layer would create a second outline at intermediate apertures.
    distance=cv2.distanceTransform(np.pad(alpha.astype("uint8"),1),cv2.DIST_L2,5)[1:-1,1:-1]
    inside_lip=_smooth((distance-1)/max(1.,w*.045))
    tongue[:,:,3]=np.rint(tongue[:,:,3]*_smooth((lit+4)/19)*inside_lip)
    cavity[:,:,:3]=np.rint(color+inside_lip[:,:,None]*(lining-color))
    yy,xx=np.mgrid[:4*(h+14),:4*(w+8)]
    u=((xx+.5)/4-w/2-4)/(.5*w)
    y=(yy+.5)/4-7
    edge=np.interp((xx+.5)/4-4,cols,roof)
    line=_draw(ink*.85,.99*(abs(y-(cy-t+tilt*u*w/2))<np.sqrt(np.maximum(0,1-u*u))*max(.92,.023*w)))
    teeth=_draw([255,243,223],.93*((y>edge+.7)&(y<edge+max(1.55,.052*w))&(abs(u)<.78)))
    origin=(l-4,t-7)
    if not tongue[:,:,3].any():
        return None
    return [_piece("mouth",line,params,pose("line"),origin),
            _piece("mouthOpen",cavity,params,pose("open"),(l,t)),
            _piece("tongue",tongue,params,pose("tongue"),(l,t),"mouthOpen"),
            _piece("teeth",teeth,params,pose("teeth"),origin,"mouthOpen")]


def _lips(source, face_box):
    """Use the drawn resting smile and separate, volume-preserving open rims."""
    source_smile=_open_smile(source,face_box)
    if source_smile:
        return source_smile
    rest,cavity,teeth,tongue = _mouth(source,face_box)
    rest["original_stroke"]=True
    # Recover the nominal center and width from the aperture's source grid.
    # Its edges follow the same continuous curves as the deform callback.
    h,w = cavity["rgba"].shape[:2]
    ox,oy = cavity["x"],cavity["y"]
    y,x = np.mgrid[:4*(h+8),:4*(w+8)]
    u = ((x+.5)/4-4-w/2)/(w/2)
    v = ((y+.5)/4-4)/w
    gap = np.maximum(0,1-u*u)
    edge = (.37*gap)
    # Avoid an artificial fang. Hide the enamel as the aperture narrows.
    enamel = .058*gap+.008*np.exp(-((abs(u)-.57)/.11)**2)
    white = _draw([255,241,224],.99*((v>.014)&(v<enamel)&(abs(u)<.83)))
    params = rest["params"]
    show_teeth = teeth["deform"]
    def enamel_pose(xy,p):
        moved,alpha = show_teeth(xy,p)
        # Keep a rounded vowel dark behind the upper lip.
        purse = max(0,-p["ParamMouthForm"])**2*_smooth(p["ParamMouthOpenY"]/.42)
        return moved,float(alpha*(1-.94*purse))
    teeth = _piece("teeth",white,params,enamel_pose,(ox-4,oy-4),"mouthOpen")
    ink = source[source[:,:,3]>100,:3]
    tone = np.percentile(ink,10,axis=0)
    parts = [rest,cavity,teeth,tongue]
    aperture_pose = cavity["deform"]

    def rim(floor):
        def deform(xy,p):
            # Map each rim to the moving aperture, retaining ink thickness.
            t = (xy[:,0]-ox-w/2)/(w/2)
            baseline = oy+floor*.37*w*np.maximum(0,1-t*t)
            pts = np.column_stack((xy[:,0],baseline))
            moved,alpha = aperture_pose(pts,p)
            moved[:,1] += xy[:,1]-baseline
            return moved,alpha*float(_smooth((p["ParamMouthOpenY"]-.055)/.18))
        return deform
    upper = _draw(tone*.84,.88*(abs(v)<.012*np.sqrt(gap)))
    lower = _draw(tone+[30,7,7],.82*(abs(v-edge)<.012*np.sqrt(gap)))
    for i,(name,art) in enumerate((("lipUpper",upper),("lipLower",lower))):
        if art[:,:,3].any():
            layer = _piece(name,art,params,rim(i),(ox-4,oy-4),"jaw")
            layer["cell"] = 3
            parts.append(layer)
    # A tiny two-stroke mouth can disappear entirely in a bust shot. Preserve
    # the neutral drawing and widen the common aperture as the lips separate.
    face_width = face_box[2]-face_box[0]
    if w < .12*face_width:
        center = np.array([ox+w/2,oy])
        gain = min(1.85,.15*face_width/w)-1
        def speech(original):
            def deform(xy,p):
                moved,alpha = original(xy,p)
                amount = gain*_smooth(p["ParamMouthOpenY"]/.53)
                return center+(moved-center)*(1+amount),alpha
            return deform
        for part in parts[1:]:
            part["deform"] = speech(part["deform"])
        # Fade in one continuous smile instead of stretching the two dots.
        radius = .066*face_width
        pad = int(np.ceil(radius))+3
        origin = (round(center[0])-pad,round(center[1])-pad)
        yy,xx = np.mgrid[:8*pad,:8*pad]
        s = ((xx+.5)/4-pad)/radius
        arc = radius*(.12-.24*s*s)
        thickness = np.maximum(.85,.052*radius)*np.sqrt(np.clip(1-s**4,0,1))
        art = _draw(tone*.72,.96*(abs((yy+.5)/4-pad-arc)<thickness))
        original = rest["deform"]
        def closed(xy,p):
            moved,alpha = original(xy,p)
            return moved,alpha*(1-max(0,p["ParamMouthForm"]))
        def smile(xy,p):
            _,alpha = original(xy,p)
            return xy,alpha*max(0,p["ParamMouthForm"])
        rest["deform"] = closed
        parts.append(_piece("lipSmile",art,params,smile,origin,"jaw"))
    return parts


def _lip_paint(source, skin):
    """Exclude a skin-colored backing sometimes extracted with a closed lip."""
    l,t,r,b = _bounds(source,100)
    tile = source[t:b,l:r]
    under = skin[t:b,l:r]
    support = (tile[:,:,3]>118) & (under[:,:,3]>220)
    if not support.any() or b-t < .31*(r-l):
        return source
    delta = cv2.absdiff(tile[:,:,:3],under[:,:,:3]).max(axis=2)
    # A filled mouth has its own paint across the aperture. A skin patch
    # contains a narrow dark stroke surrounded by the original cheek color.
    if np.median(delta[support]) > 15:
        return source
    ink = support & (delta>32)
    if not ink.any() or np.ptp(np.where(ink)[1]) < .35*(r-l):
        return source
    cleaned = source.copy()
    cleaned[:,:,3] = 0
    alpha = _smooth((delta.astype(float)-10)/24)
    cleaned[t:b,l:r,3] = np.rint(alpha*tile[:,:,3])
    return cleaned


def _expressive_lips(source, face_box, params):
    parts = _lips(source,face_box)
    # Do this before the head is returned to its original tilt. The line,
    # tongue, rims and teeth must share the very same aperture transform.
    left,_,right,_ = _bounds(source,95)
    cx = (left+right)/2
    params.update(ParamMouthSkew=([-1,1],0),ParamMouthPout=([0,1],0))

    def wrap(base):
        def deform(xy,p):
            moved,opacity = base(xy,p)
            moved = moved.copy()
            dx = moved[:,0]-cx
            # Release the round vowel into a single closed stroke near silence.
            voiced = _smooth((p["ParamMouthOpenY"]-.02)/.22)
            moved[:,0] -= (.18+.22*voiced)*p["ParamMouthPout"]*dx
            moved[:,1] -= .21*p["ParamMouthSkew"]*dx
            return moved,opacity
        return deform

    for part in parts:
        part.update(params=[*part["params"],"ParamMouthSkew","ParamMouthPout"],
                    deform=wrap(part["deform"]))
    return parts


def build_details(images, portrait, params):
    """Return back-to-front face art and register independent expression controls."""
    params.update(ParamEyeBounce=([-1,0,1],0),ParamCheek=([0,1],0),ParamTear=([0,1],0),
                  ParamStarEye=([0,1],0),ParamEyeSmile=([0,1],0),
                  ParamPupil=([-1,0,1],0),ParamEyeLight=([0,1],1),
                  ParamBrowLAngle=([-1,0,1],0),ParamBrowRAngle=([-1,0,1],0))
    mouth=images["mouth"]
    peak=int(mouth[:,:,3].max())
    if 20<peak<145:
        # A one-pixel lip line can be entirely subpixel after roll correction.
        # Keep the observed hue and relative ink coverage for aperture fitting.
        mouth=mouth.copy()
        mouth[:,:,3]=np.rint(mouth[:,:,3].astype(float)*(192./peak))
    lips = _lip_paint(mouth,images["face"])
    for side in "lr":
        if "wink-"+side not in images:
            continue
        eye="ParamEye"+side.upper()+"Open"
        params[eye]=(params[eye][0],0)
        if _open_smile(lips,portrait.face_box) is not None:
            params["ParamMouthOpenY"]=(params["ParamMouthOpenY"][0],1)
    pieces = _eye_details(images,"r",portrait)+_eye_details(images,"l",portrait)
    pieces.extend(_expressive_lips(lips,portrait.face_box,params))
    for item in pieces:
        keys = {k:params[k][1] for k in item["params"]}
        _,alpha = item["deform"](np.zeros((1,2)),keys)
        if alpha==0:
            item["hidden"] = True
    return pieces
