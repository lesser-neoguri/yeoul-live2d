"""Weight transfer in the unrotated source frame, shared by the neck and costume."""
from dataclasses import dataclass, asdict

import numpy as np

from export import smooth


def extent(images, key):
    if key not in images:
        return None
    y,x=np.nonzero(images[key][:,:,3]>115)
    if not len(y):
        return None
    top,bottom=np.percentile(y,[.5,99.5])
    return float(top),float(bottom),float(np.median(x))


def panel_drop(stance,images):
    """Measure a free hem below the knee independently of planted feet.

    Require substantial fabric *outside* both the leg and boot silhouette,
    on the same side over many rows. A cuff, ankle strap, fitted trouser or
    tiny stray pixel cannot turn a planted leg into a swinging panel.
    """
    s=stance
    if (not s.planted or s.trouser_legs or s.fitted_end is not None or
            not {"legwear","bottomwear"}<=images.keys()):
        return s
    d=s.unit
    support=images["legwear"][:,:,3]>115
    if "footwear" in images:
        support|=images["footwear"][:,:,3]>118
    length=s.ankle-s.hip
    if length<3.4*d:
        return s
    y0=max(0,round(s.hip+.35*length))
    y1=min(len(support),round(s.ankle+1.5*d))
    if y1-y0<d:
        return s
    line=support[y0:y1]
    tail=images["bottomwear"][y0:y1,:,3]>128
    if not tail.any():
        return s
    x=np.arange(tail.shape[1])
    ends=[]
    for side in (1,-1):
        # Reverse both masks to test each outer rail in the same coordinates.
        leg=line[:,::side]
        cloth=tail[:,::side]
        edge=leg.argmax(1)
        visible=leg.any(1)
        if np.count_nonzero(visible)<.94*d:
            continue
        outboard=cloth&(x[None,:]<edge[:,None]-.29*d)&visible[:,None]
        rows=np.flatnonzero((outboard.sum(1)>.15*d))
        if len(rows)<max(.85*d,.14*length) or np.ptp(rows)<.8*d:
            continue
        # Use a percentile of supported rows, rather than the lowermost tip
        # of an earring, tassel or pixel of a shoe.
        end=y0+float(np.percentile(rows,99.))
        if end>max(s.hip+.59*length,s.hip+2.15*d):
            ends.append(end)
    if not ends:
        return s
    from dataclasses import replace
    low=float(np.percentile(np.nonzero(tail)[0],99.8))+y0
    stop=min(low,max(ends)+.42*d)
    return replace(s,hem=max(float(s.hem or 0),stop),free_panel=True)


def trouser_support(layer, extent_y, shoes, unit):
    """Two long, separated trouser legs may be labelled as one skirt.

    A hem that only splits at the very bottom is still a free drape.
    Require a persistent pair of leg columns and, if present, matching
    locations at the two boot shafts. Do not rely on trouser colour.
    """
    if extent_y is None:
        return False
    start,end,_=extent_y
    if end-start<4.2*unit:
        return False
    profile=[]
    alpha=layer[:,:,3]>115
    for y in np.linspace(start+.40*(end-start),end-.15*unit,24).astype(int):
        intervals=np.flatnonzero(np.diff(np.r_[0,alpha[y],0])).reshape(-1,2)
        spans=[(l,r) for l,r in intervals if r-l>.17*unit]
        if len(spans)!=2:
            continue
        (l,m),(n,r)=spans
        if n-m<.025*unit or max(m-l,r-n)>1.95*unit or max(m-l,r-n)>2.35*min(m-l,r-n):
            continue
        profile.append((y,(l+m)/2,(n+r)/2,m-l,r-n))
    if len(profile)<17 or profile[-1][0]<end-.60*unit:
        return False
    widths=np.asarray(profile)[:,3:]
    if (widths[-5:].mean(0)>1.58*widths[:6].mean(0)).any():
        return False
    if shoes is None:
        return merged_ankle(layer,extent_y,unit) is not None
    # The trouser cuffs should enter the boots. An ankle-length dress
    # split above an empty strip of background must not become two knees.
    _,xl,xr,_,_=profile[-1]
    for x in (xl,xr):
        cuff=shoes[max(0,int(end-.62*unit)):int(end+.59*unit),
                    max(0,int(x-.48*unit)):int(x+.48*unit),3]
        if np.count_nonzero(cuff>115)<.045*unit*unit:
            return False
    return True


def merged_ankle(layer, legs, unit):
    """Detect a pair of complete feet painted into the leg layer.

    A seam at the bottom of a cropped thigh has neither the taper of an
    ankle nor the widening of the foot below it. Measure both silhouettes.
    """
    if legs is None or legs[1]-legs[0] < 5.7*unit:
        return None
    alpha = layer[:,:,3] > 115
    bottom = int(legs[1])
    rows = []
    for y in range(max(0, int(bottom-2.6*unit)),bottom):
        ends = np.flatnonzero(np.diff(np.r_[0,alpha[y],0])).reshape(-1,2)
        edges = [(l,r) for l,r in ends if r-l>.16*unit]
        if len(edges)==2:
            rows.append((y,*(r-l for l,r in edges)))
    if len(rows)<1.25*unit:
        return None
    y, *widths = np.array(rows).T
    ankles = []
    for width in widths:
        window = max(1, int(.14*unit))
        mean = np.convolve(width, np.ones(window)/window, mode='same')
        mid = np.flatnonzero((y > bottom-1.95*unit) & (y < bottom-.42*unit))
        if not len(mid):
            return None
        i = mid[mean[mid].argmin()]
        upper = width[y < y[i]-.23*unit]
        foot = width[y > y[i]+.15*unit]
        if (min(len(upper),len(foot))<.16*unit or mean[i]>1.22*unit or
                min(np.percentile(upper,80),np.percentile(foot,85)) < 1.13*mean[i]):
            return None
        ankles.append(float(y[i]))
    return min(ankles)


@dataclass(frozen=True)
class NeckFit:
    """Visible lower jaw, throat and the two medial shoulder edges in canvas space."""
    chin: float
    x: float
    shoulders: tuple
    width: float
    lower_face: float
    lift: float

    @classmethod
    def fit(cls, frame, images):
        if not {"face","neck","topwear"} <= images.keys():
            return None
        d=frame.unit
        neck=images["neck"][:,:,3]>127
        face=images["face"][:,:,3]>127
        h,w=neck.shape
        ny,nx=np.nonzero(neck)
        if not len(nx):
            return None
        cx=float(np.median(nx))
        # Measure the jaw over the actual throat rather than the bottom
        # of a tilted cheek or an isolated pixel elsewhere on the face.
        y,x=np.nonzero(face & (abs(np.arange(w)-cx)<.39*d))
        if not len(y):
            return None
        chin=float(np.percentile(y,99.96))
        depth=chin-frame.cy
        if depth<.35*d or depth>1.6*d:
            return None
        line=neck[max(0,int(chin-.04*d)):int(chin+.1*d)]
        width=float(np.median(line.sum(axis=1)))
        if not .21*d<width<1.24*d:
            return None
        clothing=images["topwear"][:,:,3]>127
        shoulders=[]
        for side in (-1,1):
            # Trace a band of fabric on both sides, avoiding the centre
            # neckline, straps and the outer tips of puffed sleeves.
            cols=np.flatnonzero((side*(np.arange(w)-cx)>.52*d)&
                                (side*(np.arange(w)-cx)<.86*d))
            band=clothing[:,cols]
            valid=band.any(axis=0)
            if valid.sum()<.15*d:
                return None
            ys=np.argmax(band[:,valid],axis=0)
            shoulders.append((float(np.median(cols[valid])),float(np.median(ys))))
        left,right=shoulders
        gap=(left[1]+right[1])*.5-chin
        if not (.08*d<gap<1.5*d and abs(left[1]-right[1])<.55*d):
            return None
        # A wide collar or a bare chest can start well below the neck.
        # The neck mask must support the measured shoulder height.
        if ny.max()<chin+.62*gap or abs(cx-frame.cx)>.53*d:
            return None
        target=max(.46*width,.27*depth)
        lift=min(.26*d,.51*gap,max(0.,gap-target),max(0.,ny.max()-chin-.48*width))
        return cls(chin,cx,tuple(shoulders),width,float(depth),float(lift))

    def raise_collar(self,x,y,waist):
        # Ease in below the jaw so that a choker retains clearance. Keep
        # lower clothing and the crop edge registered to the original.
        span=max(self.width,2.65*self.lift)
        t=y-self.chin+.11*span
        sides=smooth((np.abs(x-self.x)/self.width-.34)/.85)
        # The necklace is stiffer than the open shoulder line.
        amount=.73+.27*np.maximum(sides,smooth((t-span)/span))
        return self.lift*amount*smooth(t/span)*(1.-smooth((t-span)/max(span,waist-self.chin-span)))

    def head_correction(self,portrait,a,b):
        (xl,yl),(xr,yr)=self.shoulders
        slope=np.clip((yr-yl)/max(1.,xr-xl),-.42,.42)
        return _neck_motion(portrait,a,b,self.x,self.chin,.84*self.width,.074*self.lower_face,slope)


def _neck_motion(portrait,a,b,x,chin,side,rise,slope=0.):
    """Limit the common head motion in torso space, including painted roll."""
    anchor=np.array([x,chin])
    if portrait.registration is not None:
        anchor=portrait.registration @ np.r_[anchor,1.]
    delta=np.array(portrait.surface.contour(*anchor,a,b))-anchor
    if portrait.registration is not None:
        delta=portrait.to_canvas[:,:2] @ delta
    # Measure clearance normal to the shoulder line, as in neckline_check.
    # With a tilted torso, even a purely horizontal yaw can stretch the neck.
    basis=np.array([[1.,slope],[-slope,1.]])/np.hypot(1.,slope)
    limits=np.array([side,rise])
    move=basis.T @ (limits*np.tanh((basis @ delta)/limits))-delta
    if portrait.registration is not None:
        move=portrait.registration[:,:2] @ move
    return move


def head_support(portrait,a,b):
    """A sloped or missing collar need not leave the skull unsupported."""
    frame=portrait.body_frame
    collar=getattr(frame,"collar",None)
    if collar:
        return collar.head_correction(portrait,a,b)
    socket=getattr(getattr(portrait,"skeleton",None),"neck_socket",None)
    if not socket:
        return 0.,0.
    # nape.attach accepted this contact only after sampling the painted
    # neck under the jaw. Do not synthesize a collar or move the clothing.
    lower=np.clip(frame.chin-frame.cy,.5*frame.unit,1.6*frame.unit)
    return _neck_motion(portrait,a,b,socket["x"],frame.chin,.85*socket["width"],.116*lower)


@dataclass(frozen=True)
class Stance:
    neck: float
    hip: float
    ankle: float
    center: float
    unit: float
    planted: bool
    hem: float | None
    foot_layer: str | None = None
    waist: float | None = None
    rib_center: float | None = None
    knee_center: float | None = None
    collar: NeckFit | None = None
    cropped: bool = False
    shoulder_span: float | None = None
    knee_y: float | None = None
    leg_axes: tuple | None = None
    fitted_end: float | None = None
    buoyancy: int = 60
    trouser_legs: bool = False
    free_panel: bool = False
    continuous_drape: bool = False

    @classmethod
    def fit(cls, frame, images):
        neck=float(frame.py)
        legs=extent(images,"legwear")
        shoes=extent(images,"footwear")
        skirt=extent(images,"bottomwear")
        torso=extent(images,"topwear")
        available=max(1.,frame.h-neck)
        d=min(float(frame.unit),available*.28)
        foot_layer=None
        trousers=legs is None and skirt is not None and trouser_support(
            images["bottomwear"],skirt,images.get("footwear"),d)
        leg_key="bottomwear" if trousers else "legwear"
        if trousers:
            legs,skirt=skirt,None
        ankle=float(frame.h)
        if legs and legs[0]>neck+1.5*d:
            if shoes and shoes[0]-legs[0]>3.3*d and legs[1]>=shoes[0]-.5*d:
                foot_layer="footwear"
                ankle=shoes[0]-.6*d
            elif not shoes:
                fused=merged_ankle(images[leg_key],legs,d)
                if fused is not None:
                    ankle=fused
                    foot_layer=leg_key
        planted=foot_layer is not None
        knee_center=None
        cropped=bool(not planted and torso and torso[1]>frame.h-.40*d and
                     (not legs or legs[0]>frame.h-.55*d))
        if planted:
            hip=legs[0]
            if skirt and neck+1.8*d<skirt[0]<hip-1.1*d:
                hip=skirt[0]+1.1*d
            knee=round((hip+ankle)*.5)
            yy,xx=np.nonzero(images[leg_key][:,:,3]>115)
            waist_band=xx[yy<legs[0]+1.65*d]
            knee_band=xx[np.abs(yy-knee)<.34*d]
            center=float(np.mean(waist_band)) if len(waist_band) else legs[2]
            knee_center=float(np.mean(knee_band)) if len(knee_band) else legs[2]
        else:
            # For a cropped portrait the pelvis may be outside the canvas.
            # Derive the virtual joint from eye spacing and the visible span.
            span=np.clip(4.25*frame.unit,.86*available,1.53*available) if cropped else min(.70*available,3.9*d)
            hip=neck+float(span)
            center=torso[2] if torso else frame.px
        hem=None
        if (planted and skirt and skirt[0]<hip+.35*d and
                hip+1.45*d<skirt[1]<ankle-.5*d):
            hem=skirt[1]
        waist=neck+.73*(hip-neck)
        if skirt and neck+.5*(hip-neck)<skirt[0]<hip-.12*(hip-neck):
            waist=skirt[0]
        return cls(neck,hip,ankle,float(center),d,planted,hem,foot_layer,waist,
                   float(frame.px),knee_center,getattr(frame,"collar",None),cropped,
                   trouser_legs=trousers,fitted_end=legs[1] if trousers else None)

    def report(self):
        return asdict(self)

    def bands(self,y):
        span=max(1.,self.hip-self.neck)
        t=(y-self.neck)/span
        mid=(self.waist-self.neck)/span if self.waist is not None else .73
        # Smooth transfer through the lumbar joint with a continuous tangent.
        spine=.77*smooth((t-.04)/.96)+.23*smooth((t-.16)/max(.32,mid-.16))
        lower=np.clip((y-self.hip)/max(1.,self.ankle-self.hip),0.,1.)
        if self.knee_y is not None:
            # Map the measured knee to the peak of the flex curve, keeping C1 continuity.
            at=(self.knee_y-self.hip)/(self.ankle-self.hip)
            lower=lower*(1.-at)/(at+(1.-2.*at)*lower)
        if self.planted:
            # Most of a straight leg turns about the foot. Ease only at
            # the sockets, instead of stretching the middle of the shin.
            support=np.maximum(0.,1.-lower+.075*np.sin(2*np.pi*lower))
        else:
            # Only an identified foot is a ground constraint. A crop line
            # carries the motion through to the lower back and the sleeves.
            fade=.21 if self.cropped else .40
            support=1.-fade*smooth((y-self.neck)/max(1.,self.ankle-self.neck))
        return t,spine,lower,support

    def offset(self,x,y,turn,roll,rise,breath,cloth=0.,sway=0.,shift=0.,pitch=0.):
        """Pose the spine in canvas pixels. Share the clavicle with the neck pivot."""
        d=self.unit
        # Fit the garment in rest space *before* turning it. Adding a
        # second vertical displacement after the turn can invert the collar.
        lift=self.collar.raise_collar(x,y,self.waist) if self.collar else 0.
        y=y-lift
        t,spine,lower,support=self.bands(y)
        ribs=self.center if self.rib_center is None else self.rib_center
        axis=ribs+(self.center-ribs)*spine
        if self.knee_center is not None:
            axis=axis+(self.knee_center-self.center)*smooth(lower/.48)
        width=2.05 if self.shoulder_span is None else np.clip(self.shoulder_span/(1.43*d),1.48,2.65)
        u=width*np.tanh((x-axis)/(width*d))
        side=np.tanh(1.55*u)
        # Rotate a single trunk about a translating pelvis. Linear changes
        # in height at each spinal band would pump the length of the torso.
        travel=.59*sway+.26*shift+.22*turn-.055*roll
        tilt=.068*roll+.029*turn+.029*shift-.018*sway
        lever=np.clip((self.hip-y)/d,0.,(self.hip-self.neck)/d+.36)
        lean=lever*np.sin(tilt)
        bank=tilt*(1.-spine)-(.029*roll+.014*turn)*spine
        dx=travel+lean+u*(np.cos(bank)-1.)
        dy=lever*(1.-np.cos(tilt))+u*np.sin(bank)
        # Account for the original lean of the painted spine as well.
        dy+=(axis-self.center)/d*np.sin(tilt)*(1.-smooth(lower/.21))
        dx-=.048*turn**2*u*(1.-spine)
        # Move the pelvis, torso and neck socket together. The same map is
        # evaluated for the head, both arm parents and the full body grid.
        float_gain=self.buoyancy/100.
        carried=1.-smooth(lower/.51) if self.planted else 1.
        dy-=(.061+.083*float_gain)*rise+(.014+.093*float_gain*carried)*breath
        dx+=float_gain*carried*.033*breath
        if self.planted:
            knee=16*lower**2*(1.-lower)**2
            bow=smooth((min(-pitch,-rise)-.13)/.58)
            # Transfer weight into the legs. For each measured chain, solve
            # the change in vertical reach for the new horizontal reach.
            if self.leg_axes is not None:
                arcs=[]
                tracks=[]
                for (hx,hy),(kx,ky),(ax,ay) in self.leg_axes:
                    def arc(width,height):
                        w=width/d
                        h=height/d
                        delta=.5*travel
                        return h-np.sqrt(max(.64*h*h,h*h+2*w*delta-delta**2))
                    thigh=arc(kx-hx,ky-hy)
                    shin=arc(ax-kx,ay-ky)
                    arcs.append(thigh+shin+(shin-thigh)*smooth(lower/.50))
                    tracks.append(hx+2*(kx-hx)*np.minimum(.5,lower)
                                  +2*(ax-kx)*np.maximum(0.,lower-.5))
                mid=(tracks[0]+tracks[1])*.5
                gap=tracks[1]-tracks[0]
                # Fade the left/right difference when the legs cross.
                mix=.5+.5*np.tanh((x-mid)*3.6*gap/(gap*gap+1.3*d*d))
                bend=arcs[0]+(arcs[1]-arcs[0])*mix
                dy+=.79*spine*bend
            dx+=knee*(.043*turn-.038*rise*side+.087*bow*side)
            dy+=knee*(.017*turn*side-.017*rise+.074*bow)
        if self.hem and cloth:
            edge=smooth((y-self.hip)/(self.hem-self.hip))
            dx+=.48*cloth*edge
            dy-=.073*cloth*edge*u
        return d*support*dx,d*support*dy-lift


def bind(stance,pieces,params,chains,pendulum,delay=60):
    """Use the same vertical input on every body-space attachment."""
    if stance.hem:
        params["ParamClothHem"]=([-1,0,1],0)
        chain=pendulum(["ParamClothHem"],1.75,.1)
        # Move the drape's carrier in step with the loose edge chains.
        # Cubism's Delay is an integration step, so smaller is slower.
        tuning=(delay-60.)/100.
        for vertex in chain.get("Vertices",[])[1:]:
            vertex["Delay"]*=1.-.29*tuning
            vertex["Mobility"]+=.068*tuning
            vertex["Acceleration"]*=1.-.34*tuning
        chain["Input"]=[dict(Source=dict(Target="Parameter",Id="ParamBody"+channel),
                             Type=kind,Weight=weight,Reflect=True)
                        for channel,kind,weight in (("AngleX","X",68),("AngleZ","Angle",18),("Sway","X",14))]
        chains.append(("Hem",chain))
    for piece in pieces:
        if "ParamBodyAngleX" not in piece["params"]:
            continue
        # Some sleeves and their buttons share parameter lists.
        piece["params"]=[*piece["params"],"ParamBodyAngleY","ParamBodySway","ParamBodyShift"]
        if stance.planted and piece["name"]==("bottomwear" if stance.trouser_legs else "legwear"):
            piece["params"].append("ParamAngleY")
        if stance.hem and (piece["name"]=="bottomwear" or piece.get("on_panel") or
                           (piece.get("group")==("Accessory","Dress") and
                            piece["y"]+piece["rgba"].shape[0]>stance.hip)):
            piece["params"].append("ParamClothHem")
