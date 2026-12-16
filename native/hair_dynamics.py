"""Travelling bends in the level head frame, shared by neighbouring hair cuts."""
import numpy as np
from export import smooth

POWER = "ParamHairPower"
DRIVE, DELAY, TIP = "ParamTrailDrive", "ParamTrailDelay", "ParamTrailTip"
CHANNELS = {True: (DRIVE, DELAY, TIP),
            False: ("ParamLockDrive", "ParamLockDelay", "ParamLockTip")}
DEFAULT = 60
PRESETS = {"HairBase": 0, "HairStrong": 60, "HairExtreme": 100}


def lengths(p, images):
    """Measure the free length after undoing the input portrait's roll."""
    spans = {}
    p.fall_centers = {}
    for rear, layer in ((True, "back hair"), (False, "front hair")):
        y, x = np.nonzero(images[layer][:, :, 3] > 96)
        h = (y-p.cy-p.slope*(x-p.cx))/p.unit
        # Use a common scale across the parting. Ignore sparse mask noise.
        end = np.percentile(h, 99.45) if len(y) else 0.
        spans[rear] = float(np.clip(end+.29, .88, 7.5))
        u = (x-p.cx)/p.unit
        loose = (h+.29) > .56*spans[rear]
        halves = []
        for sign in (-1, 1):
            band = (sign*u)[loose & (sign*u > .2)]
            halves.append(float(np.median(band)) if len(band) else 1.)
        p.fall_centers[rear] = halves
    return spans


def curl_weight(locks, unit, chin, span):
    """Detect turns in the ends of painted locks in level head coordinates."""
    # Measure local arcs, rather than the overall root-to-tip direction.
    # Long straight sections above a ringlet would dilute its curvature.
    evidence = []
    for lock in locks:
        if lock.get("fixed") or len(lock.get("guide", ())) < 3:
            continue
        xy = np.asarray(lock["guide"], dtype=float)
        start = np.flatnonzero(xy[:, 1] >= chin-.06*unit)
        if not start.size:
            continue
        low = xy[start[0]:]
        if len(low) < 3:
            continue
        arc = np.linalg.norm(np.diff(low, axis=0), axis=1).sum()/unit
        chord = np.linalg.norm(low[-1]-low[0])/unit
        turn = smooth((1.-chord/max(arc,.01)-.032)/.11)
        reach = smooth((arc-.31)/.43)
        lateral = smooth((np.ptp(low[:, 0])/unit-.125)/.14)
        evidence.append(turn*reach*lateral)
    # Adjacent cuts share a field. A single thin hook should not override
    # the shape of an otherwise straight fall.
    strong, second = sorted([0., 0., *evidence], reverse=True)[:2]
    return float((.67*strong+.33*second)*smooth((span-1.58)/.78))


def lock_bearing(p, u, v):
    """Sample a common yaw and pitch response across the width of a curl."""
    strength = getattr(p, "curl_weight", 0.)
    if not strength:
        return u
    left, right = (min(1.05, s) for s in p.fall_centers[False])
    # Cap the gradient across the parting even with widely spaced locks.
    radius = max(.48, .36*(left+right))
    mix = smooth(.5+.5*u/radius)
    middle = right*mix-left*(1.-mix)
    return u+.91*strength*smooth((v-.39)/1.04)*np.clip(middle-u, -.85, .85)


def reach_factor(span):
    """Length in eye spacings. Saturate for very long hair, independent of DPI."""
    return float(smooth((span-.65)/3.8))


def strand_links(arc,unit):
    """Bound the number of independent rotations by both reach and mesh resolution."""
    preferred=3+int(arc>=1.1*unit)+int(arc>=2.1*unit)
    return max(2,min(preferred,int(arc/5.)))


def tip_keys(span):
    """Sample the high curvature part of the swing before tangent saturation.

    Only the last joint needs the extra pair. A three-link tensor product on
    all axes would quadruple the number of deformer keys on large canvases.
    """
    reach=reach_factor(span)
    if reach<.06:
        return [-1.,0.,1.]
    pivot=round(.60-.22*reach,3)
    return [-1.,-pivot,0.,pivot,1.]


def own_channels(lock):
    """Never count a parent's bindings or the intensity slider as local joints."""
    return lock["own_params"] if "own_params" in lock else lock["params"][:2]


def tune_strand(chain,ratio):
    """Spread the measured free length over successively softer pendulum links."""
    reach=reach_factor(ratio)
    links=chain["Vertices"][1:]
    total=sum(v["Radius"] for v in links)*(.92+.26*reach)
    # Retain a responsive upper segment. A longer, slower last link carries
    # the wave after a reversal. Delay in Cubism is the integration step.
    taper=.04+.19*reach
    y=0.
    for j,v in enumerate(links):
        t=j/(len(links)-1)
        v["Radius"]=total/len(links)*(1.+taper*(2*t-1))
        y+=v["Radius"]
        v["Position"]["Y"]=y
        v["Delay"]*=1.05-(.17+.16*reach)*t
        v["Mobility"]=float(np.clip(v["Mobility"]+.012+(.036+.018*reach)*t,.75,.87))
        v["Acceleration"]*=1.-(.08+.13*reach)*t


def free_end(chain, piece, ratio):
    """Separate the response of a long fall from its neighbours' depth layers.

    The outer curve is in eye spacings. A lock hidden behind the torso when
    facing the camera is often the first to swing into view on a turn. Its
    hanging length still contributes mass even when its measured exposure is
    close to zero. Only independent, descending guides get the longer lever.
    """
    if (piece.get("interior") or piece.get("branch_of")
            or piece.get("band") not in ("RearOuter","RearInner","Nape")):
        return 0.
    drop=piece["tip"][1]-piece["root"][1]
    fall=float(smooth((ratio-1.6)/3.3)) if drop>0 else 0.
    if fall<=0.:
        return 0.
    # The individual links used to saturate at shoulder length. Spread
    # the inertia along the lower half, keeping the root's quick response.
    open_air=float(np.clip(piece.get("exposure",0.),0.,1.))
    depth=float(np.clip(.58+4.*piece.get("offset",0.),0.,1.))
    loose=.7*depth+.3*open_air
    inertia=fall*(.24+.44*loose+.32*smooth((ratio-3.)/5.))
    links=chain["Vertices"][1:]
    y=0.
    for j,link in enumerate(links):
        t=j/(len(links)-1)
        link["Delay"]*=1.-.115*inertia*t
        link["Radius"]*=1.+.31*inertia*t
        y+=link["Radius"]
        link["Position"]["Y"]=y
    return float(fall*(.62+.58*loose))


def chain(rear=True, span=4.):
    """Output joint angles relative to the preceding link, in root-to-tip order."""
    # Track lateral acceleration even if the face remains centred. Roll on
    # the screen has opposite sign to rightward travel in the head frame.
    weight = (25,28,13,-13,21) if rear else (40,21,12,-15,12)
    inputs = [dict(Source=dict(Target="Parameter", Id="Param"+key), Type="X",
                   Weight=abs(w), Reflect=w>0)
              for key,w in zip(("AngleX","BodyShift","BodyAngleX","AngleZ","BodySway"),weight)]
    vertices = [dict(Position=dict(X=0, Y=0), Radius=0, Delay=1, Mobility=1, Acceleration=1)]
    outputs = []
    # The distal link keeps its velocity during a reversal. Short cheek
    # curls settle before the longer locks behind the shoulders.
    fall = reach_factor(span)
    length = (.72 + .43*fall) * (1. if rear else .91)
    links = [(4., .86, .84, 1.46, 2.12),
             (5.1, .735-.045*fall, .869, 1.17, 2.02),
             (6.1, .67-.060*fall, .884, 1.08-.12*fall, 1.73)]
    for i, (key, link) in enumerate(zip(CHANNELS[rear], links), 1):
        radius, delay, mobility, accel, scale = link
        radius *= length
        vertices.append(dict(Position=dict(X=0, Y=vertices[-1]["Position"]["Y"] + radius),
                             Radius=radius, Delay=delay, Mobility=mobility, Acceleration=accel))
        outputs.append(dict(Destination=dict(Target="Parameter", Id=key), VertexIndex=i,
                            Type="Angle", Scale=scale, Weight=100, Reflect=False))
    norm = dict(Minimum=-6, Maximum=6, Default=0)
    return dict(Input=inputs, Output=outputs, Vertices=vertices,
                Normalization=dict(Position=norm, Angle=norm))


def _ramp(t, start, width):
    """Integral of smoothstep. No kink at a change in tangent."""
    s = np.clip((t-start)/width, 0., 1.)
    return width*s**3*(1.-.5*s) + np.maximum(t-start-width, 0.)


def grid(p, x, y, rear, drive, delay, tip, power, kind=None):
    """Integrate successive tangents, allowing opposite bends during recovery."""
    d = p.unit
    u = (x-p.cx)/d
    v = (y-p.cy)/d-p.slope*u
    span = p.hair_spans[rear]
    side = np.tanh(.85*u)
    # Across a very long fall, a fixed phase difference creates excessive
    # lateral compression when three consecutive tangents reverse. Bound
    # the gradient of the stagger, keeping the full swing at either end.
    stagger = side*min(1., (5.6/span)**2)
    # Adjacent mesh cuts must have identical displacement at shared edges.
    # Slightly stagger the transition between links across the width.
    t = np.maximum(0., v+.29)/span
    t = np.minimum(t, 1.) + .26*np.tanh(np.maximum(t-1., 0.)/.26)
    if not rear and getattr(p, "curl_weight", 0.):
        # Spending the full tangent in the last few rows turns a painted
        # loop into an ellipse. Shift some bend toward the stem. The end
        # still travels with the delayed tangent and the mapping stays
        # monotone even for a fully closed ringlet.
        t += p.curl_weight*(.205*_ramp(t, .08, .23)-.98*_ramp(t, .63, .27))
    root = _ramp(t, .015, .34)
    # Give the distal joint a longer lever on long hair. The stagger stays
    # within the preceding joint even at the edge of the silhouette.
    fall = reach_factor(span)
    middle = _ramp(t, .125-.04*fall + .032*stagger, .38)
    last_start=.278-.047*fall-.034*stagger
    end = _ramp(t, last_start, .39)
    # Leave useful travel above the normal setting. The distal tangent has
    # its own intermediate keys, so normal motion no longer needs near-max
    # gain to overcome linear interpolation between fully bent end poses.
    exponent=.82-.09*smooth((span-.95)/2.7)
    amplitude = (power/100.)**exponent * ((1.09 if rear else 1.)+.155*fall)
    # The solver outputs differences between directions. Reconstruct the
    # three local tangents before integrating their horizontal/vertical parts.
    # At the free end, trade immediate root rotation for delayed curvature.
    # Use the same joint transition for the lateral tangent and curl lift.
    angles = amplitude*np.tanh([.95*drive, 1.12*drive + 1.64*delay,
                                .48*drive + 1.02*delay + 2.34*tip])
    angles[2]=np.clip(1.24*angles[2],-1.22,1.22)
    dx = np.zeros_like(u)
    dy = np.zeros_like(u)
    for angle, reach in zip(angles, (root-middle, middle-end, end)):
        dx += span*reach*np.sin(angle)
        dy -= span*reach*(1.-np.cos(angle))*.53
    if rear:
        # The protected nape follows the middle joint sooner than the free
        # outer layers. Start the difference below the shoulder attachment.
        phase={"RearSide":-.068,"BackVolume":.017,"Nape":.097}.get(kind,0.)*fall
        final=np.clip(angles[2]+phase*(angles[1]-angles[2]),-1.22,1.22)
        fade=_ramp(t,.385-.03*stagger,.45)
        dx+=span*fade*(np.sin(final)-np.sin(angles[2]))
        dy+=span*fade*.53*(np.cos(final)-np.cos(angles[2]))
    # Turn the painted curl gently across its width, without detaching
    # the two sides at the cheek or pulling the crown along.
    left, right = p.fall_centers[rear]
    center = np.where(u < 0., -left, right)
    width = min(.86, .27*span)
    across = width*np.tanh((u-center)/width)*smooth(np.abs(u)/.8)
    lean = smooth((t-.16)/.52)
    turn = smooth((t-last_start)/.39)
    tangent = (1-turn)*np.sin(angles[1])+turn*np.sin(angles[2])
    # Budget transverse twist by free length. In a tight reversal the two
    # halves converge near the parting. A fixed lift there can fold a cell.
    twist=.68*smooth(span/2.6)
    dy -= twist*(.27*across + .112*side)*lean*tangent
    if rear:
        # Turn the cross-section with the fall. Shearing sideways alone
        # stretches one diagonal guide as much as it shortens its neighbour.
        # A bounded lever leaves room for a reversal even on very wide art.
        slope=dx/(.42+span*np.maximum(.14,t))
        dy-=.72*smooth((span-2.6)/3.85)*2.22*np.tanh(u/2.22)*smooth((t-.12)/.68)*slope
    return np.column_stack(((x+d*dx)/p.w, (y+d*(dy+p.slope*dx))/p.h))
