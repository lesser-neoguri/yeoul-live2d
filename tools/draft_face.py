"""Local face keyforms for aligned, split See-through layers in canvas pixels.

The caller adds the head transform after these local expressions. The X axis
is always monotone, and on a vertical grid line so is Y, even when an aperture
is invisible. This keeps the mesh valid between adjacent keyforms.
"""
import numpy as np
from PIL import Image


def _smooth(x):
    a = np.clip(x, 0, 1)
    return a*a*(3-2*a)


def _bounds(image, threshold=0):
    y, x = np.nonzero(image[:, :, 3] > threshold)
    if not len(y):
        raise ValueError('Empty facial layer')
    return int(x.min()), int(y.min()), int(x.max()+1), int(y.max()+1)


def _piece(name, image, params, deform, origin=(0, 0), mask=None):
    x, y, x1, y1 = _bounds(image)
    item = dict(name=name, rgba=image[y:y1, x:x1].copy(),
                x=x+origin[0], y=y+origin[1], params=params, deform=deform)
    if mask is not None:
        item['mask'] = mask
    return item


def _draw(rgb, alpha, scale=4):
    """Filter coverage in premultiplied space, then return straight RGBA."""
    h, w = alpha.shape
    pixels = np.empty((h, w, 4), np.uint8)
    pixels[:, :, :3] = np.clip(rgb, 0, 255)
    pixels[:, :, 3] = np.clip(alpha*255, 0, 255)
    return np.array(Image.fromarray(pixels).resize((w//scale, h//scale), Image.Resampling.BOX))


def _eye(layers, side):
    # The PSD suffix is anatomical. The mesh suffix is screen-relative.
    label = 'L' if side == 'r' else 'R'
    def src(key):
        return layers[key+'-'+side]
    eye = 'ParamEye'+side.upper()+'Open'
    brow = 'ParamBrow'+side.upper()+'Y'
    direction = -1 if side == 'r' else 1
    white, lash, iris = src('eyewhite'), src('eyelash'), src('irides')
    left, top, right, bottom = _bounds(white, 100)
    w, h = right-left, bottom-top
    cx, cy = (left+right)/2, (top+bottom)/2

    # Estimate where the painted upper lash meets the sclera. Preserve its
    # thickness as the two rims converge, instead of flattening the whole eye.
    cut = white[top:bottom, left:right, 3] > 100
    columns = np.flatnonzero(cut.any(axis=0))
    rim = top+np.argmax(cut[:, columns], axis=0)
    radius = max(1, round(w*.035))
    kernel = np.hanning(2*radius+3)[1:-1]
    rim = np.convolve(np.pad(rim, radius, 'edge'), kernel/kernel.sum(), 'valid')

    def arc(x):
        u = (x-cx)/w
        return cy+h*.07+w*(.085*direction*u+.32*np.minimum(u*u, .44))

    def eyelid(xy, p, ink=False):
        x, y = xy.T
        a = p[eye]
        # Keep the mask narrow at handoff. A residual thickness of 2%
        # prevents degenerate triangles, including on invisible meshes.
        gap = .02+.98*a**1.16
        hinge = arc(x)
        py = hinge+(y-hinge)*gap
        if ink:
            edge = np.interp(x, left+columns+.5, rim)
            # Fold the soft crease down faster than the dark lash tips.
            above = np.minimum(y-edge, 0)
            py += (.71*above-.41*np.minimum(above+.087*w, 0))*max(0, 1-gap)
        return np.column_stack((x, py)), 1. if ink else float(_smooth((a-.09)/.06))

    def pupil(xy, p):
        x, y = xy.T
        a = p[eye]
        scale = 1-.55*max(0, a-1)
        dx = p['ParamEyeBallX']*w*.105
        dy = -p['ParamEyeBallY']*h*.105+(1-a)*h*.034
        return np.column_stack((cx+(x-cx)*scale+dx, cy+(y-cy)*scale+dy)), float(_smooth((a-.09)/.06))

    def eyebrow(xy, p):
        x, y = xy.T
        return np.column_stack((x, y-p[brow]*(.074*w-.035*direction*(x-cx)))), 1.

    # Taper the extracted skin patch below the lower rim. Keep the dark
    # eyelash marks, but avoid a second hard outline on the cheek.
    x0, y0, x1, y1 = _bounds(lash)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    lower = bottom-np.argmax(cut[::-1, columns], axis=0)
    below = (yy-np.interp(xx, left+columns, lower))/w
    patch = lash[y0:y1, x0:x1].copy()
    red, green, _, alpha = patch.astype(float).transpose(2, 0, 1)
    marks = .15+.85*_smooth((red-green-48)/31)
    feather = marks*_smooth((.115-below)/.065)*_smooth((alpha-115)/130)
    above = (np.interp(xx, left+columns, rim)-yy)/w
    crease = _smooth((above-.07)/.07)*_smooth((green-94)/40)
    soften = 1-crease*(1-.62*_smooth((red-green-24)/48))
    patch[:, :, 3] = np.rint(alpha*soften*(1-_smooth((below+.02)/.052)*(1-feather)))

    # A tapered ink line reinforces the original moving lash.
    # Keep the painted tips throughout the blink, with no swapped silhouette.
    ox, oy = int(left-.23*w), int(cy-.16*w)
    yy, xx = np.mgrid[:4*int(.52*w+2), :4*int(1.46*w+2)]
    x = ox+(xx+.5)/4
    t = (.54-direction*(x-cx)/w)/1.04
    dist = (oy+(yy+.5)/4-arc(x))/w
    thickness = .016*(1-t)+.026*np.sin(np.pi*t)
    pixels = lash[lash[:, :, 3] > 120, :3]
    ink = np.percentile(pixels, 13, axis=0)
    stroke = _draw(ink, .95*((t>=0)&(t<=1)&(abs(dist+.012)<thickness)))

    def reinforce(xy, p):
        return xy, float(1-_smooth(p[eye]/.15))

    return [
        _piece('white'+label, white, [eye], eyelid),
        _piece('iris'+label, iris, [eye, 'ParamEyeBallX', 'ParamEyeBallY'], pupil,
               mask='white'+label),
        _piece('lash'+label, patch, [eye], lambda xy, p: eyelid(xy, p, True), (x0, y0)),
        _piece('blink'+label, stroke, [eye], reinforce, (ox, oy)),
        _piece('brow'+label, src('eyebrow'), [brow], eyebrow),
    ]


def _mouth(source, face_box):
    # Match the tilt, line width and resting position of the drawn mouth.
    left, top, right, bottom = _bounds(source, 95)
    crop = source[top:bottom, left:right]
    visible = crop[:, :, 3] > 110
    green = crop[:, :, 1]
    y, x = np.nonzero(visible & (green <= np.percentile(green[visible], 17)))
    lo, hi = np.percentile(x, [1, 99])
    if hi-lo < .42*(right-left):
        lo, hi = 0, right-left
    w = max(12, min(hi-lo, .43*(face_box[2]-face_box[0])))
    cx, cy = left+(lo+hi+1)/2, top+np.median(y)+.5
    tilt = np.clip(np.polyfit(x, y, 1)[0], -.21, .21) if np.ptp(x)>2 else 0
    ox, oy = int(cx-w*.60), int(cy-w*.23)
    yy, xx = np.mgrid[:4*int(.82*w+2), :4*int(1.2*w+2)]
    u, v = 2*(ox+(xx+.5)/4-cx)/w, (oy+(yy+.5)/4-cy)/w
    gap = 1-u*u
    depth = .37*gap
    inside = (v>=0) & (v<=depth)
    rim = np.minimum(v, depth-v)
    # Gradients are authored in the open pose. Enamel and tongue retain
    # independent volumes and are clipped to the moving aperture at runtime.
    wash = _smooth((v+.02)/.32)[:, :, None]
    cavity = (1-wash)*[83, 32, 31]+wash*[168, 70, 60]
    cavity[rim<.019] = [103, 41, 33]
    dark = _draw(cavity, inside.astype(float))
    enamel = .056*gap + .055*np.maximum(0, 1-abs(u+.50)/.115)
    teeth = _draw([255, 242, 220], .99*((v>.015)&(v<enamel)&(abs(u)<.85)))
    tongue_edge = .163+.15*u*u-.018*u
    shine = np.exp(-((u+.24)/.16)**2-((v-.207)/.013)**2)[:, :, None]
    shade = _smooth((v-tongue_edge)/.09)[:, :, None]
    tongue = _draw([224, 103, 96]+shade*[29, 43, 34]+shine*[19, 60, 53],
                   .99*((v>tongue_edge)&(v<depth-.024)))

    params = ['ParamMouthOpenY', 'ParamMouthForm']

    def deform(part):
        def lips(xy, p):
            x, y = xy.T
            a, b = p[params[0]], p[params[1]]
            smile, frown = max(0, b), max(0, -b)
            purse = frown*frown*_smooth(a/.42)
            t = np.clip(2*(x-cx)/w, -1.12, 1.12)
            width = 1+.095*smile-.12*frown-.056*a-.43*purse
            dx = (x-cx)*width*(1+.29*purse*(1-t*t))
            handoff = _smooth((a-.08)/.057)
            curve = (.112*frown-.052*smile)*t*t
            if part == 'rest':
                py = y+tilt*(dx-(x-cx))+w*curve
                return np.column_stack((cx+dx, py)), float(1-handoff)
            line = cy+tilt*dx+w*(curve-.056*t*t*_smooth(a/.28)+purse*(.112*t*t-.076))
            height = .044+.956*a+.15*purse
            offset = y-cy
            if part == 'teeth':
                dy = offset*(.8+.2*height)
                alpha = _smooth((a-.075)/.275)
            elif part == 'tongue':
                # Anchor the tongue at the lower rim. As the mouth closes its
                # top retreats into the cavity before disappearing.
                dy = height*(offset+(1-a)*.074*w*_smooth((.34-offset/w)/.17))
                alpha = _smooth((a-.13)/.28)
            else:
                dy = height*offset
                alpha = handoff
            return np.column_stack((cx+dx, line+dy)), float(alpha)
        return lips

    return [
        _piece('mouth', source, params, deform('rest')),
        _piece('mouthOpen', dark, params, deform('open'), (ox, oy)),
        _piece('teeth', teeth, params, deform('teeth'), (ox, oy), 'mouthOpen'),
        _piece('tongue', tongue, params, deform('tongue'), (ox, oy), 'mouthOpen'),
    ]


def build_face(layers, face_box):
    """Return ordered artwork and expression callbacks. face_box is xyxy."""
    return _eye(layers, 'r')+_eye(layers, 'l')+_mouth(layers['mouth'], face_box)
