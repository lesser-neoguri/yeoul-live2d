"""Fit a continuous scalp and two hanging lengths to a high twin-tail silhouette."""
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from export import smooth
from portrait_depth import Scalp


def fit_tails(p, layers):
    """Locate two concave joins, each between the crown and a raised tail."""
    d = p.unit
    rear = layers['back hair'][:,:,3] > 135
    left,_,right,_ = p.face_box
    center = (left+right)/2
    start = rear.argmax(axis=0).astype(float)
    start[~rear.any(axis=0)] = p.h
    line = gaussian_filter1d(start, max(1,.012*d))
    x = np.arange(p.w)
    top = float(np.percentile(line[abs(x-center)<.24*d], 10))
    if not 1.35*d < p.cy-top < 3.3*d:
        return None
    peaks,props = find_peaks(line, prominence=.10*d)
    pair = []
    for sign in (-1,1):
        candidates = []
        for col,prominence in zip(peaks,props["prominences"]):
            y = line[col]
            r = sign*(col-center)
            if not .86*d < r < 1.61*d or not top+.34*d < y < p.cy-.55*d:
                continue
            outside = (x-col)*sign > .10*d
            # A knot has both a lifted outer arc and long hair below it.
            band = rear[round(p.cy):round(p.cy+1.5*d),outside]
            if not band.size or np.percentile(band.sum(axis=1),20) < .36*d:
                continue
            if np.sum(line[outside] < y-.06*d) < .15*d:
                continue
            candidates.append((prominence, int(col), float(start[col])))
        if not candidates:
            return None
        pair.append(max(candidates)[1:])
    (lx,ly),(rx,ry) = pair
    if abs(ly-ry) > .38*d or abs((lx+rx)/2-center) > .21*d:
        return None
    # If the visible crown belongs to the bangs, leave their existing seam alone.
    if top > p.cy-p.dome_height*d-.12*d:
        return None
    return TailFit(p,top,pair)


class TailFit(Scalp):
    def __init__(self,p,top,pair):
        self.knots = pair
        super().__init__(p.unit,(pair[0][0]+pair[1][0])*.5,top,
                         (pair[1][0]-pair[0][0])*.545,.60*(p.cy-top))

    def hanging(self,x,y,a,b):
        # A knot rotates around the same skull as the face. Its shaft is
        # behind the ears. The distal locks hang back farther than the knot.
        d = self.d
        s = np.clip((x-self.x)/(.68*d),-1.,1.)
        left,right = self.knots
        px = self.x+s*(right[0]-left[0])*.5
        py = (left[1]+right[1])*.5+s*(right[1]-left[1])*.5+.13*d
        u,v = (x-px)/d,(y-py)/d
        length = smooth((v-.08)/1.87)
        yaw,pitch = .52*a,-.24*b
        side = s*a
        depth = -.18-.37*length
        # Foreshorten the receding knot, expose the opposite tail, and
        # retain the painted bend at the tie through diagonal turns.
        dx = (np.cos(yaw)-1)*(px-self.x)/d + np.sin(yaw)*depth
        dx += u*(-.155*side-.049*a*a)*(1-.60*length)
        dx += .066*b*s*length-.045*b*a
        dy = np.sin(pitch)*(depth-.78*np.sin(yaw)*s)
        dy += -.083*side*np.clip(v,-.6,1.6)+.06*a*a
        dy += .09*side*(1-length)-.032*a*u
        return dx,dy

    def bind_bows(self, ornaments, parent, flow):
        """A knot and its tail share a rigid pivot. Only the loose bow ends lag."""
        ties = []
        for item in ornaments.copy():
            x,y = item["x"],item["y"]
            h,w = item["rgba"].shape[:2]
            for tag,(px,py) in zip("LR",self.knots):
                if not (x <= px < x+w and y <= py < y+h and w < 1.35*self.d):
                    continue
                anchor = [px,round(py+.13*self.d)]
                def flutter(xy,p,root=anchor):
                    radius = (xy[:,1]-root[1])/self.d
                    free = smooth((radius-.12)/1.33)
                    return xy+free[:,None]*self.d*np.array([.083*p[flow[0]],.038*p[flow[1]]]),1.
                item.update(parent=parent,support="BackHair"+tag+"Base",anchor=anchor,
                            params=list(flow),deform=flutter)
                ornaments.remove(item)
                ties.append(item)
                break
        return ties

    def cast(self, source, receivers, side, cap=False):
        """A soft contact shadow follows the caster, clipped to the tail below."""
        d = self.d
        sigma = (.056 if cap else .031)*d
        pad = round(3*sigma)
        a = np.pad(source["rgba"][:,:,3],pad)
        blur = cv2.GaussianBlur(a,(0,0),sigma)
        art = np.empty((*blur.shape,4),np.uint8)
        art[:,:,:3] = (19,11,31)
        art[:,:,3] = blur
        inherited = source.get("deform")
        sign = -1 if side=="L" else 1
        def shadow(xy,values):
            u = sign*values["ParamAngleX"]/30
            v = values["ParamAngleY"]/30
            if inherited:
                xy,_ = inherited(xy,values)
            if cap:
                offset = [sign*(.038+.097*max(u,0)),.066+.042*v]
                strength = .28+.19*max(u,0)
            else:
                offset = [sign*(.034-.012*u),.061-.017*v]
                strength = .34+.08*max(u,0)
            return xy+d*np.array(offset),strength
        return dict(name=("capShade" if cap else "bowShade")+side,rgba=art,
                    x=source["x"]-pad,y=source["y"]-pad,cell=16,hidden=True,
                    masks=[p["name"] for p in receivers if p.get("tail")==side],
                    params=[*source["params"],"ParamAngleX","ParamAngleY"],
                    parent=source["parent"],deform=shadow)

    def stack(self,rear,ties):
        # Occlusion is geometric. The far bow crosses behind the skull
        # gradually while the opposite tail opens out.
        cap = rear[-1]
        yield from rear[:-1]
        for side in "LR":
            yield self.cast(cap,rear,side,cap=True)
        for tie in ties:
            yield self.cast(tie,rear,"L" if tie["anchor"][0]<self.x else "R")
            yield tie
        yield cap

    def split(self,rgba,face_box,visibility,hair_layers=68):
        """Cut at the ties before tracing, so each tail has its own roots."""
        from draft_hair import split_hair
        d = self.d
        yy,xx = np.ogrid[:rgba.shape[0],:rgba.shape[1]]
        keep = np.ones(rgba.shape[:2],bool)
        results = []
        for sign,(kx,ky),tag in zip((-1,1),self.knots,'LR'):
            h = (yy-ky)/d
            # Follow the curve behind the bow, then return to the nape.
            edge = .112*smooth(h/.65)-.36*smooth((h-.85)/.73)
            dist = sign*(xx-kx)/d-edge
            keep &= dist <= 0
            # Hide an overlapping root under the cap for the opening side.
            overlap = .225*smooth(h/.16)
            tail = rgba.copy()
            tail[:,:,3][(dist < -overlap) | (sign*(xx-self.x)<.68*d)] = 0
            # Exclude the hidden underside of the head from the loose ends.
            tail[:,:,3][(h>1.35)&(h<1.70)&(sign*(xx-self.x)<.84*d)] = 0
            locks = split_hair(tail,'back hair',face_box,visibility=visibility,hair_layers=hair_layers)
            if not any(p["fixed"] for p in locks) or not any(not p["fixed"] for p in locks):
                return None
            rename = {p["name"]:p["name"].replace("BackHair","BackHair"+tag) for p in locks}
            for lock in locks:
                lock["name"] = rename[lock["name"]]
                lock["branch_of"] = rename.get(lock["branch_of"])
                lock["tail"] = tag
                if lock["fixed"]:
                    lock["root"] = lock["tip"] = (kx,round(ky+.13*d))
                else:
                    lock["zone"] = "side"
                results.append(lock)
        # The cap owns the upper silhouette and covers both root extensions.
        keep &= yy < self.y+1.01*self.ry
        keep &= (abs(xx-self.x) < self.rx+.08*d)
        alpha = np.where(keep,rgba[:,:,3],0).astype('uint8')
        x,y,w,h = cv2.boundingRect(alpha)
        art = rgba[y:y+h,x:x+w].copy()
        art[:,:,3] = alpha[y:y+h,x:x+w]
        root = (round(self.x),round(self.top))
        results.append(dict(name="BackHairBase",x=x,y=y,rgba=art,root=root,tip=root,
                            fixed=True,branch_of=None,zone="crown",sway=0.,interior=False))
        return results
