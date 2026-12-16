"""Lift a painted face to a head-local 3D mesh, then bake its views into XY keys."""
import cv2
import numpy as np


def _ease(t):
    q = np.clip(t, 0., 1.)
    return q*q*(3.-2.*q)


class HeadMesh:
    """One weak-perspective camera for skin, eye sockets and lower face.

    Positions are expressed in eye spacings, relative to the eye chord.
    The rest camera must reproduce even a strongly foreshortened painting
    exactly. A single image constrains depth only up to a prior.
    """
    def __init__(self, s, rest):
        self.rest = rest
        self.cx = sum(s.eyes)*.5
        self.cy = s.eye_y
        self.unit = d = s.unit
        self.half = (max(s.eyes)-min(s.eyes))/(2*d)
        self.yaw = s.yaw
        self.oblique = float(_ease((abs(s.yaw)-.08)/.42))
        self.w = np.array([s.eye_half[i] for i in (-1, 1)])/d
        # Use signed offsets only to the extent that the painting actually
        # constrains depth. A wink or an asymmetric smile is not a head turn.
        distance = np.sin(s.yaw)*np.cos(s.pitch)
        lip = np.clip((s.lip_y-s.eye_y)/d, .43, .94)
        nose = np.clip((s.nose_y-s.eye_y)/d, .18, lip-.145)
        chin = max((s.chin_y-s.eye_y)/d, lip+.18)
        def depth(x, y, prior, limit):
            local = 0. if s.field is None else .024*np.tanh(s.field(x, s.eye_y+d*y)/.055)
            z = prior+local
            observed = ((x-self.cx)/d)*distance
            return np.clip((.05*z+observed)/(.05+distance*distance), *limit)
        self.nose = depth(s.nose_x, nose, .30, (.23, .44))
        self.lip = depth(s.lip_x, lip, .195, (.128, .345))
        # The eye chord is Z=0. A foreshortened painting changes the view,
        # not the length of the mandible. Keep the brow in front of the chin
        # and give the lips a separate, gradually receding plane.
        self.forehead = .105+.12*self.nose
        self.jaw = .10*self.lip
        # A raised head already shows the underside of the chin. The
        # inverse camera's Y-to-Z shear must not consume the whole setback
        # when that pose yaws. Keep the user's *new* nod independent.
        shear=-.51*rest[1,2]
        bound=.16*(self.forehead-self.jaw)/chin
        self.pitch_excess = shear-np.clip(shear,-bound,bound)
        self.chin_fit = None
        # Lift a regular triangulation through the painted camera. The third
        # row of the inverse camera fixes the inferred *local* depth, not the
        # distance along the viewer's axis. This undoes the original yaw.
        self.steps = 96
        v, u = np.mgrid[:self.steps+1,:self.steps+1]/(self.steps/3.)-1.5
        bridge_x = np.clip((s.nose_x-self.cx)/d, -.255, .255)
        center = bridge_x*_ease((v+.12)/(nose+.12))
        ridge = np.exp(-((u-center)/.385)**2)
        up = _ease((v+.135)/(nose+.135))
        down = _ease((v-nose)/(lip-nose))
        lower = _ease((v-lip)/(chin-lip))
        # Continue the bridge through a broad muzzle into one mandible.
        z = (.058+(self.nose-.058)*up)*ridge
        brow = _ease((-v-.06)/.34)*(1.-_ease((-v-.52)/.67))
        z += brow*(self.forehead*np.exp(-(u/.85)**2)-z)
        z += (self.lip-z)*down
        z += (self.jaw-z)*lower
        self.xyz = self.lift(u, v, z)
        self.uv = np.stack((u, v), axis=-1)
        self.socket = self.lift(np.array([-self.half,self.half]), np.zeros(2), 0.)
        self._views = {}

    def fit_chin(self,s,piece):
        """Fit the finished ink, after part SR and chin rounding, in eye space."""
        self.chin_fit=None
        alpha=piece.get("texels",piece["rgba"])[:,:,3]
        scale=piece.get("density",1)
        outlines,_=cv2.findContours((alpha>127).astype(np.uint8),
                                    cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
        if not outlines:
            return
        d=self.unit
        x,y=max(outlines,key=cv2.contourArea)[:,0].T
        # Median of short horizontal chords resists a single dark ink spike.
        bottom=y.max()
        widths=[]
        centres=[]
        for row in range(bottom,max(-1,bottom-max(2,round(.027*d*scale))),-1):
            edge=x[y==row]
            if len(edge):
                widths.append((edge.max()-edge.min())/scale)
                centres.append((edge.min()+edge.max()+1.)/(2.*scale))
        tip=piece["x"]+np.median(centres)
        y=piece["y"]+(bottom+.5)/scale
        gap=(y-s.lip_y)/d
        # Ignore a cropped jaw, stray alpha islands and poorly placed lips.
        if (abs(y-s.chin_y)>.13*d or abs(tip-self.cx)>.32*d or
                np.median(widths)>.67*d or
                not .19<gap<.72 or s.lip_y-self.cy<.32*d):
            return
        direction=self.rest[0,2]
        excess=(tip-self.cx)/d-self.jaw*direction
        # Preserve asymmetry if the outline already recedes or yaw is
        # indistinguishable from a centred drawing.
        dx=-np.sign(direction)*_ease(abs(direction)/.18)*np.clip(
            np.sign(direction)*excess,0.,min(.09,.21*gap))*.76
        lift=.055*_ease((gap-.20)/.23)
        self.chin_fit=tip,y,dx*d,-lift*d

    def seat_chin(self,s,x,y):
        """Rest-space rim offset. Apply once to skin, lighting and shadow."""
        if self.chin_fit is None:
            return 0.,0.
        tip,bottom,dx,dy=self.chin_fit
        d=self.unit
        t=(y-self.cy)/(bottom-self.cy)
        # Use the width of the lower face, never the canvas axes. Carry the
        # flanks with the tip but leave the painted lip and its anchor alone.
        band=_ease((t-.24)/.76)*(1.-_ease((np.abs(x-tip)/d-.40)/.62))
        lower=_ease((y-s.lip_y)/(bottom-s.lip_y))
        side=_ease((np.abs(x-s.lip_x)/d-.19)/.32)
        weight=lower+(1.-lower)*band*side
        return dx*weight,dy*weight

    def return_fraction(self, s, a):
        """Fraction of the painted yaw undone, independent of the nod."""
        if not self.oblique or a*s.yaw >= 0.:
            return 0.
        camera = s.rotation(a, 0.) @ self.rest
        return self.oblique*np.clip(1.-camera[0,2]/self.rest[0,2], 0., 1.)

    def lift(self, u, v, z):
        forward = self.rest[:, 2]
        camera_z = (z-forward[0]*u-forward[1]*v)/forward[2]
        return np.stack((u, v, camera_z), axis=-1) @ self.rest

    def pitch_shear(self,s,a):
        return self.pitch_excess*s.rotation(a,0.)[0,2]/self.rest[2,2]

    def view(self, s, a, b):
        key = (float(a), float(b))
        if key in self._views:
            return self._views[key]
        turn = s.rotation(a,b)
        camera = turn @ self.rest
        projected = self.xyz @ camera[:2].T
        sockets = self.socket @ camera[:2].T
        # Preserve some of the drawn eye spacing and reduce the shear from
        # simultaneous nod and yaw. Keep the full parallax of the meridian.
        plane = self.lift(self.uv[:,:,0],self.uv[:,:,1],0.) @ camera[:2].T
        delta = (projected-plane)*[1.,.52]+(plane-self.uv)*[.51,.42]
        # The nose paint has its own tangent. The skin beneath follows a
        # shallower bridge so that a nostril cannot stretch the lower eyelid.
        u, v = self.uv.transpose(2,0,1)
        delta[:,:,0] -= v*self.pitch_shear(s,a)
        bridge = np.exp(-((u-(s.nose_x-self.cx)/self.unit)/.45)**2
                        -((v-(s.nose_y-self.cy)/self.unit)/.23)**2)
        delta -= .24*bridge[:,:,None]*(projected-plane)*[1.,.52]
        # A socket is a small patch tangent to the skull. Let a foreshortened
        # eye open on a return turn rather than squeezing both eyes equally.
        pivot = np.array([self.cx,self.cy])
        offset = np.array(s._base_projection(self.cx,self.cy,a,b))-pivot
        sine = camera[0,2]-self.rest[0,2]
        disparity = np.clip((self.w[0]-self.w[1])/sum(self.w),-.25,.25)
        # Only undo a width disparity if it agrees with the inferred yaw.
        # A narrow eye on the near side can instead be a painted expression.
        opening = self.return_fraction(s,a)*max(0.,np.sign(s.yaw)*disparity)
        tangent = []
        for i, sign in enumerate((-1.,1.)):
            x = sign*self.half
            dx,dy = self.uv[:,:,0]-x, self.uv[:,:,1]
            span = np.clip(self.w[i]+.105, .25, .41)
            weight = 1.-_ease((np.hypot(dx/span,dy/.30)-.79)/.71)
            side = sign*np.sign(s.yaw)
            width = np.clip(-sign*sine*.14+opening*(.39*side+.075),-.15,.20)
            height = width*.23
            rigid = (sockets[i]-[x,0.])*[.51,.42]+np.stack((dx*width,dy*height),axis=-1)
            delta += weight[:,:,None]*(rigid-delta)
            tangent.append((weight,rigid))
        # Smooth *displacements*, never source pixels. Spread socket-to-nose
        # shear across the cheek before sampling the Live2D warp lattice.
        delta = cv2.GaussianBlur(delta,(0,0),self.steps*.026)
        for weight,rigid in tangent:
            # Keep the centre of the iris on its tangent plane, including
            # the eye that was narrowest in the source.
            delta += .87*weight[:,:,None]**2*(rigid-delta)
        # Relax compressed triangles locally. A global, pose-dependent
        # multiplier made the mouth slow down when the far socket turned.
        def areas(q):
            h,v = np.diff(q,axis=1),np.diff(q,axis=0)
            def cross(r,t):
                return (r[...,0]*t[...,1]-r[...,1]*t[...,0])*(self.steps/3.)**2
            return np.minimum(cross(h[:-1],v[:,:-1]),cross(h[1:],v[:,1:]))
        for _ in range(6):
            cell = areas(self.uv+delta)
            if cell.min() >= .30:
                break
            mask = cv2.erode(np.pad(cell,(0,1),mode="edge"),np.ones((7,7),np.uint8))
            blend = cv2.GaussianBlur(_ease((.43-mask)/.30),(0,0),1.3)
            delta += blend[:,:,None]*(cv2.GaussianBlur(delta,(0,0),1.8)-delta)
        gain = 1.
        while areas(self.uv+gain*delta).min() < .30:
            gain *= .96
        result = (offset, gain*delta, gain)
        # Only XY key views recur during export. Limit extra diagnostic views.
        if len(self._views)>=64:
            self._views.clear()
        self._views[key] = result
        return result

    def project(self,s,x,y,a,b):
        if a == 0 and b == 0:
            return x,y
        offset,delta,_ = self.view(s,a,b)
        def index(t):
            q = np.clip((t/self.unit+1.5)*(self.steps/3.),0.,self.steps)
            k = np.minimum(q.astype(int),self.steps-1)
            return k,q-k
        i,u = index(x-self.cx)
        j,v = index(y-self.cy)
        # Diagonal from (1,0) to (0,1), matching the area check above.
        def axis(k):
            aa,bb = delta[j,i,k],delta[j+1,i+1,k]
            return (np.maximum(1-u-v,0.)*aa + np.maximum(u+v-1,0.)*bb +
                    np.minimum(u,1-v)*delta[j,i+1,k]+np.minimum(v,1-u)*delta[j+1,i,k])
        return x+offset[0]+self.unit*axis(0), y+offset[1]+self.unit*axis(1)
