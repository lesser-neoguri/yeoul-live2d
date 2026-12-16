"""Fit a single head-local relief for the face warp of a portrait rig."""
import cv2
import numpy as np


def stabilize_contour(grid):
    """Relax nearly folded cells of the shared jaw and scalp warp.

    The area ratio of a bilinear cell is affine, so its minimum occurs at
    a corner. Project only compressed corners back along the gradient of
    triangle area. All children get the same correction before skinning.
    """
    # Clockwise in canvas pixels, reversed in the exported Y-up grid.
    corners=[np.s_[:-1,:-1],np.s_[1:,:-1],np.s_[1:,1:],np.s_[:-1,1:]]
    q=grid.copy()
    for step in range(12):
        minimum=np.inf
        shift=np.zeros_like(q)
        for i,origin in enumerate(corners):
            a,b=corners[(i+1)%4],corners[i-1]
            u,v=q[a]-q[origin],q[b]-q[origin]
            area=u[...,0]*v[...,1]-u[...,1]*v[...,0]
            if step==0 and i==0:
                scale=float(np.median(area))
            minimum=min(minimum,area.min())
            bad=area<.09*scale
            if not bad.any():
                continue
            gu=v[bad][:,::-1]*[1,-1]
            gv=u[bad][:,::-1]*[-1,1]
            denom=np.sum(gu*gu+gv*gv+(gu+gv)**2,axis=1)
            gain=(.09*scale-area[bad])/np.maximum(denom,1e-20)
            du,dv=gu*gain[:,None],gv*gain[:,None]
            shift[a][bad]+=du
            shift[b][bad]+=dv
            shift[origin][bad]-=du+dv
        # Leave safe poses untouched. Once a fold is found reserve margin
        # for interpolation between the lattice and the finer art meshes.
        if minimum>=(.03 if step==0 else .075)*scale:
            break
        q+=.32*shift
    return q


def _orientation(yaw, pitch):
    """Head axes in the levelled painting, Y down and Z towards the viewer."""
    s, c = np.sin(yaw), np.cos(yaw)
    t, k = np.sin(pitch), np.cos(pitch)
    return np.array([[c, -s*t, s*k], [0., k, t], [-s, -c*t, c*k]])


def close_ear_root(rgba, side):
    """Back small matte cutouts on the cheek-facing side of a human lobe.

    When the ear is separated behind a headphone or a lock, an enclosed
    transparent patch can pass over the neck as the cheek turns. Only fill
    compact, fully enclosed holes within the ear. Keep the outer antialias,
    piercings on the visible rim and any translucent paint untouched.
    """
    a = rgba[:, :, 3]
    h, w = a.shape
    support = np.count_nonzero(a > 192)
    if min(w, h) < 6 or support < .21*w*h:
        return 0
    _, labels, boxes, centres = cv2.connectedComponentsWithStats(
        (a < 137).astype(np.uint8), connectivity=8)
    fill = np.zeros_like(a)
    for i, (x, y, dx, dy, area) in enumerate(boxes[1:], 1):
        if min(x, y, w-x-dx, h-y-dy) <= 0 or not 3 <= area <= .058*support:
            continue
        u, v = centres[i]
        if side*(u-.5*(w-1)) >= -.08*w or v < .57*h:
            continue
        if dx > .31*w or dy > .22*h or area < .40*dx*dy:
            continue
        hole = labels == i
        if not np.any(a[hole] < 24):
            continue
        fill[hole] = 1
    if not fill.any():
        return 0
    # Continue the local ear colour under the cut, never sample background
    # RGB from transparent source pixels. Do this before isolated part SR.
    adjacent = cv2.dilate(fill, np.ones((3, 3), np.uint8)) > 0
    ring = (fill > 0) | (adjacent & (a >= 137) & (a < 250))
    valid = (a > 166).astype(np.float32)
    rgb = rgba[:, :, :3].astype(np.float32)
    weight = valid.copy()
    colour = rgb*valid[:, :, None]
    for _ in range(1+min(w, h)):
        if np.all(weight[ring] > 0):
            break
        blur = cv2.blur(weight, (3, 3))
        reach = (weight == 0) & (blur > 0)
        colour[reach] = cv2.blur(colour, (3, 3))[reach]/blur[reach, None]
        weight[reach] = 1.
    f = a[ring, None].astype(np.float32)/255.
    rgba[ring, :3] = np.rint(f*rgb[ring]+(1.-f)*colour[ring]).clip(0, 255)
    a[ring] = 255
    return int(ring.sum())


class FaceSurface:
    """Weak-perspective rest pose fitted to painted skin and facial landmarks.

    A single view does not determine metric Z. Fit the silhouette in image
    space and use a smooth, rounded depth profile with bounded derivatives
    at the rim. This avoids projecting the back of an ellipsoid onto the same
    triangles as the cheek. Distances are in levelled source pixels.
    """
    def __init__(self, p, layers):
        skin = (layers["face"][:, :, 3] > 127).astype(np.uint8)
        outlines, _ = cv2.findContours(skin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        contour = max(outlines, key=cv2.contourArea, default=None)
        if contour is None or len(contour) < 5:
            raise ValueError("Cannot fit the face outline")
        # Fit an axis-aligned ellipse, ignoring small islands and robustly
        # downweighting e.g. a pointed chin. The eye line defines the axes.
        u, v = (contour[:, 0].astype(float).T - np.array([[p.cx], [p.cy]])) / p.unit
        design = np.column_stack((u*u, v*v, u, v))
        weight = np.ones(len(u))
        for _ in range(4):
            fit = np.linalg.lstsq(design * weight[:, None], weight, rcond=None)[0]
            error = design @ fit - 1.
            weight = 1. / np.hypot(1., error / (np.median(abs(error)) + .001))
        l, t, w, h = cv2.boundingRect(contour)
        center = np.array([l+w/2, t+h/2])
        radii = np.array([w/2, h/2])
        if np.all(fit[:2] > 0):
            mid = -.5 * fit[2:] / fit[:2]
            axes = np.sqrt((1. + fit[:2] @ (mid*mid)) / fit[:2]) * p.unit
            if np.allclose(axes, radii, atol=1, rtol=.25):
                center = [p.cx, p.cy] + mid * p.unit
                radii = axes
        self.x, self.y = center
        self.rx, self.ry = radii
        self.unit = p.unit
        self.bind_contour(skin, contour)
        self.pitch = 0.
        self.field = None
        self.eyes = []
        self.eye_half = {}
        for side in ("r", "l"):
            x, _, w, _ = cv2.boundingRect((layers["eyewhite-"+side][:,:,3] > 20).astype(np.uint8))
            self.eyes.append(x+w/2)
            self.eye_half[-1 if side == "r" else 1] = .5*w
        # Estimate the central meridian from several independent landmarks.
        # A stylised, off-centre nose must not dictate the entire orientation.
        marks = [(p.cx, p.cy), (p.mx, p.my)]
        if "nose" in layers:
            x, y, w, h = cv2.boundingRect((layers["nose"][:, :, 3] > 127).astype(np.uint8))
            if w and h:
                marks.append((x+w/2, y+h/2))
        x, y = np.array(marks).T
        # In drawing space the nose, mouth and eye line need not be centred
        # on the fitted ellipse. Recover a smooth facial meridian.
        self.eye_y=p.cy
        self.axis_x=float(np.median(x))
        self.nose_y=float(y[-1]) if len(y)>2 else p.cy+.19*p.unit
        self.lip_y=float(p.my)
        self.nose_x=float(x[-1]) if len(x)>2 else self.axis_x
        self.has_nose=len(x)>2
        self.lip_x=float(p.mx)
        self.mesh=None
        self.chin_y=float(p.chin)
        self.yaw = float(np.median(np.arctan2(x - self.x, self.depth(x, y))))

    def bind_contour(self, skin, contour=None):
        """Refresh the rim and inset together when a temple cut changes."""
        if contour is None:
            outlines, _ = cv2.findContours(skin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            contour = max(outlines, key=cv2.contourArea)
        l, t, w, h = cv2.boundingRect(contour)
        # Keep painted landmarks attached inside the skin, with zero influence
        # on the silhouette. Sample a continuous distance field even on a
        # narrow three-quarter view where a radial ellipse misses the rim.
        self._skin_origin = np.array([l-1, t-1])
        patch = np.pad(skin[t:t+h, l:l+w], 1)
        self._inset = cv2.distanceTransform(patch, cv2.DIST_L2, 5)
        # Capture the skin contour before the sides are hidden by loose hair.
        tx,ty=contour[:,0].T
        low,high=np.full(skin.shape[0],np.inf),np.full(skin.shape[0],-np.inf)
        np.minimum.at(low,ty,tx)
        np.maximum.at(high,ty,tx)
        rows=np.flatnonzero(high>low)
        self.cheeks = (rows,low[rows],high[rows]) if rows.size else None

    def depth(self, x, y):
        u, v = (x-self.x)/self.rx, (y-self.y)/self.ry
        # A shared, low-frequency surface. A high local depth gradient in an
        # eye socket or on the nose stretches every decal crossing that grid.
        # Preserve the two orbital planes, then carry the whole mandible as
        # one section below the mouth. The depth network sets landmark relief
        # instead of moving individual vertices over high-contrast outlines.
        d=self.unit
        a=(x-self.axis_x)/d
        z=self.rx*(.91-.092*u*u/(1.+.28*u*u)-.035*v*v/(1.+.33*v*v))
        def relief(yy):
            if self.field is None:
                return 0.
            return .026*np.tanh(self.field(self.axis_x,yy)/.055)
        bridge=np.exp(-.5*((a/.37)**2+((y-self.nose_y)/(.36*d))**2))
        muzzle=np.exp(-.5*((a/.63)**2+((y-self.lip_y)/(.48*d))**2))
        z+=d*((.060+relief(self.nose_y))*bridge+(.022+relief(self.lip_y))*muzzle)
        t=np.clip((y-self.eye_y-.105*d)/max(.38*d,.64*(self.chin_y-self.eye_y)),0.,1.)
        t=t*t*(3.-2.*t)
        return z+(self.rx*(.77+relief(self.chin_y))-z)*t

    def fit_mesh(self):
        """Bind after landmark registration, optional depth and temple edits."""
        from portrait_mesh import HeadMesh
        self.mesh=None
        if (.60*self.unit < abs(self.eyes[1]-self.eyes[0]) < 1.5*self.unit and
                min(self.eye_half.values()) > 0 and self.chin_y-self.eye_y > .50*self.unit
                and abs(self.yaw)<1. and abs(self.pitch)<.8):
            self.mesh=HeadMesh(self,_orientation(self.yaw,self.pitch))
            self.mesh.cheek_shift=self._cheek_shift()

    def rotation(self, a, b):
        # Subtract the painted orientation exactly once. Pitch is local to
        # the turning head. The remaining roll is handled by NeckPivot.
        rest = _orientation(self.yaw,self.pitch)
        travel = a
        if self.mesh is not None:
            # Leave less travel towards the invisible profile. A return
            # can move slightly beyond frontal, without a kink at zero.
            bias = np.sign(self.yaw)*self.mesh.oblique
            if a*bias>0:
                travel -= bias*a*a*.45
        return _orientation(self.yaw+np.radians(30*travel), self.pitch+np.radians(-14*b)) @ rest.T

    def midface(self,x,y):
        """Additional relief along the nose bridge and upper lip.

        Estimate the gap from the eye chord to the facial meridian. Preserve the
        shared sockets and carry the lip and chin on one moving plane.
        """
        d=self.unit
        lo,hi=sorted(self.eyes)
        if d<8 or hi-lo<.60*d:
            return 0.
        width=.5*(hi-lo)
        radius=max(width*1.38,self.rx)
        sag=radius-np.sqrt(max(0.,radius*radius-width*width))
        nose=self.nose_y
        mouth=self.lip_y
        length=self.chin_y-self.eye_y
        if length<.52*d or mouth<self.eye_y+.18*d:
            return 0.
        def ramp(v):
            t=np.clip(v,0.,1.)
            return t*t*(3.-2.*t)
        local=0.
        if self.field is not None:
            local=.028*np.tanh(self.field(self.axis_x,nose)/.062)
        h=np.clip((nose-self.eye_y)/d,.15,.49)
        rise=(y-self.eye_y)/d
        # Round off the bridge between the eye sockets before applying depth.
        # Saturate near the midline so an off-axis nose cannot bend a pupil.
        gap=np.minimum((x-lo)/d,(hi-x)/d)
        clear=ramp((gap-.158)/.319)
        z0=np.clip(.64*sag/d+.174+local,.20,.31)
        z1=np.clip(.56*sag/d+.162+local*.58,.195,.265)
        bridge=ramp((rise+.21)/(h+.16))
        # Both sides of the jaw travel with the mouth. End the blend by the
        # lip and leave the entire lower part level through the turn.
        low=ramp((rise-.185)/np.clip((mouth-self.eye_y)/d-.185,.305,.391))
        return d*(z0*bridge*clear*(1.-low)+z1*low)

    def relief_gain(self):
        """Choose one travel limit for the entire head, before motion starts.

        Extra relief adds an outer product to the projected Jacobian. Its
        determinant is affine in gain, so the lowest safe gain over the turn
        grid protects the nose and lip even on a strongly tilted source.
        """
        geometry=(self.yaw,self.pitch,id(self.field),self.rx,self.ry,self.axis_x,
                  self.x,self.y,self.eye_y,self.unit,self.nose_y,self.lip_y,self.chin_y,tuple(self.eyes))
        if getattr(self,"_fit",None)==geometry:
            return self._gain
        d=self.unit
        span=np.linspace(-1.25,1.25,111)
        height=np.linspace(-.22,max(.56,(self.chin_y-self.eye_y)/d+.04),67)
        x,y=np.meshgrid(self.axis_x+d*span,self.eye_y+d*height)
        relief=self.midface(x,y)
        gain=1.
        if not np.any(relief):
            gain=0.
        else:
            step=(d*(height[1]-height[0]),d*(span[1]-span[0]))
            zy,zx=np.gradient(relief,*step)
            for a in (-1.,1.):
                for b in (-1.,0.,1.):
                    px,py=self._base_projection(x,y,a,b)
                    uy,ux=np.gradient(px,*step)
                    vy,vx=np.gradient(py,*step)
                    det=ux*vy-uy*vx
                    turn=self.rotation(a,b)
                    slope=turn[0,2]*(zx*vy-zy*vx)+.37*turn[1,2]*(ux*zy-uy*zx)
                    falling=slope<-.0001
                    if np.any(falling):
                        cap=(det[falling]-.32)/(-slope[falling])
                        gain=min(gain,float(np.clip(cap.min(),0.,1.)))
        self._fit,self._gain=geometry,gain
        return gain

    def project(self,x,y,a,b):
        if self.mesh is not None:
            return self.mesh.project(self,x,y,a,b)
        px,py=self._base_projection(x,y,a,b)
        if a==0 and b==0:
            return px,py
        turn=self.rotation(a,b)
        z=self.relief_gain()*self.midface(x,y)
        return px+turn[0,2]*z,py+.37*turn[1,2]*z

    def bridge(self,x,y,a,b):
        """Move a painted nose on a tangent, not across the eye gradients."""
        if not a and not b:
            return x,y
        mesh = self.mesh
        if mesh is None:
            return self.project(x,y,a,b)
        u=(self.nose_x-mesh.cx)/self.unit
        v=(self.nose_y-mesh.cy)/self.unit
        turn=self.rotation(a,b)
        camera=turn@mesh.rest
        offset,_,_=mesh.view(self,a,b)
        tip=mesh.lift(u,v,mesh.nose)@camera[:2].T
        plane=mesh.lift(u,v,0.)@camera[:2].T
        # Use the same chord and pitch as the eyes. Limit foreshortening
        # on the highlight and keep the tip inside the advancing cheek.
        shift=offset+self.unit*((tip-plane)*[1.,.52]+(plane-[u,v])*[.51,.42])
        shift[0]-=self.unit*v*mesh.pitch_shear(self,a)
        # A very stylised highlight can already be near the eye socket.
        # Bound the separation from the skin at its actual painted centre.
        anchor=np.array([self.nose_x,self.nose_y])
        skin=np.array(self._rim(*anchor,a,b))-anchor
        gap=shift-skin
        reach=(.041+.041*mesh.oblique+.05*mesh.return_fraction(self,a))*self.unit
        shift=skin+gap*min(1.,reach/max(1.e-8,np.linalg.norm(gap)))
        scale=np.clip(1.+.33*(camera[0,0]-mesh.rest[0,0]),.89,1.10)
        return x+shift[0]+(scale-1.)*(x-self.nose_x),y+shift[1]

    def _base_projection(self, x, y, a, b):
        # Rotate relative to the visible centre of the skull, which itself
        # traces an arc from the portrait's initial pointing direction.
        delta = self.rotation(a, b) - np.eye(3)
        z = self.depth(x, y)-self.pivot_depth
        u, v = x-self.x, y-self.y
        # The illustration includes the source camera's foreshortening.
        # Keep most of the iris aspect ratio during a new turn. Reduce the
        # induced XY shear for portraits already looking down or sideways.
        dx = .44*delta[0,0]*u + .31*delta[0,1]*v + delta[0,2]*z
        dy = .31*delta[1,0]*u + .56*delta[1,1]*v + delta[1,2]*z
        # Stabilise the lower mandible relative to its own moving centre.
        # Use the similarity component of the projected rotation locally.
        height=max(.57*self.unit,self.chin_y-self.eye_y)
        hinge=min(self.eye_y+.06*height,self.y+.36*self.ry)
        j=np.clip((y-hinge)/max(.30*self.unit,.61*height),0.,1.)
        j=.96*j*j*(3.-2.*j)
        center=self.chin_y-.20*height
        # Rotate the jaw around one centre in Z, too. Keeping the per-pixel
        # depth here stretched the lower cheek towards the lip on a down-tilt.
        z_chin=self.depth(self.axis_x,self.chin_y)-self.pivot_depth
        k=.5*(.44*delta[0,0]+.56*delta[1,1])
        twist=.155*(delta[1,0]-delta[0,1])
        jaw_x=k*u-twist*(y-center)+.31*delta[0,1]*(center-self.y)+delta[0,2]*z_chin
        jaw_y=k*(y-center)+twist*u+.56*delta[1,1]*(center-self.y)+delta[1,2]*z_chin
        dx+=j*(jaw_x-dx)
        dy+=j*(jaw_y-dy)
        # Flatten the shear locally, rotating each socket about the painted
        # eye centre. Its translation still comes from the common head.
        for eye in self.eyes:
            mx=x-eye
            my=y-self.eye_y
            falloff=(mx/(.638*self.unit))**2+(my/(.502*self.unit))**2
            band=np.clip((1.-falloff)/.702,0.,1.)
            lock=.975*band*band*(3.-2.*band)
            dz=self.depth(eye,self.eye_y)-self.pivot_depth
            ex=.44*delta[0,0]*(eye-self.x)+.31*delta[0,1]*(self.eye_y-self.y)+delta[0,2]*dz
            ey=.31*delta[1,0]*(eye-self.x)+.56*delta[1,1]*(self.eye_y-self.y)+delta[1,2]*dz
            dx+=lock*(ex+k*mx-twist*my-dx)
            dy+=lock*(ey+k*my+twist*mx-dy)
        tx, ty = self.carry(a, b)*self.unit
        return x+dx+tx, y+dy+ty

    def profile_blend(self, side):
        """How little skin remains beyond the painted eye on this flank?"""
        if self.cheeks is None:
            return 0.
        y, left, right = self.cheeks
        eye = min(self.eyes) if side < 0 else max(self.eyes)
        # Use the actual skin, not the ellipse which can be much wider on a
        # three-quarter portrait. Ignore single-pixel cuts at the lashes.
        band = self.eye_y + self.unit*np.linspace(-.09, .15, 13)
        rim = np.interp(band, y, left if side < 0 else right)
        margin = np.median(side*(rim-eye))/self.unit
        v = np.clip((.45-margin)/.20, 0., 1.)
        # Large drawn eyes can run right up to the rim on a frontal face.
        # Require a turn toward this same side before adding the longer arc.
        yaw = np.clip((side*self.yaw-np.radians(5.))/np.radians(8.),0.,1.)
        return float(v*v*(3.-2.*v)*yaw*yaw*(3.-2.*yaw))

    def ear_contact(self, side, part):
        """Measure a missing attachment under a side lock in the painted pose."""
        if self.cheeks is None:
            return 0.
        alpha = part["rgba"][:,:,3]
        h,w = alpha.shape
        rows = np.flatnonzero((alpha>112).any(axis=1))
        core = rows[(rows>.23*h)&(rows<.73*h)]
        if len(core)<3:
            return 0.
        rim, left, right = self.cheeks
        edge = np.interp(part["y"]+core,rim,left if side<0 else right)
        # For the screen-left ear the inner edge is the last opaque pixel.
        inner = (alpha[core,::side]>112).argmax(axis=1)
        root = part["x"]+(inner if side>0 else w-1-inner)
        gap = np.median(side*(root-edge))
        return float(np.clip(gap+.025*self.unit,0.,min(.12*self.unit,.41*w)))

    def ear_slide(self, side, width, a):
        """Slide the receding ear behind the face without stretching its rim.

        The visible side expands in perspective. Retain a small overlap there
        so the root follows the advancing cheek even on a sparse ear mesh.
        """
        far = max(0., side*a)
        near = max(0., -side*a)
        return -side*(min(.19*self.unit, .72*width)*far**2 +
                      min(.024*self.unit, .12*width)*near)

    def _cheek_shift(self):
        """Signed residual of the two projected cheek arcs at frontal yaw."""
        if not self.mesh.oblique or self.cheeks is None:
            return 0.
        # Fit one broad translation of the side bands, not a row-by-row
        # mirror of the painted edge (which includes wisps).
        d=self.unit
        rows,left,right=self.cheeks
        height=self.chin_y-self.eye_y
        levels=self.eye_y+height*np.linspace(.06,.51,13)
        sides=np.array([np.interp(levels,rows,r) for r in (left,right)])
        front=float(np.clip(-self.yaw/np.radians(30.),-1.,1.))
        mid=self.project(np.array(self.eyes),np.full(2,self.eye_y),front,0.)[0].mean()
        rim=self._rim(sides,np.broadcast_to(levels,sides.shape),front,0.)[0]
        return np.clip(mid-np.median(rim.mean(axis=0)),-.080*d,.080*d)

    def contour(self, x, y, a, b):
        if self.mesh is None:
            return self._rim(x,y,a,b)
        dx,dy=self.mesh.seat_chin(self,x,y)
        if not a and not b:
            return x+dx,y+dy
        d=self.unit
        # Restore part of the missing width. A full mirror would erase
        # deliberate asymmetry and over-correct the lower jaw.
        shift=.48*self.mesh.return_fraction(self,a)*self.mesh.cheek_shift
        px,py=self._rim(x,y,a,b,shift)
        px,py=px+dx,py+dy
        if not self.has_nose or not self.mesh.oblique:
            return px,py
        # Keep the skin patch beneath the bridge attached to the same
        # landmark as the paint. Fade out before the eyelid and silhouette.
        u=(x-self.nose_x)/d
        v=(y-self.nose_y)/d
        band=self.mesh.oblique*np.exp(-((u/.255)**2+(v/.18)**2))
        nx,ny=np.array([self.nose_x]),np.array([self.nose_y])
        bx,by=self.bridge(nx,ny,a,b)
        sx,sy=self._rim(nx,ny,a,b)
        px=px+band*(bx-sx)[0]*.74
        py=py+band*(by-sy)[0]*.74
        return px,py

    def _rim(self, x, y, a, b,shift=0.):
        """Project the painted outline as a single smooth cross section.

        A visible edge slides across the skull. It is not an expression point.
        The eye chord and chin supply shared motion, never the local nose or
        eye-socket gradients. In particular, no height band changes the lateral
        motion at the bottom of the eye. Keep this warp in levelled head space.
        """
        if a == 0 and b == 0:
            return x, y
        d = self.unit
        lo, hi = sorted(self.eyes)
        eye_x = (lo + hi) * .5
        tip = self.axis_x
        edges = [self.x - self.rx, self.x + self.rx]
        if self.cheeks is not None:
            rows, left, right = self.cheeks
            band = self.eye_y + d * np.linspace(-.08, .14, 11)
            edges = [np.median(np.interp(band, rows, side)) for side in (left, right)]
            bottom = rows >= rows[-1] - .035*d
            tip = np.clip(np.median((left[bottom] + right[bottom])*.5),
                          self.axis_x - .22*d, self.axis_x + .22*d)

        # A common centre line prevents the chin from sliding away from the
        # mouth. The inclined chord of the two eyes supplies the small twist
        # of a combined X/Y key. Follow the pitch of the jaw as one plane.
        cx = np.array([lo, hi, tip])
        cy = np.array([self.eye_y, self.eye_y, self.chin_y])
        px, py = self.project(cx, cy, a, b)
        dx, dy = px-cx, py-cy
        ex, ey = dx[:2].mean(), dy[:2].mean()
        height = max(.55*d, self.chin_y-self.eye_y)
        twist = np.clip((dy[1]-dy[0])/max(.6*d, hi-lo), -.06, .06)
        slope = np.clip((dy[2]-ey-twist*(tip-eye_x))/height, -.055, .055)
        t = np.clip((y-self.eye_y)/height, 0., 1.)
        ease = t*t*(3.-2.*t)
        limit = .045 if self.mesh is None else .054+.025*self.mesh.oblique
        advance = np.clip(dx[2]-ex+twist*height, -limit*d, limit*d)
        dx0 = ex + advance*ease - twist*(y-self.eye_y)
        dy0 = ey + slope*(y-self.eye_y) + twist*(x-eye_x)

        # A quadratic changes the near and far widths gradually even on
        # rectangular faces. Continue tangentially outside the skin for ears.
        # Limit the far arc using measured room beside the actual painted eye.
        # When the eye chord is displaced by more than a quarter of its
        # length, the drawing already contains substantial foreshortening.
        # Preserve the upper socket anchors but fade skin relief into the jaw.
        skew = np.clip((abs(eye_x-self.x)/d-.25)/.25, 0., 1.)
        oblique = skew*skew*(3.-2.*skew)
        axis = self.x + (tip-self.x)*ease
        slip = np.zeros_like(x, dtype=float)
        for sign, eye, edge in ((-1,lo,edges[0]), (1,hi,edges[1])):
            span = max(.57*d, sign*(edge-self.x))
            u = np.maximum(0., sign*(x-axis)/span)
            q = np.minimum(u, 1.)
            arc = q*q + .35*(u-q)
            if a*sign > 0.:
                margin = max(0.,sign*(edge-eye) - self.eye_half[sign])
                travel = min(.16*d, .034*d+.49*margin)
            else:
                travel = .18*d
            slip += a*travel*arc*(1.-.27*oblique)
        if self.mesh is not None:
            # At the lower jaw the outline converges towards the turning
            # chin. Keep side parallax up near the ears.
            # When a strongly oblique source returns to frontal, reveal
            # the missing width along the whole cheek, not just the socket.
            slip *= 1.-(.61-.46*oblique)*ease
            if a*(eye_x-self.x)<0.:
                # Re-centre the rim as an already compressed side reopens.
                gap = (lo-edges[0])-(edges[1]-hi)
                slip += a*oblique*min(.052*d, .15*abs(gap))*(1.-ease)
        edge_x, edge_y = x+dx0-slip, y+dy0
        # Couple the inner paint to the same coordinates as the expressions.
        # Limit the correction by remaining distance to the rim. Stronger
        # relief on a nose must never pull the cheek through its tangent.
        h, w = self._inset.shape
        u = np.clip(x-self._skin_origin[0], 0., w-1.001)
        v = np.clip(y-self._skin_origin[1], 0., h-1.001)
        ix, iy = u.astype(int), v.astype(int)
        u, v = u-ix, v-iy
        field = self._inset
        dist = ((1.-v)*((1.-u)*field[iy,ix] + u*field[iy,ix+1]) +
                v*((1.-u)*field[iy+1,ix] + u*field[iy+1,ix+1]))
        reach = .85*np.maximum(0., dist-1.-.018*d)
        fx, fy = self.project(x,y,a,b)
        vx, vy = fx-edge_x, fy-edge_y
        strength = .84-.52*oblique*ease
        forehead = 0.
        if self.mesh is not None:
            # The lip sits in front of the broad jaw. Transition back to
            # the mandible below it, so that the chin cannot telescope.
            release = np.clip((y-self.eye_y-.29*d)/(.50*d),0.,1.)
            fall = release*release*(3.-2.*release)
            lip = ((x-self.lip_x)/(.36*d))**2+((y-self.lip_y)/(.19*d))**2
            strength = .78+.18*np.exp(-lip)-(.45-.21*oblique)*fall
            # The nasal highlight is a separate piece above the cheek.
            # Let it move in relief without towing the whole cheek along.
            bridge = ((x-self.nose_x)/(.39*d))**2+((y-self.nose_y)/(.208*d))**2
            strength -= .32*(1.-self.mesh.oblique)*np.exp(-bridge)
            # Keep the temple under the roots. The skin should not follow
            # the perspective enlargement of a socket above the eyebrow.
            temple = np.clip((self.eye_y-y-.20*d)/(.38*d),0.,1.)
            # Only the rim belongs to the scalp. Blending the whole brow
            # into the cap can reverse frontal parallax on a tilted source.
            inset=np.clip(dist/(.32*d),0.,1.)
            upper=np.clip((self.eye_y-y-.49*d)/(.50*d),0.,1.)
            forehead=(inset*inset*(3.-2.*inset)*(1.-upper*upper*(3.-2.*upper))
                      *np.exp(-((x-eye_x)/(.48*d))**4))
            strength *= 1.-oblique*temple*temple*(3.-2.*temple)*(1.-forehead)
        weight = strength*reach/np.sqrt(reach**2+vx**2+vy**2+(.042*d)**2)
        skin_x, skin_y = edge_x+weight*vx, edge_y+weight*vy
        if shift:
            # Follow the contour rather than the horizontal position of
            # the cheek. Keep the correction off the eye and mouth anchors.
            q=np.clip((dist-1.)/(.30*d),0.,1.)
            band=np.exp(-(((y-self.eye_y)/height-.16)/.65)**2)
            skin_x+=shift*band*(1.-q*q*(3.-2.*q))

        # Turning back toward the camera reveals the side foreshortened
        # in the painting. Estimate the missing margin from the *other*
        # cheek. Enlarge only the outer band so the iris does not drift.
        if oblique and a*(eye_x-self.x) < 0.:
            side = np.sign(eye_x-self.x)
            gap = (lo-edges[0])-(edges[1]-hi)
            opening = np.clip(side*gap*.25, 0., .126*d)
            outer = np.clip((side*(x-eye_x)/d-.18)/.35, 0., 1.)
            taper = np.clip((dist-1.-.038*d)/(.24*d), 0., 1.)
            band = outer*outer*(3.-2.*outer)*(1.-taper*taper*(3.-2.*taper))
            # A broad taper follows the full cheek. A local bulge centred
            # under the eye would simply invert the kink during a return.
            height_mix = np.clip(((y-self.eye_y)/height+.46)/1.56, 0., 1.)
            reveal = 1.-height_mix*height_mix*(3.-2.*height_mix)
            # The socket has already opened on its tangent. Share the
            # remaining reveal with the lower cheek, or the rim flares
            # out at eye height and forms a sharp corner under the lash.
            if self.mesh is not None:
                reveal -= .50*np.exp(-((y-self.eye_y)/(.34*height))**2)
            skin_x -= a*oblique*opening*reveal*band

        # On an oblique drawing the forehead can extend well behind the
        # cheek. Its outer edge belongs to the cranial tangent, not the eye
        # plane. Keep the cap and skin on the same trajectory above the brow.
        crown = np.clip((self.eye_y-y-.23*d)/(.73*d), 0., 1.)
        crown = crown*crown*(3.-2.*crown)*oblique*(1.-forehead)
        tx, ty = self.carry(a,b)*d
        inset = .085*a*a
        skull_x = x+tx-inset*(x-self.x)
        skull_y = y+ty-.045*b*b*(y-self.y)
        return (skin_x+crown*(skull_x-skin_x),
                skin_y+crown*(skull_y-skin_y))

    @property
    def pivot_depth(self):
        # Skull transport is independent of local relief. Sampling one
        # corner lets an off-centre chin drag the entire head asymmetrically.
        return .5*self.rx

    def carry(self, a, b):
        # Transport the roots with the centre of the rotating cross-section.
        axis = _orientation(self.yaw, self.pitch)[:,2]
        return ((self.rotation(a,b)-np.eye(3)) @ axis)[:2]*(self.pivot_depth/self.unit)

    def report(self):
        mesh = self.mesh
        geometry = {} if mesh is None else dict(
            vertices=(mesh.steps+1)**2, triangles=2*mesh.steps**2,
            nose=float(mesh.nose), lip=float(mesh.lip), jaw=float(mesh.jaw),
            forehead=float(mesh.forehead),
            chin_offset_px=None if mesh.chin_fit is None else list(mesh.chin_fit[2:]),
            yaw_limits_deg=[float(np.degrees(np.arctan2(r[0,2],r[2,2])))
                            for r in (self.rotation(t,0)@mesh.rest for t in (-1.,1.))])
        return dict(center=[self.x, self.y], radii=[self.rx, self.ry],mesh=geometry,
                    rest_yaw_deg=np.degrees(self.yaw),rest_pitch_deg=np.degrees(self.pitch),
                    relief_gain=round(self.relief_gain(),5),
                    outline="independent_xy_v1",
                    model="head_mesh_v3" if mesh else (
                        "registered_relief_v8" if self.field is not None else "contour_relief_v7"))
