"""Clean ornament mattes while their original backing plate is still registered."""
import cv2
import numpy as np


def ribbon_paint(mask, old, new, diff, loss):
    """Recover subpixel ink without carrying the backing colour on a moving ribbon."""
    valid = (old[:,:,3]>202)&(new[:,:,3]>208)
    core = cv2.erode(mask,np.ones((5,5),np.uint8))
    edge = (mask>0)&~core.astype(bool)&valid
    if not edge.any():
        return new
    # Treat only an observed high-contrast cut. Preserve colour in its middle
    # and carry the source alpha across missing or transparent backing.
    signal = diff.astype(np.float32)
    peak = cv2.dilate(signal*mask,np.ones((5,5),np.uint8))
    value = np.clip((signal-13.)/np.clip(.62*peak-12.,20.,51.),0.,1.)
    value = np.maximum(value,np.clip((22.-loss)/10.,0.,1.))
    trust = np.clip((peak-37.)/24.,0.,1.)*edge
    value = mask.astype(np.float32)*(1.-trust*(1.-value))
    smooth = cv2.GaussianBlur(value,(0,0),.76)
    alpha = np.clip((smooth-.5)*1.52+.5,0.,1.)
    alpha = 1.-trust*(1.-alpha)
    selected = edge&(alpha<1.)
    paint = new.copy()
    a = alpha[selected,None]
    src = new[selected,:3].astype(np.float32)
    rear = old[selected,:3].astype(np.float32)
    delta = (src-rear)*(1./np.maximum(a,.28)-1.)
    paint[selected,:3] = np.clip(np.rint(src+np.clip(delta,-64.,64.)),0,255)
    paint[selected,3] = np.rint(new[selected,3]*a[:,0])
    return paint


def follow_edge(tex, support, scale):
    """Filter along long, well-defined contours without blurring across the ink."""
    h,w=tex.shape[:2]
    if min(h,w)<14:
        return 0
    a=tex[:,:,3].astype(np.float32)/255.
    sigma=min(3.,max(1.36,scale*1.05))
    coarse=cv2.GaussianBlur(a,(0,0),sigma)
    dx=cv2.Sobel(coarse,cv2.CV_32F,1,0,ksize=3,scale=.125)
    dy=cv2.Sobel(coarse,cv2.CV_32F,0,1,ksize=3,scale=.125)
    g=np.hypot(dx,dy)*sigma
    # An isolated point, a narrow filament and a corner have no reliable
    # tangent. Only use the middle of a stroke with space on both sides.
    # At an isolated notch, only restore a missing sample if it is bounded
    # by the same ink on both sides. Never grow the whole silhouette.
    gap=(a<=.012)&(coarse>.31)&(cv2.morphologyEx(a,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))>.72)
    y,x=np.nonzero((g>.133)&(support>.03)&((a>.012)|gap)&(coarse<.91))
    if not len(y):
        return 0
    f=g[y,x]
    flat=np.clip((f-.153)/.154,0.,1.)*np.clip(support[y,x]*1.9,0.,1.)
    vx=dy[y,x]/f
    vy=-dx[y,x]/f
    mid=tex[y,x].astype(np.float32)
    center=mid[:,3]/255.
    rgb=mid[:,:3]
    data=tex.astype(np.float32)
    data[:,:,:3]*=a[:,:,None]
    # Interpolate premultiplied pigment, without leaking empty background.
    def sample(step):
        ans=np.empty_like(mid)
        for start in range(0,len(y),25000):
            s=slice(start,start+25000)
            xx=(x[s]+vx[s]*step).astype(np.float32)
            yy=(y[s]+vy[s]*step).astype(np.float32)
            ans[s]=cv2.remap(data,xx[:,None],yy[:,None],cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)[:,0]
        return ans
    cov=np.zeros_like(center)
    hues=np.zeros_like(rgb)
    total=np.zeros_like(center)
    for distance,weight in ((.86,.40),(1.64,.34),(2.47,.26)):
        p,q=sample(distance),sample(-distance)
        ap,aq=p[:,3]/255.,q[:,3]/255.
        pair=.5*(ap+aq)
        cov+=weight*pair
        left=p[:,:3]/np.maximum(.01,ap[:,None])
        right=q[:,:3]/np.maximum(.01,aq[:,None])
        stable=np.clip((72.-np.max(abs(left-right),axis=1))/45.,0.,1.)
        u=weight*stable*np.clip(np.minimum(ap,aq)*3.,0.,1.)
        hues+=u[:,None]*.5*(left+right)
        total+=u
    target=np.clip((cov-.5)*1.24+.5,0.,1.)
    delta=flat*np.clip(target-center,-.45,.45)*.86
    palette=hues/np.maximum(.01,total[:,None])
    change=np.clip(palette-rgb,-53.,53.)
    tone=np.clip((115.-np.max(abs(palette-rgb),axis=1))/38.,0.,1.)
    mix=flat*np.clip(total*1.6,0.,1.)*.91*tone
    hole=gap[y,x]
    restored=hole&(total>.55)&(cov>.61)
    delta[hole]=0.
    delta[restored]=np.minimum(.75,target[restored])*flat[restored]
    color=rgb+mix[:,None]*change
    color[restored]=palette[restored]
    tex[y,x,:3]=np.rint(color).clip(0,255)
    tex[y,x,3]=np.rint(255.*(center+delta))
    return int(np.sum(abs(delta)>.045))
