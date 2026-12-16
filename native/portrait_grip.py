"""Coordinate system shared by a gripping forearm and its held object."""
import numpy as np
from export import smooth


def influence(x,y,shoulder,elbow,wrist):
    # A hand can reach across the body at or below elbow height. Project
    # onto its observed axis and move that axis away from the upper arm.
    upper=np.subtract(shoulder,elbow).astype(float)
    fore=np.subtract(wrist,elbow).astype(float)
    a,b=np.linalg.norm(upper),np.linalg.norm(fore)
    if min(a,b)<1.:
        return np.zeros_like(x,dtype=float)
    upper/=a
    axis=fore/b
    axis-=max(0.,np.dot(axis,upper)+.18)*upper
    axis/=max(np.linalg.norm(axis),1.e-5)
    length=np.dot(fore,axis)
    if length<.31*b:
        return np.zeros_like(x,dtype=float)
    dx,dy=x-elbow[0],y-elbow[1]
    along=dx*axis[0]+dy*axis[1]
    across=dx*axis[1]-dy*axis[0]
    # Broaden the transition away from the bone to keep distant vertices
    # of the parent deformer from crossing each other.
    width=np.hypot(length*.82,.71*across)
    socket=smooth((np.hypot(x-shoulder[0],y-shoulder[1])-.12*a)/(.48*a))
    return socket*smooth(.5+(along-.41*length)/width)


def transport(x,y,arm,angle,twist,lift=0.,carried=False):
    shoulder,elbow,wrist=(arm[k] for k in ("shoulder","elbow","wrist"))
    weight=1. if carried else influence(x,y,shoulder,elbow,wrist)
    dx,dy=x-wrist[0],y-wrist[1]
    c,s=np.cos(twist),np.sin(twist)
    u,v=c*dx-s*dy+wrist[0]-elbow[0],s*dx+c*dy+wrist[1]-elbow[1]
    c,s=np.cos(angle),np.sin(angle)
    rx,ry=c*u-s*v+elbow[0],s*u+c*v+elbow[1]+lift
    return x+(rx-x)*weight,y+(ry-y)*weight
