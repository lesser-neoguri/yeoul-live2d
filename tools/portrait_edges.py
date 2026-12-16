"""Find flat terminations that remain just beyond an outpaint seam."""
from PIL import Image, ImageDraw
import cv2
import numpy as np


def clean_extension(raw, box, *, source_alpha=None):
    """Remove little detached marks introduced by RGB outpainting.

    A decoded white border can contain a regular row of tiny marks. Protect
    every component reaching the input and the neighbourhood of real ink.
    Test islands on the inference grid before enlargement. A 1 px break
    within a strand or antialiased cuff must not split the painted region.
    """
    x, y, w, h = box
    alpha = raw[:, :, 3]
    active = (alpha > 2).astype(np.uint8)
    padded = cv2.dilate(active, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(padded)
    if count <= 2:
        return 0
    # A source-supported fleck can be an earring, detached highlight or
    # loose hair. Its absence in the segmentation alone is not evidence.
    keep = np.zeros(count, bool)
    inside = labels[y:y+h, x:x+w]
    if source_alpha is None:
        keep[inside] = True
    else:
        # Texture decoders also leave a dotted rail *inside* the narrow
        # blend strip. Protect pixels belonging to actual source paint.
        # Dilation keeps a displaced one-pixel wisp or a detached earring.
        if source_alpha.shape != (h,w):
            raise ValueError("Misaligned source alpha")
        paint = cv2.dilate((source_alpha > 2).astype(np.uint8), np.ones((5,5), np.uint8))
        keep[inside[paint > 0]] = True
    span = max(7, round(min(w, h) * .016))
    keep |= (stats[:, cv2.CC_STAT_WIDTH] > span) | (stats[:, cv2.CC_STAT_HEIGHT] > span)
    keep[0] = True
    missing = (~keep[labels]) & (alpha != 0)
    raw[missing] = 0
    return int(missing.sum())


def _intervals(line, gap):
    """Opaque intervals in a scan line, joining small holes in painted highlights."""
    pairs=np.flatnonzero(np.diff(np.r_[0,line,0])).reshape(-1,2)
    if not len(pairs):
        return []
    runs=[]
    for i,j in pairs:
        if runs and i-runs[-1][1]<=gap:
            runs[-1][1]=int(j)
        else:
            runs.append([int(i),int(j)])
    return runs


def seam_profile(original,generated,box,edges,unit=None):
    """Compare each substantial cut to the first rows across it, in generation pixels.

    Overlap alone accepts a second, wider hem because every old pixel has a
    successor. Register both endpoints of each cut independently. Narrow gaps
    in highlights are noisy, and contacts at corners lack a known outer edge.
    """
    x,y,w,h=box
    scale=max(12,min(float(unit or min(w,h)*.45),min(w,h)*.75))
    gap=max(2,round(.032*scale))
    depth=max(3,min(6,round(.016*scale)))
    minimum=max(8,round(.16*scale))
    allowance=max(5,round(.046*scale))
    samples=[]
    for side in edges:
        if side=="bottom":
            source,out=original,generated[y+h:,x:x+w]
        elif side=="top":
            source,out=original[::-1],generated[:y,x:x+w][::-1]
        elif side=="right":
            source,out=original.T,generated[y:y+h,x+w:].T
        else:
            source,out=original.T[::-1],generated[y:y+h,:x].T[::-1]
        if len(out)<depth or len(source)<4*depth:
            continue
        src=_intervals(source[-depth:].mean(0)>=.5,gap)
        ahead=_intervals(source[-4*depth:-3*depth].mean(0)>=.5,gap)
        # Require a persistent change. A tiny incidental hair that touches
        # one row of a hand should not trigger a full-body regeneration.
        scans=[_intervals(row,gap) for row in out[:depth]]
        for start,stop in src:
            span=stop-start
            if span<minimum:
                continue
            def closest(runs):
                def common(pair):
                    return min(pair[1],stop)-max(pair[0],start)
                found=max(runs,key=common,default=None)
                return found if found and common(found)>.35*span else None
            previous=closest(ahead)
            connected=[run for runs in scans if (run:=closest(runs)) is not None]
            if not previous:
                continue
            if len(connected)<.7*depth:
                # A whole smaller limb can go missing while the larger one
                # supplies enough pixels for a global overlap threshold.
                if span>=.70*(previous[1]-previous[0]) and span>=minimum*1.2:
                    samples.append(dict(side=side,interval=[start,stop],endpoint=None,
                                        expected=span,observed=0,error_px=-span,
                                        limit_px=allowance,broken=True,missing=True))
                continue
            drift=np.clip((np.array([start,stop])-previous)/3,-depth*2,depth*2)
            projected=np.array([start,stop])+drift
            # A near-tangent cut (e.g. a billowing sleeve) can advance by
            # several rows per column. Recover the local slope only when the
            # contour is stable on both sides. Extrapolate from the inner
            # endpoint only. A step in either direction must fail the test.
            steep = np.flatnonzero(abs(np.asarray([start,stop])-previous)>6*depth)
            if len(steep) and len(connected) == depth:
                recent = [closest(_intervals(row,gap)) for row in source[-2*depth:]]
                if all(recent):
                    traces = np.array(recent)
                    cont = np.array(connected)
                    for idx in steep:
                        slope = float(np.median(np.diff(traces[:,idx])))
                        step = float(np.median(np.diff(cont[:,idx])))
                        if (not 2 < abs(slope) <= 6 or not .36 < step/slope < 2.
                                or np.ptp(cont[:,idx]-step*np.arange(depth)) > max(2.,.4*allowance)):
                            continue
                        residual = traces[:,idx]-np.arange(len(traces))*slope
                        if np.ptp(residual) <= max(3.,.65*allowance):
                            projected[idx] = (np.median(residual)+(2*depth-1)*slope
                                              +.5*(slope+step)+.5*(depth-1)*step)
            observed=np.median(connected,axis=0)
            for idx,pos in enumerate((start,stop)):
                if pos<=gap or pos>=source.shape[1]-gap:
                    continue
                diff=float(observed[idx]-projected[idx])
                samples.append(dict(side=side,interval=[start,stop],endpoint=idx,
                                    expected=round(float(projected[idx]),1),
                                    observed=round(float(observed[idx]),1),
                                    error_px=round(diff,1),limit_px=allowance,
                                    broken=bool(abs(diff)>allowance)))
    return samples


def find_cuts(image,box,edges):
    fg=np.asarray(image.convert("RGB")).min(axis=2)<228
    x,y,w,h=box
    cuts=[]
    short=min(w,h)
    length=max(12,round(short*.022))
    for side in edges:
        plane=fg if side in ("left","right") else fg.T
        end=side in ("right","bottom")
        if end:
            plane=plane[:,::-1]
        edge={"left":x,"right":fg.shape[1]-x-w,"top":y,"bottom":fg.shape[0]-y-h}[side]
        pos=plane.argmax(1)
        if len(pos)<length:
            continue
        strips=np.lib.stride_tricks.sliding_window_view(pos,length)
        flat=np.flatnonzero((np.ptp(strips,1)<=2)&(abs(strips.mean(1)-edge)<.045*short))
        if not len(flat):
            continue
        for region in np.split(flat,np.flatnonzero(np.diff(flat)>length)+1):
            start,stop=int(region[0]),int(region[-1]+length)
            # A vertical edge inside a smooth curve (e.g. a plate) has no
            # abrupt transition from a white margin to a broad run of ink.
            gap=max(3,length//3)
            near=pos[max(0,start-gap):min(len(pos),stop+gap)]
            if np.ptp(near)<length*.45:
                continue
            where=int(np.median(pos[start:stop]))
            if where>edge+3:
                continue
            if end:
                where=plane.shape[1]-where
            cuts.append((side,where,start,stop))
    return cuts


def correction_mask(image,box,cuts):
    mask=Image.new("L",image.size,0)
    brush=ImageDraw.Draw(mask)
    margin=round(.09*min(box[2:]))
    for side,where,start,stop in cuts:
        rect=[where-margin,start-margin,where+margin,stop+margin]
        if side in ("top","bottom"):
            rect=[rect[1],rect[0],rect[3],rect[2]]
        brush.rectangle(rect,fill=255)
    return mask
