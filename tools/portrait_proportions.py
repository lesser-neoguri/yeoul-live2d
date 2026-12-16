"""Measure a crop before outpainting, then check the generated silhouette."""
import cv2
import numpy as np


ANATOMY = "Create a precise color-coded semantic segmentation map of the visible person. Preserve the exact positions and shape of each region. The face skin and ears are solid bright red. The neck and torso including the blouse, chest and waist are solid green. Both arms and hands including sleeves and cuffs are solid blue. All other parts, including hair, headwear, held objects, skirt or trousers, background, must be pure black. Only pure colors, flat masks, no text, no outlines, no extra elements."
_OUTFIT = "Continue the existing outfit seamlessly below the crop."
STANDING = (
    "Extend this cropped character illustration to a complete standing full-body drawing at the same scale. "
    "Preserve the exact pose, head size, expression, clothes, hands and props in the original area. "
    + _OUTFIT +
    " Draw anatomically coherent full-length legs with the same substantial volume and perspective as the upper body, "
    "natural knees, shaped calves and proportionately sized matching shoes. Natural balanced stance, matching the "
    "direction and lean of the torso. Both feet visible close to the bottom edge. Keep normal adult illustration "
    "proportions, no chibi, no miniature legs, no foreshortening of the lower body. Complete any cut off hair strands "
    "and clothing at the sides. Pure white background with a small outer margin. One character only. No shadows on "
    "the ground or text."
)
FLARED = STANDING.replace(_OUTFIT, "Complete the existing single short skirt directly at the cut with one continuous "
                          "curved hem. No extra skirt layer, no extra tiers or fabric below the existing hem. "
                          "Both thighs start immediately below this hem.")


def estimate(original, labels):
    """Find a face above a torso. A red prop alone is not a face."""
    h,w=labels.shape
    _,_,stats,_=cv2.connectedComponentsWithStats((labels==1).astype("uint8"))
    candidates=[]
    for x,y,bw,bh,area in stats[1:]:
        if not (.43 < bw/bh < 2 and y < .55*h and area > .005*w*h):
            continue
        if y==0 or y+bh>=h or area < .24*bw*bh:
            continue
        below=labels[y+bh:min(h,y+bh+int(.55*bh)),x:x+bw]
        if below.size and (below==2).mean()>.20:
            candidates.append((int(area),int(y+bh),int(bw),int(bh)))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    if len(candidates)>1 and candidates[1][0]>.65*candidates[0][0]:
        return None
    _,chin,bw,bh=candidates[0]
    alpha=np.asarray(original.getchannel("A"))>127
    rows=np.flatnonzero(alpha.any(1))
    if not len(rows):
        return None
    top=int(rows[0])
    head=chin*original.height/h-top
    # Distractors above the head, clipped crowns and tiny incidental faces
    # cannot reliably establish the scale of a standing body.
    if not (1.08*bh < head*h/original.height < 2.4*bh and head>original.height*.12):
        return None
    _,arms,stats,_=cv2.connectedComponentsWithStats((labels==3).astype("uint8"))
    widths=[]
    for i,(x,y,sw,sh,area) in enumerate(stats[1:],1):
        if sh>=.65*bh and sh>sw and area>.08*bw*bh and y+sh>chin:
            widths.append(np.median((arms[y:y+sh]==i).sum(1))*original.width/w)
    width=float(np.median(widths)) if widths else None
    if width and not .10*head < width < .39*head:
        width=None
    # Only request a short hem when the cut is one broad, flaring shape
    # below the torso. Keep narrow trousers and bust shots generic.
    runs=np.diff(np.flatnonzero(np.diff(np.r_[0,alpha[-1],0])).reshape(-1,2),axis=1)
    visible=(original.height-top)/head
    broad=bool(runs.size and runs.max()>1.12*head and 2.55<visible<3.65)
    # A garment already narrowing towards the cut should not reappear
    # as another flared tier a full head below the image.
    above=alpha[-round(.25*head):].sum(1)
    taper=broad and above[-1] < .9*np.percentile(above,90)
    return dict(method="segmentation",head_px=round(head,2),top_px=top,
                arm_px=round(width,2) if width else None,wide_hem=broad,
                tapering=bool(taper),visible_heights=round(visible,3))


def measure(fg, scale, pixels_per_source):
    """Use source units, not the height requested from the generator."""
    unit=scale["head_px"]*pixels_per_source
    _,ids,stats,_=cv2.connectedComponentsWithStats(fg.astype("uint8"))
    if len(stats)<2 or unit<8:
        raise ValueError("Missing body silhouette")
    idx=1+int(stats[1:,4].argmax())
    _,top,_,height,_=stats[idx]
    m=ids==idx
    bottom=int(top+height)
    # Ignore stray ink and count two substantial cross-sections, excluding
    # the shoes. Joined thighs still contribute to the visible length.
    widths=[]
    narrow=[]
    for y in range(bottom-1,max(top,bottom-int(3.7*unit)),-1):
        spans=np.diff(np.flatnonzero(np.diff(np.r_[0,m[y],0])).reshape(-1,2),axis=1).ravel()
        spans=spans[spans>.04*unit]
        narrow.append(spans.sum()<1.18*unit)
        if .68*unit < bottom-y < 1.90*unit and len(spans)==2:
            widths.extend(spans)
    streak=max(2,int(.08*unit))
    wide=np.flatnonzero(np.convolve(np.logical_not(narrow).astype(int),np.ones(streak),mode="valid")==streak)
    exposed=(wide[0] if len(wide) else len(narrow))/unit
    full=height/unit
    calf=float(np.median(widths))/unit if len(widths)>.22*unit else None
    arm=(scale.get("arm_px") or 0)/scale["head_px"]
    issues=[]
    if not 4.95<=full<=7.9:
        issues.append("height")
    if scale.get("wide_hem") and exposed<2.15:
        issues.append("short lower body")
    if scale.get("tapering") and full-exposed-scale["visible_heights"]>.6:
        issues.append("unexpected hem extension")
    if calf is not None and calf<max(.165,.82*arm):
        issues.append("thin legs")
    if scale.get("wide_hem") and calf is None:
        issues.append("uncertain leg scale")
    return dict(status="rejected" if issues else "measured" if calf else "height_only",
                heights=round(float(full),2),lower_heights=round(float(exposed),2),
                calf_ratio=round(calf,3) if calf else None,issues=issues)
