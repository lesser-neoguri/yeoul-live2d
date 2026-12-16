"""Detect a baked transparency grid in opaque screenshot uploads.

A square corner or a neutral color by itself is not evidence. Require two
periodic, mutually consistent axes on the frame, and a matching run of
*both* colors in every cleared patch. Never invent alpha on the subject.
"""
import cv2
import numpy as np
from PIL import Image


def _axis(band):
    length = band.shape[1]
    limit = min(96., length / 8)
    if limit < 3:
        return None
    n = 1 << (16 * length - 1).bit_length()
    low, high = int(np.ceil(n / (2 * limit))), n // 6
    samples = np.fft.rfft(band.astype(np.float32), n=n, axis=1)[:, low:high+1]
    power = np.sum(np.abs(samples)**2, axis=0)
    k = int(np.argmax(power))
    if power[k] < .047 * length * np.count_nonzero(band) or not power[k]:
        return None
    # Opposite-phase stripes on adjacent rows add after phase doubling.
    phase = .5 * np.angle(np.sum(samples[:, k]**2))
    wave = np.cos((k+low) * (2*np.pi/n) * np.arange(length) + phase)
    return n/(2*(k+low)), np.where(wave > 0, 1, -1).astype(np.int8)


def _model(rgb):
    h, w = rgb.shape[:2]
    if min(w, h) < 48:
        return None
    nx, ny = min(12, w//16), min(12, h//16)
    ix, iy = np.r_[:nx, w-nx:w], np.r_[:ny, h-ny:h]
    hor, ver = rgb[iy, :], rgb[:, ix].transpose(1, 0, 2)
    edges = np.vstack((hor.reshape(-1, 3), ver.reshape(-1, 3)))
    neutral = np.ptp(edges, axis=1) <= 2
    hist = np.bincount(edges[neutral, 1], minlength=256)
    first = int(hist.argmax())
    hist2 = hist.copy()
    hist2[max(0,first-7):first+8] = 0
    second = int(hist2.argmax())
    if hist[second] < .08*len(edges) or hist[first]+hist[second] < .42*len(edges):
        return None
    dark, bright = sorted((first, second))
    if bright-dark < 8:
        return None
    tol = min(4, (bright-dark)//5)

    def votes(pixels):
        gray = np.ptp(pixels, axis=-1) <= 2
        value = pixels[..., 1].astype(np.int16)
        return ((np.abs(value-bright) <= tol).astype(np.int8)
                - (np.abs(value-dark) <= tol).astype(np.int8)) * gray

    sx, sy = votes(hor), votes(ver)
    ax, ay = _axis(sx), _axis(sy)
    if ax is None or ay is None or not .95 <= ax[0]/ay[0] <= 1.05:
        return None
    x, y = ax[1], ay[1]
    def agreement(band, along, across):
        return (band * across[:,None] * along).sum()/max(np.count_nonzero(band), 1)
    a, b = agreement(sx,x,y[iy]), agreement(sy,y,x[ix])
    if min(abs(a), abs(b)) < .74 or a*b <= 0:
        return None
    if a < 0:
        x *= -1
    # Recover exact tile boundaries after fractional screenshot scaling.
    for _ in range(2):
        for band, along, across in ((sx,x,y[iy]), (sy,y,x[ix])):
            score = (band * across[:,None]).sum(0)
            known = np.abs(score) > .28*len(band)
            along[known] = np.sign(score[known])
    if min(agreement(sx,x,y[iy]), agreement(sy,y,x[ix])) < .90:
        return None
    return dark, bright, tol, x, y, (ax[0]+ay[0])/2


def remove_grid(rgb, plate):
    """Return the identity on uncertainty, including actual transparent files."""
    fit = _model(rgb)
    if fit is None:
        return plate, 0
    dark, bright, tol, x, y, size = fit
    matched = np.empty(rgb.shape[:2], np.uint8)
    for i in range(0, len(y), 128):
        part = rgb[i:i+128]
        phase = x * y[i:i+128, None]
        expected = np.where(phase > 0, bright, dark).astype(np.int16)
        matched[i:i+128] = ((np.ptp(part, axis=-1) <= 2)
                            & (np.abs(part[:,:,1]-expected) <= tol))
    # Four-neighbour connectivity separates diagonal light tiles on
    # solid white fabric. Reject single-color or tiny coincidental matches.
    n, labels, stats, _ = cv2.connectedComponentsWithStats(matched, connectivity=4)
    area = stats[:, cv2.CC_STAT_AREA]
    count = np.bincount(labels[rgb[:,:,1] <= dark+tol], minlength=n)
    keep = ((area >= 1.45*size*size)
            & (np.minimum(count, area-count) >= np.maximum(.21*size*size, .15*area)))
    keep[0] = False
    alpha = np.asarray(plate.getchannel('A'))
    good = keep[labels]
    window = 2*int(np.ceil(.92*size))+1
    # Do not extend into white highlights connected to the background by
    # one pixel. Require local checker contrast and independent matte evidence.
    def density(selection):
        return cv2.boxFilter(selection.astype(np.uint8), cv2.CV_32F, (window,window))
    good &= ((density(good & (rgb[:,:,1] <= dark+tol)) > .058)
             & (density(good & (rgb[:,:,1] >= bright-tol)) > .058))
    # Some holes (e.g. the far side of the neck) can be entirely
    # mislabelled as foreground. Accept them only when both axes repeat,
    # the palette is balanced and nearly every sample has the exact
    # expected shade. This excludes white cloth and isolated line work.
    def evidence(mask, jump):
        left, right = mask
        ids = left[(left == right) & jump]
        return np.bincount(ids, minlength=n)
    transitions_x = evidence((labels[:,1:], labels[:,:-1]), x[1:] != x[:-1])
    transitions_y = evidence((labels[1:], labels[:-1]), (y[1:] != y[:-1])[:,None])
    exact = np.zeros(n, np.int64)
    for i in range(0, len(y), 128):
        chunk = rgb[i:i+128]
        pixels = ((chunk[:,:,1] == np.where(x*y[i:i+128,None] > 0, bright, dark))
                  & (np.ptp(chunk, axis=-1) == 0))
        exact += np.bincount(labels[i:i+128][pixels], minlength=n)
    certain = (keep & (area >= 4.5*size*size) & (exact > .91*area)
               & (np.minimum(count, area-count) >= .30*area)
               & (np.minimum(transitions_x, transitions_y) > 2.5*size))
    change = good & (alpha > 0) & ((alpha < 244) | certain[labels] | (density(alpha < 230) > .30))
    removed = int(change.sum())
    if not removed or np.count_nonzero((alpha >= 128) & ~change) < max(20, .35*np.count_nonzero(alpha >= 128)):
        return plate, 0
    rgba = np.array(plate)
    rgba[change, 3] = 0
    return Image.fromarray(rgba), removed
