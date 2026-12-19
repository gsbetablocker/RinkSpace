"""Compare luma and chroma on the same unselected, visible filled-area stations."""
from __future__ import annotations

import numpy as np

from .ptz_contours import SHIFTS
from .ptz_offset_model import by_frame


def locate(signal, limit):
    """Estimate one rising transition independently of any other channel."""
    x = np.asarray(signal, float)
    grad = x[12:43]-x[6:37]
    j = np.argmax(grad)+9
    v = np.maximum(0., np.diff(x[j-4:j+5]))
    t = j+np.dot(v, np.arange(-3.5, 4.))/max(v.sum(), 1.e-9)
    amp = x[j+4:j+9].mean()-x[j-8:j-3].mean()
    ok = (abs(j-24) < 15 and abs(t-24) <= 14 and amp >= limit and grad.max() >= .5*amp
          and v.sum() >= .60*amp and x[j+6:j+10].mean()-x[j-9:j-5].mean() >= .65*amp)
    return t-24, amp, bool(ok)


def channels(raw):
    x = raw.astype(float)
    return np.stack([x[:, :3].mean(1), x[:, 4]-x[:, 3]], axis=1)


def probe(raw):
    # Trim the tails at each offset. Use exactly the same procedure on Y and V-U.
    z = np.sort(channels(raw), axis=0)
    trim = len(z)//6
    y, chroma = z[trim:len(z)-trim].mean(0)
    return locate(y, 4.), locate(chroma, 1.5)


def compare(data):
    rows = data["blue"]
    keys = (rows[:, 0]*data["checked"].shape[1]+rows[:, 1])*2+(rows[:, 2] > 0)
    for ids in by_frame(keys).values():
        i, m, side = rows[ids[0], :3].astype(int)
        for col, offset in enumerate(SHIFTS):
            k = ids[data["safe"][ids, col]]
            if len(k) < 12 or np.ptp(rows[k, 6]) < 120.:
                continue
            raw = data["profiles"][k, col]
            (y, ay, ly), (c, ac, lc) = probe(raw)
            a, b = probe(raw[::2]), probe(raw[1::2])
            sy, sc = (abs(a[j][0]-b[j][0]) for j in range(2))
            ly, lc = ly and sy <= 2., lc and sc <= 3.
            def signed(u):
                return float(np.median((rows[k, 8]+offset+u)/rows[k, 5]))
            yield dict(frame=int(i), material=int(m), side=int(side), control=int(offset), n=len(k),
                       first=int(rows[k, 3].min()), last=int(rows[k, 3].max()),
                       y_shift=y, c_shift=c, y_strength=ay, c_strength=ac, split_y=sy, split_c=sc,
                       luma=int(ly), chroma=int(lc), both=int(ly and lc),
                       y_px=signed(y) if ly else None, c_px=signed(c) if lc else None,
                       difference=signed(c)-signed(y) if ly and lc else None)
