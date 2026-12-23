"""A sparse display track indexed solely by the original, integer source clock."""
from __future__ import annotations

from bisect import bisect_left
import textwrap

from rinkspace.analytics.footwork_terms import NAMES, subtitle_layer
from .source import digest, require


def overlaps(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def lines(label):
    return textwrap.wrap(label, 17, break_long_words=False, break_on_hyphens=False) or [label]


def _place(frame, size, labels, previous):
    _, _, _, body, boots, cx = frame
    if not body or not boots:
        return None
    width, height = size
    # Reserve enough space for either language at a 480 px playback width.
    rows = [lines(label) for label in labels]
    longest = max(sum(1.7 if ord(c) > 255 else 1 for c in line) for group in rows for line in group)
    w = round(width * max(.14, (longest * 9 + 18) / 480))
    h = round(height * (max(map(len, rows)) * 19 + 12) / 270)
    pad = max(6, round(width * .009))
    l, top, r, bottom = body
    mid = min(height-h-pad, max(pad, (top + bottom - h) / 2))
    sides = [("right", r+pad, mid), ("left", l-pad-w, mid)]
    if l > width-r:
        sides.reverse()
    choices = [("above", cx-w/2, top-pad-h)] + sides
    # If a raised hand leaves no room above, try the open side.
    # Never sacrifice blade clearance to keep a label.
    for mode, x, y in choices:
        if mode == "above":
            x = max(pad, min(width-w-pad, x))
        reset = previous is None or previous["shot"] != frame[1] or previous["side"] != mode
        def safe(px, py):
            box = [round(px), round(py), round(px)+w, round(py)+h]
            if (box[0] >= pad and box[1] >= pad and box[2] <= width-pad and box[3] <= height-pad
                    and not overlaps(box, boots) and not overlaps(box, body)):
                return box
        rect = safe(x, y)
        if rect is None:
            continue
        if not reset:
            a, b = previous["rect"][:2]
            rect = safe(.58*a+.42*x, .58*b+.42*y) or rect
        return dict(shot=frame[1], side=mode, rect=rect, reset=reset)
    return None


def build_track(doc, actions, *, version=2):
    require(type(version) is int and version in (1, 2), "Unknown subtitle track version")
    cues, rows = [], []
    pts = [f[0] for f in doc["frames"]]
    for index, action in enumerate(actions):
        start, end = action["start_pts"], action["end_pts"]
        require(type(start) is int and type(end) is int and start < end and
                (not cues or cues[-1]["end_pts"] <= start), "Overlapping or invalid cue")
        a, b = bisect_left(pts, start), bisect_left(pts, end)
        require(a < b and pts[a] == start and (pts[b] if b < len(pts) else pts[-1]+1) == end,
                "Cue boundary is not a native exposure")
        name = action["identity"]
        require(name in NAMES, "Unapproved movement")
        labels = NAMES[name]
        cues.append(dict(start_pts=start, end_pts=end, identity=name, zh=labels[0], en=labels[1]))
        if version == 2:
            cues[-1]["layer"] = subtitle_layer(name)
        previous = None
        for frame in doc["frames"][a:b]:
            placed = _place(frame, doc["size"], labels, previous)
            if placed:
                rows.append(dict(pts=frame[0], cue=index, **placed))
            previous = placed
    case = doc["case"]
    return dict(version=version, seal=doc["seal"], source_sha256=doc["source_hash"],
                parameter_sha256=case["sha256"]["motion"], camera_sha256=case["sha256"]["camera"],
                size=doc["size"], time_base=doc["time_base"], source_pts_range=[pts[0], pts[-1]],
                clock_hash=digest(pts), cues=cues, rows=rows)


def audit_track(doc, actions, track):
    """Recompute placement and independently test membership at every source PTS."""
    expected = build_track(doc, actions, version=track.get("version"))
    require(track == expected, "Changed labels, timing or position in subtitle track")
    frames = doc["frames"]
    pts = [f[0] for f in frames]
    by_pts = {r["pts"]: r for r in track["rows"]}
    require(len(by_pts) == len(track["rows"]), "Two captions on one exposure")
    cuts = hidden = side = 0
    for i, cue in enumerate(track["cues"]):
        a, b = (bisect_left(pts, cue[k]) for k in ("start_pts", "end_pts"))
        for j in (a-1, b):
            if 0 <= j < len(pts):
                require(by_pts.get(pts[j], {}).get("cue") != i, "Subtitle overrun")
        for j in range(a, b):
            row = by_pts.get(pts[j])
            if not row:
                hidden += 1
                require(j not in (a, b-1), "Action boundary has no reliable caption position")
                continue
            require(row["cue"] == i and not overlaps(row["rect"], frames[j][4]), "Blade occlusion")
            side += int(row["side"] != "above")
            if j == a or frames[j-1][1] != frames[j][1]:
                require(row["reset"], "Missing cut reset")
                cuts += int(j != a)
    return dict(actions=len(actions), visible=len(by_pts), hidden=hidden, side=side,
                cuts_inside=cuts, overrun=0, wrong_label=0, blade_overlap=0, boundary_failures=0)
