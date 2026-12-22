"""Draw native image evidence and metric q16 projections on a common source clock."""
from __future__ import annotations

from contextlib import contextmanager
from fractions import Fraction
import os
from pathlib import Path

import cv2
import numpy as np

from ..rink_bundle import board_surface
from ..rink_optics import apparent_print, project_optical
from .draw import COLORS, text

SUB = 64
POINT = (44, 46, 250)
REFERENCE = (110, 246, 105)


def visible_runs(uv, size):
    """Keep segments crossing the viewport, without connecting rejected vertices."""
    w, h = size
    a, b = uv[:-1], uv[1:]
    finite = np.isfinite(uv).all(axis=1)
    keep = finite[:-1] & finite[1:]
    for axis, limit in enumerate((w, h)):
        keep &= (a[:, axis] >= -2) | (b[:, axis] >= -2)
        keep &= (a[:, axis] < limit + 2) | (b[:, axis] < limit + 2)
    borders = np.diff(np.r_[False, keep, False].astype(np.int8))
    for start, stop in zip(np.flatnonzero(borders == 1), np.flatnonzero(borders == -1)):
        yield np.rint(np.clip(uv[start:stop+1], -1.e7, 1.e7) * SUB).astype(np.int32)


def _densify(vertices, normals, step):
    """Subdivide metric chords before the nonlinear lens, including a closing edge."""
    xyz = np.asarray(vertices, dtype=float)
    lengths = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    counts = np.maximum(1, np.ceil(lengths / step).astype(int))
    if np.all(counts == 1):
        return xyz, normals
    starts = np.cumsum(counts) - counts
    i = np.repeat(np.arange(len(counts)), counts)
    t = ((np.arange(len(i)) - starts[i]) / counts[i])[:, None]

    def lerp(values):
        values = np.asarray(values, dtype=float)
        return np.vstack((values[i] + t * (values[i + 1] - values[i]), values[-1]))

    return lerp(xyz), None if normals is None else lerp(normals)


def metric_grid(length, shape, lip=None, *, face_offset=None):
    """One-metre XY lattice on the contact plane and six rows on the rink face.

    The board's half-metre divisions are distributed over one full lap to
    avoid a narrow seam. Both its top and its foot follow the physical model.
    An optional face_offset(foot, z, structural_offset) supplies the signed
    outward depth of internal lines on a separately calibrated display face.
    """
    width, radius, height, front = shape[:4]
    if not length > width > 2 * radius > 0 or height <= 0:
        raise ValueError("Invalid rounded rink")
    paths = []
    for axis, (a, b) in enumerate(((length / 2, width / 2), (width / 2, length / 2))):
        for j in range(1 - int(np.ceil(a)), int(np.ceil(a))):
            delta = max(0., abs(j) - (a - radius))
            limit = b - radius + np.sqrt(max(0., radius**2 - delta**2))
            points = np.zeros((int(np.ceil(2 * limit / .10)) + 1, 3))
            points[:, axis] = j
            points[:, 1 - axis] = np.linspace(-limit, limit, len(points))
            paths.append(("ice_major" if j % 5 == 0 else "ice_minor", points, None))

    perimeter = 2 * (length + width - 4 * radius) + 2 * np.pi * radius

    def strip(s):
        foot = board_surface(s, 0., shape, length)
        inward = foot[:, :2] - board_surface(s, 0., shape, length, offset=1.)[:, :2]
        extra = lip.offset(*foot[:, :2].T) if lip is not None else 0.
        top = board_surface(s, height, shape, length, offset=front + extra)
        return foot, top, inward

    def surface(foot, points, inward):
        if face_offset is not None:
            structure = np.sum((foot[:, :2] - points[:, :2]) * inward, axis=1)
            depth = face_offset(foot, points[:, 2], structure)
            internal = (points[:, 2] > 0) & (points[:, 2] < height)
            shift = np.where(internal, structure - depth, 0.)
            if not np.isfinite(shift).all():
                raise ValueError("Non-finite display face offset")
            points[:, :2] += shift[:, None] * inward
        return points

    foot, top, inward = strip(np.linspace(0, perimeter, int(np.ceil(perimeter / .04)) + 1))
    for j in range(7):
        paths.append(("wall_major" if j % 3 == 0 else "wall_minor",
                      surface(foot, foot + (top - foot) * (j / 6), inward), inward))
    bays = max(10, 10 * round(perimeter / 5))
    foot, top, inward = strip(np.arange(bays) * (perimeter / bays))
    for j, (bottom, cap, normal) in enumerate(zip(foot, top, inward)):
        count = int(np.ceil(height / .04)) + 1
        samples = np.linspace(bottom, cap, count)
        if face_offset is not None:
            samples = surface(np.broadcast_to(bottom, (count, 3)), samples,
                              np.broadcast_to(normal, (count, 2)))
        paths.append(("wall_major" if j % 5 == 0 else "wall_minor",
                      samples, np.broadcast_to(normal, (len(samples), 2))))
    return paths


def load_overlays(path):
    """Restore an archived grid and print outline without resampling their paths."""
    with np.load(path, allow_pickle=False) as packet:
        grid = GridOverlay.__new__(GridOverlay)
        grid.xyz = packet["grid_xyz"]
        grid.normals = packet["grid_normals"]
        grid.facing = packet["grid_facing"]
        grid.groups = {str(name): slice(*r) for name, r in
                       zip(packet["grid_names"], packet["grid_ranges"], strict=True)}
        lines = OpticalOverlay.__new__(OpticalOverlay)
        lines.xyz = packet["outline_xyz"]
        lines.print_mask = packet["print_mask"]
        normals = packet["outline_normals"]
        lines.groups = []
        for name, r in zip(packet["outline_types"], packet["outline_ranges"], strict=True):
            ix = slice(*r)
            direction = normals[ix]
            lines.groups.append((str(name), ix, None if np.isnan(direction).all() else direction))
        lines.labels = [(str(name), slice(*r)) for name, r in
                        zip(packet["markers"], packet["marker_ranges"], strict=True)]
        if (grid.normals.shape != (len(grid.xyz), 2) or
                lines.print_mask.shape != (len(lines.xyz),) or normals.shape != (len(lines.xyz), 2)):
            raise ValueError("Inconsistent overlay geometry")
        return grid, lines


class GridOverlay:
    """Project independent world paths in batches, with explicit pen-up vertices."""

    def __init__(self, paths):
        xyz, normals, self.groups = [], [], {}
        cursor = 0
        for kind in ("ice_minor", "ice_major", "wall_minor", "wall_major"):
            start = cursor
            for name, points, direction in paths:
                if kind != name:
                    continue
                # Each separator is masked after projection, so no false bridge
                # connects successive spans even when both endpoints are visible.
                xyz.extend((points, points[-1:]))
                normals.extend((direction if direction is not None else
                                np.full((len(points), 2), np.nan), np.zeros((1, 2))))
                cursor += len(points) + 1
            self.groups[kind] = slice(start, cursor)
        self.xyz = np.concatenate(xyz)
        self.normals = np.concatenate(normals)
        self.facing = np.einsum("ij,ij->i", self.xyz[:, :2], self.normals)

    def draw(self, image, camera):
        uv = project_optical(camera, self.xyz)
        # A NaN normal denotes a horizontal ice path, visible from above.
        uv[self.normals @ camera[:2] <= self.facing] = np.nan
        counts = {}
        for kind, ix in self.groups.items():
            runs = list(visible_runs(uv[ix], image.shape[1::-1]))
            counts[kind] = len(runs)
            if not runs:
                continue
            wall = kind.startswith("wall")
            major = kind.endswith("major")
            if wall or major:
                cv2.polylines(image, runs, False, (43, 36, 22), 2, cv2.LINE_AA, 6)
            if wall:
                color = (72, 177, 255) if major else (123, 213, 255)
            else:
                color = (229, 232, 50) if major else (156, 107, 11)
            cv2.polylines(image, runs, False, color, 1, cv2.LINE_AA, 6)
        return counts


class OpticalOverlay:
    """Batch world geometry so the fitted lens is applied once to all paths."""

    def __init__(self, paths, markers):
        # paths contain (kind, XYZ polyline, optional inward normals per vertex).
        self.groups = []
        vertices = []
        cursor = 0
        for kind, xyz, normals in paths:
            xyz, normals = _densify(xyz, normals, .04)
            vertices.append(xyz)
            self.groups.append((kind, slice(cursor, cursor + len(xyz)), normals))
            cursor += len(xyz)
        self.labels = []
        for label, a, b in markers:
            self.labels.append((label, slice(cursor, cursor + 2)))
            vertices.append([a, b])
            cursor += 2
        self.xyz = np.concatenate(vertices).astype(float)
        self.print_mask = np.zeros(len(self.xyz), bool)
        for kind, ix, _ in self.groups:
            if kind == "ice":
                self.print_mask[ix] = True

    def draw(self, canvas, camera, active_labels, *, print_depth_scale=None):
        height, width = canvas.shape[:2]
        xyz = self.xyz
        if print_depth_scale is not None:
            xyz = xyz.copy()
            xyz[self.print_mask] = apparent_print(camera, xyz[self.print_mask], print_depth_scale)
        uv = project_optical(camera, xyz)
        layers = {}
        for kind, ix, normals in self.groups:
            points = uv[ix]
            if normals is not None:
                inward = ((camera[:2] - self.xyz[ix, :2]) * normals).sum(axis=1) > 0
                points[~inward] = np.nan
            layers.setdefault(kind, []).extend(visible_runs(points, (width, height)))
        for kind, runs in layers.items():
            if not runs:
                continue
            cv2.polylines(canvas, runs, False, (24, 30, 41), 2, cv2.LINE_AA, 6)
            cv2.polylines(canvas, runs, False, COLORS[kind], 1, cv2.LINE_AA, 6)
        tags = 0
        for label, ix in self.labels:
            if label not in active_labels:
                continue
            p = uv[ix]
            if not np.isfinite(p).all() or not (0 <= p[0, 0] < width and 0 <= p[0, 1] < height):
                continue
            if np.linalg.norm(p[0] - p[1]) > height:
                continue
            a, b = np.rint(p * SUB).astype(np.int32)
            for col, thick in (((24, 30, 41), 3), (REFERENCE, 2)):
                cv2.line(canvas, a, b, col, thick, cv2.LINE_AA, 6)
            x, y = np.rint(p[0]).astype(int)
            text(canvas, label, (min(width - 50, x + 5), max(20, y - 5)), .55, REFERENCE)
            tags += 1
        return {**{key: len(v) for key, v in layers.items()}, "labels": tags}


def draw_observations(canvas, uv):
    """Display only genuine image measurements. Keep the supplied subpixel centres."""
    h, w = canvas.shape[:2]
    uv = np.asarray(uv)
    valid = np.all((uv >= 0) & (uv < [w, h]), axis=1)
    pixels = np.rint(uv[valid] * SUB).astype(np.int32)
    # Batch tiny diamonds, equivalent to a 1.4 px radius point.
    offsets = np.array([[0, -88], [88, 0], [0, 88], [-88, 0]], np.int32)
    pts = pixels[:, None, :] + offsets
    if len(pts):
        cv2.polylines(canvas, list(pts), True, POINT, 1, cv2.LINE_AA, 6)
    return int(valid.sum())


@contextmanager
def review_writer(path: Path, size, *, time_base, rate, codec="h264_nvenc", cq: int | str | None = None):
    """Write one review stream, allowing several views of the same native exposure."""
    import av

    clock = Fraction(*time_base)
    last = None
    with av.open(str(path), "w", options={"video_track_timescale": str(clock.denominator)}) as out:
        stream = out.add_stream(codec, rate=rate)
        stream.width, stream.height = size
        stream.pix_fmt = "yuv420p"
        stream.time_base = stream.codec_context.time_base = clock
        stream.codec_context.max_b_frames = 0
        stream.codec_context.gop_size = max(1, round(2 * rate))
        if codec == "h264_nvenc":
            quality = str(cq if cq is not None else os.environ.get("RINKSPACE_REVIEW_CQ", "22"))
            stream.options = {"preset": "p4", "rc": "vbr", "cq": quality, "b": "0"}
        else:
            quality = str(cq if cq is not None else os.environ.get("RINKSPACE_REVIEW_CRF", "21"))
            stream.options = {"preset": "veryfast", "crf": quality}

        def write(tick, image):
            nonlocal last
            if not isinstance(tick, (int, np.integer)) or (last is not None and tick <= last):
                raise ValueError("Expected increasing integer video PTS")
            if image.shape != (size[1], size[0], 3) or image.dtype != np.uint8:
                raise ValueError("Incorrect review canvas size or type")
            frame = av.VideoFrame.from_ndarray(image, format="bgr24")
            frame.pts = last = int(tick)
            frame.time_base = clock
            out.mux(stream.encode(frame))

        yield write
        if last is None:
            raise ValueError("Missing review frames")
        out.mux(stream.encode(None))


def encode_review(path: Path, frames, size, *, time_base, rate, codec="h264_nvenc", cq: int | str | None = None):
    """Encode (relative integer PTS, BGR frame) pairs. No resampling at an average FPS."""
    with review_writer(path, size, time_base=time_base, rate=rate, codec=codec, cq=cq) as write:
        for tick, image in frames:
            write(tick, image)

def hide_openings(grid, outline, scene, openings, *, sill=.22):
    """Clip the visible wall only. Keep the skirt and the ice continuous."""
    from scipy.spatial import cKDTree
    ice = scene["ice"]
    shape = ice["width_m"], ice["radius_m"]
    length = ice["length_m"]
    per = ice["perimeter_m"]
    s = np.linspace(0, per, int(np.ceil(per/.01)), endpoint=False)
    tree = cKDTree(board_surface(s, np.zeros(len(s)), shape, length)[:, :2])

    def blocked(xyz):
        visible = xyz[:, 2] > sill
        station = s[tree.query(xyz[visible, :2])[1]]
        hide = np.zeros(len(station), bool)
        for lo, hi in openings:
            hide |= (station-lo) % per < (hi-lo) % per
        visible[visible] = hide
        return visible

    grid.facing[blocked(grid.xyz)] = np.inf
    for kind, ix, n in outline.groups:
        if kind == "board" and n is not None:
            n[blocked(outline.xyz[ix])] = 0.


def marker_vectors(image, q, markers, controls):
    """Measured controls are crosses. Amber ticks are predicted visible edges."""
    if len(controls):
        for u, v in project_optical(q, controls):
            x, y = int(round(u)), int(round(v))
            if 0 <= x < image.shape[1] and 0 <= y < image.shape[0]:
                for col, thick in (((25, 25, 25), 3), ((255, 240, 72), 1)):
                    cv2.drawMarker(image, (x, y), col, cv2.MARKER_CROSS, 13, thick, cv2.LINE_AA)
    for u, v, height in markers:
        a = (int(round(u)), int(round(v-.5*height)))
        b = (a[0], int(round(v+.5*height)))
        for color, thick in (((20, 20, 20), 3), ((32, 150, 255), 2)):
            cv2.line(image, a, b, color, thick, cv2.LINE_AA)


class ShotPanel:
    """Upright rink plan, full-resolution source clock and measurement summaries."""
    cyan = (238, 204, 62)
    gray = (191, 168, 145)
    white = (242, 239, 226)
    orange = (92, 183, 254)
    green = (132, 218, 113)
    gold = (61, 211, 255)
    def __init__(self, scene, outline, title, font, bold, ends, *, orientation=(-1, 1)):
        from functools import lru_cache
        from PIL import Image, ImageDraw, ImageFont
        self.ori = np.asarray(orientation)
        ice = scene["ice"]
        self.scale = min(534./ice["length_m"], 265./ice["width_m"])
        self.origin = np.array([320., 383.])
        s = np.linspace(0, ice["perimeter_m"], 600)
        xy = board_surface(s, s*0., [ice["width_m"], ice["radius_m"]], ice["length_m"])[:, :2]
        line = self.xy(xy)
        mask = np.zeros((600, 640), np.uint8)
        cv2.fillPoly(mask, [line], 255)
        y, x = np.nonzero(mask[::2, ::2])
        self.raster = (y, x)
        self.floor = np.c_[((np.c_[x, y]*2-self.origin)/self.scale)*self.ori, x*0.]
        self.mask = np.zeros((300, 320), np.uint8)
        @lru_cache(maxsize=100)
        def label(value, size, heavy, color):
            face = ImageFont.truetype(str(bold if heavy else font), size)
            im = Image.new("RGB", (int(face.getlength(value)+8), size*2), (19, 14, 8))
            ImageDraw.Draw(im).text((2, size), value, fill=color, font=face, anchor="lm")
            return np.array(im)
        self._glyph = label
        img = np.full((1080, 640, 3), (19, 14, 8), np.uint8)
        self.base = img
        for y in (72, 172, 581, 652, 816, 978):
            cv2.line(img, (26, y), (614, y), (56, 47, 37), 1)
        self.label(img, 26, 37, title, 23, self.white, True)
        self.label(img, 502, 37, "相机 01", 21, self.cyan, True)
        self.label(img, 26, 122, "原片", 20, self.gray)
        self.label(img, 26, 210, ends[0], 21, self.orange, True)
        self.label(img, 261, 210, "冰面文字正向", 18, self.gray)
        self.label(img, 547, 210, ends[1], 21, self.cyan, True)
        img[:600][mask > 0] = (43, 32, 21)
        for x in range(-round(ice["length_m"]/2), round(ice["length_m"]/2)+1):
            px = self.xy(np.array([x, 0]))[0]
            if 0 <= px < 640:
                img[:600, px][mask[:, px] > 0] = (69, 51, 36) if x % 5 == 0 else (53, 40, 28)
        for y in range(-round(ice["width_m"]/2), round(ice["width_m"]/2)+1):
            py = self.xy(np.array([0, y]))[1]
            if 0 <= py < 600:
                img[py][mask[py] > 0] = (69, 51, 36) if y % 5 == 0 else (53, 40, 28)
        for kind, ix, _ in outline.groups:
            if kind == "ice":
                cv2.polylines(img, [self.xy(outline.xyz[ix, :2])], False, (143, 106, 79), 1, cv2.LINE_AA)
        cv2.polylines(img, [line], True, (184, 157, 123), 3, cv2.LINE_AA)
        for name, ix in outline.labels:
            px, py = self.xy(outline.xyz[ix, :2].mean(0))
            if py < 254:
                py -= 9
            elif px < 68:
                px -= 26
            else:
                continue
            self.num(img, px-10, py, name, .44, self.green, 1)
        for x, s1 in [(24, "光心高度"), (311, "有效焦距")]:
            self.label(img, x, 617, s1, 18, self.gray)
        self.label(img, 25, 682, "原画偏差中位数", 21, self.white, True)
        self.label(img, 528, 682, "像素", 17, self.gray)
        self.items = [
            ("blue", "围挡底边", self.cyan), ("ink", "冰标轮廓", self.gold),
            ("fixed", "固定标志", self.white), ("marker", "可见亮边", self.orange)]
        for i, (key, desc, col) in enumerate(self.items):
            self.label(img, 26+287*(i % 2), 729+49*(i//2), desc, 19, col)
        self.label(img, 25, 849, "冰面每格 1 米，粗线间隔 5 米。围挡每列约 0.5 米。", 18, self.gray)
        self.label(img, 25, 886, "绿线为图文位置，橙线为亮边预测，青色十字为固定点。", 17, self.gray)
        self.label(img, 25, 925, "空项表示当前画面可用读点不足。", 17, self.gray)
        self.label(img, 26, 1013, "片内", 19, self.gray)

    def xy(self, points):
        return np.rint(points*self.ori*self.scale+self.origin).astype(np.int32)

    def label(self, image, x, y, s, size, color, bold=False):
        patch = self._glyph(s, size, bold, color)
        h, w = patch.shape[:2]
        if x+w > 640:
            raise ValueError("Panel text too wide: "+s)
        image[y-size:y-size+h, x:x+w] = patch

    @staticmethod
    def num(img, x, y, value, size, color, thick=2):
        cv2.putText(img, str(value), (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    size, color, thick, cv2.LINE_AA)

    def draw(self, q, source, ff, shot, mount, elapsed, rows, delay, repeat, hidden, progress):
        img = self.base.copy()
        self.num(img, 93, 134, source, 1.18, self.white)
        self.num(img, 442, 132, "F"+str(ff), 1., self.cyan)
        if not hidden:
            uv = project_optical(q, self.floor)
            mask = self.mask.copy()
            mask[self.raster] = (np.all((uv >= 0) & (uv < [1920, 1080]), axis=1)*255).astype("u1")
            mask = cv2.resize(mask, (640, 600), interpolation=cv2.INTER_LINEAR)
            tint = np.zeros_like(img[:600])
            tint[:] = (68, 35, 1)
            cv2.add(img[:600], tint, dst=img[:600], mask=mask)
            c = self.xy(q[:2])
            v = cv2.Rodrigues(q[3:6])[0][2, :2]*self.ori
            end = np.rint(c + v*41/max(.1, np.linalg.norm(v))).astype(np.int32)
            cv2.arrowedLine(img, c, end, self.orange, 2, cv2.LINE_AA, tipLength=.23)
            cv2.circle(img, c, 6, self.orange, 3, cv2.LINE_AA)
        self.label(img, 25, 553, shot+"    "+mount, 19, self.white, True)
        self.num(img, 419, 560, f"25 Hz   {-delay} ms", .61, self.cyan, 1)
        self.num(img, 148, 626, "--" if hidden else f"{q[2]:.2f} m", .74, self.white)
        self.num(img, 440, 626, "--" if hidden else f"{q[6]:.0f} px", .74, self.white)
        for i, (code, label, color) in enumerate(self.items):
            x = rows[code]
            value = f"{x:.2f}" if not hidden and np.isfinite(x) else "--"
            self.num(img, 158+288*(i % 2), 738+48*(i//2), value, .78, color)
        self.num(img, 94, 1022, elapsed, .73, self.white)
        notice = "叠化过渡" if hidden else ("重复显示" if repeat else "独立曝光")
        self.label(img, 465, 1014, notice, 20, self.orange if hidden or repeat else self.cyan, True)
        cv2.line(img, (30, 1054), (612, 1054), (95, 65, 40), 5)
        cv2.line(img, (30, 1054), (30+int(progress*582), 1054), self.cyan, 5)
        return img


def near_side_limit(outline, q, raw):
    """Occlusion by the camera-side upper rail. Refine on its dark cover.

    The high-camera footprint can extend geometrically behind the judges. This
    is a visibility mask for review only. It never enters the optical fit.
    """
    h, w = raw.shape[:2]
    for kind, ix, normals in outline.groups:
        if kind != "board" or normals is None or outline.xyz[ix.start, 2] < .2:
            continue
        xyz = outline.xyz[ix]
        if xyz[0, 2] >= q[2]:
            continue
        near = ((q[:2]-xyz[:, :2])*normals).sum(axis=1) < 0
        if near.sum() < 2:
            continue
        uv = project_optical(q, xyz[near])
        ok = np.isfinite(uv).all(1) & (uv[:, 0] > -64) & (uv[:, 0] < w+64)
        if ok.sum() < 2:
            continue
        array = uv[ok]
        x, y = array[array[:, 0].argsort()].T
        u = np.arange(w)
        v = np.interp(u, x, y, left=h+1, right=h+1)
        ii = np.flatnonzero((v >= 0) & (v < h+1))
        if len(ii) < 2:
            continue
        vi = np.rint(v[ii]).astype(int)
        j = np.arange(-68, 21)
        cols = raw[np.clip(vi[:, None]+j, 0, h-1), ii[:, None]]
        lum = cols.mean(axis=-1)
        change = lum[:, :-8]-lum[:, 8:]
        jump = change.argmax(axis=1)
        good = (change[np.arange(len(ii)), jump] > 85) & (lum[np.arange(len(ii)), jump+8] < 64)
        off = np.where(good, j[jump]+4, 0.).astype('f')
        if len(ii) >= 25:
            from scipy.ndimage import median_filter
            off = median_filter(off, size=25, mode="nearest")
        v[ii] += off
        return np.clip(v, 0, h).astype(int)
    return None

