"""Depth-aware original-pixel review of a layered exposure motion fit."""

from pathlib import Path
import hashlib
import os
import time
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from rinkspace.rink_optics import project_optical
from rinkspace.review.exposure_review import review_writer
from .programme_world_motion import ProgrammeMotion, quat_matrices
from .body_review_overlay import MaterialRaster, draw_native_overlay
from .body_prior import SMPLX_MODEL
from .programme_skate_assembly import exposed_boot_vertices


def _brace_window(packet, times, selection):
    """Expand the protected arm region only while the chest assists the reach."""
    if "arm_brace_chest_blend" not in packet:
        return None
    keys = np.asarray(packet["arm_brace_chest_window"])
    bounds = packet["arm_brace_states"]
    extra = packet["arm_brace_chest_blend"]
    if (keys.shape != (4,) or not np.issubdtype(keys.dtype, np.integer)
            or keys[0] < bounds[0] or keys[-1] > bounds[-1] or np.any(keys[1:] <= keys[:-1])
            or extra.shape != packet["arm_brace_blend"].shape
            or not np.isfinite(extra).all() or (extra < 0).any() or (extra > 1).any()):
        raise ValueError("Invalid chest skin window")
    return times[keys], extra[selection]


def _skin_mix(t, mix, window):
    if window is None:
        return mix[None, :, None]
    from .exposure_arm_brace import _ease
    (a, b, c, d), extra = window
    fade = _ease(np.minimum((t-a)/(b-a), (d-t)/(d-c))).astype(mix.dtype)
    return (mix + fade[:, None]*np.maximum(extra-mix, 0.))[:, :, None]


def surface_batches(motion, packet, times, batch=64, selection=None, *, device="cuda"):
    """Skin exact poses on any motion-clock grid, including pose correctives."""
    import torch

    def gpu(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device)

    ix = slice(None) if selection is None else selection
    with np.load(SMPLX_MODEL) as model:
        weights = gpu(model["weights"][ix])
        shaped = gpu(model["v_template"][ix] + model["shapedirs"][ix, :, :10] @ packet["betas"])
        dirs = gpu(model["posedirs"][ix].transpose(2, 0, 1).reshape(486, -1).copy())
    rest = gpu(packet["rest"])
    protected = []
    if "arm_roll_blend" in packet:
        from .exposure_arm_roll import reference_motion as before_roll
        bounds = packet["contact_curve_ns"][[0, -1]] / 1.e9
        protected.append((before_roll(motion), packet["arm_roll_blend"][ix], *bounds, None))
    if "arm_brace_blend" in packet:
        from .exposure_arm_brace import reference_motion as before_brace
        bounds = motion.times[packet["arm_brace_states"][[0, -1]] + [-1, 1]]
        window = _brace_window(packet, motion.times, ix)
        protected.append((before_brace(motion), packet["arm_brace_blend"][ix], *bounds, window))
    for _, mix, _, _, _ in protected:
        if not np.isfinite(mix).all() or (mix < 0).any() or (mix > 1).any():
            raise ValueError("Invalid arm skin weights")

    def skin(curve, t, pose):
        R = gpu(pose["rotations"])
        trans = gpu(pose["joints"]) - (R @ rest[:, :, None]).squeeze(-1)
        transform = torch.cat((R, trans[:, :, :, None]), -1)
        lbs = (weights @ transform.flatten(2)).reshape(len(t), -1, 3, 4)
        correction = gpu(quat_matrices(curve.rot(t))[:, 1:] - np.eye(3))
        v = shaped + (correction.reshape(-1, 486) @ dirs).reshape(len(t), -1, 3)
        return ((lbs[:, :, :, :3] @ v[:, :, :, None]).squeeze(-1) + lbs[:, :, :, 3]).cpu().numpy()

    for i in range(0, len(times), batch):
        t = np.asarray(times[i : i + batch])
        pose = motion(t)
        mesh = skin(motion, t, pose)
        for reference, mix, left, right, window in protected:
            if not np.any((t >= left) & (t <= right)):
                continue
            original = skin(reference, t, reference(t))
            # Preserve reference vertices exactly on the entire grip patch.
            active = (t >= left) & (t <= right)
            blend = _skin_mix(t[active], mix, window)
            mesh[active] = np.where(blend == 1., mesh[active],
                                    original[active] + blend*(mesh[active]-original[active]))
        if "lining_vertex" in packet:
            if selection is None:
                dest, src = packet["lining_vertex"], slice(None)
            else:
                _, dest, src = np.intersect1d(selection, packet["lining_vertex"], return_indices=True)
            ankle = packet["lining_side"][src] + 7
            fitted = pose["joints"][:, ankle] + np.einsum(
                "nvij,vj->nvi", pose["rotations"][:, ankle], packet["lining_local_m"][src]
            )
            mesh[:, dest] += packet["lining_mix"][src][None, :, None] * (fitted - mesh[:, dest])
            if "lining_cuff_contact" in packet:
                from .programme_skate_assembly import fit_posed_cuff_skin
                time = packet['motion_state_ns']*1.e-9
                alpha = packet['skate_upper_coefficients'].reshape(len(time),-1)
                coeff = np.stack([np.interp(t,time,col) for col in alpha.T],-1)
                mesh[:,dest] = fit_posed_cuff_skin(
                    packet, mesh[:,dest], packet['lining_side'][src],
                    pose['joints'][:,7:9],pose['rotations'][:,7:9],coeff.reshape(-1,2,2))
        yield i, mesh, pose


def surface_cache(track, packet, path, batch=64, *, sample_ns=None, device="cuda"):
    """Cache a full skin for the actual player/reprojection data."""
    motion = ProgrammeMotion.from_exposures(track, packet)
    output = None
    try:
        times = motion.times if sample_ns is None else np.asarray(sample_ns, dtype=np.int64) / 1.e9
        for i, mesh, _ in surface_batches(motion, packet, times, batch=batch, device=device):
            if output is None:
                output = np.lib.format.open_memmap(
                    path, mode="w+", dtype=np.float32, shape=(len(times), mesh.shape[1], 3)
                )
            output[i : i + len(mesh)] = mesh
        if output is not None:
            output.flush()
    finally:
        if output is not None and getattr(output, "_mmap", None) is not None:
            output._mmap.close()


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def surface_hot_cache(track, packet, parameter_path, cache_root, *, max_slots: int = 2, batch: int = 64, sample_ns=None, device="cuda") -> Path:
    """Content-addressed bounded hot cache for baked SMPL-X skin vertices.

    Reuses ``skin_<sha12>.npy`` when ``parameter_path`` matches, and evicts the
    oldest unlocked slots beyond ``max_slots`` instead of leaving per-trial
    500+ MiB ``skin.npy`` files in every review folder.
    """
    from rinkspace.viewer3d.cache_use import file_lock

    param = Path(parameter_path).expanduser().resolve()
    if not param.is_file():
        raise FileNotFoundError(f"Fitted parameter file not found: {param}")
    root = Path(cache_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    slots = max(1, int(max_slots))
    sha = _file_sha256(param)
    if sample_ns is not None:
        sample_ns = np.ascontiguousarray(sample_ns)
        if sample_ns.dtype.kind not in "iu" or sample_ns.ndim != 1 or not len(sample_ns):
            raise ValueError("Expected integer motion ticks for a sampled surface")
        sha = hashlib.sha256(sha.encode() + device.encode() + sample_ns.astype("<i8").tobytes()).hexdigest()
    target = root / f"skin_{sha[:12]}.npy"
    sidecar = root / f"skin_{sha[:12]}.sha256"

    with file_lock(root / ".skin_cache.lock"):
        hit = False
        if target.is_file() and sidecar.is_file():
            try:
                if sidecar.read_text(encoding="utf-8").strip() == sha:
                    probe = np.load(target, mmap_mode="r", allow_pickle=False)
                    hit = probe.ndim == 3 and probe.shape[2] == 3 and probe.shape[0] > 0
                    if getattr(probe, "_mmap", None) is not None:
                        probe._mmap.close()
            except (OSError, ValueError):
                hit = False
        if hit:
            now = time.time()
            os.utime(target, (now, now))
            os.utime(sidecar, (now, now))
        else:
            tmp = root / f".skin_{sha[:12]}_{os.getpid()}_{time.time_ns()}.tmp.npy"
            try:
                options = {} if sample_ns is None and device == "cuda" else dict(sample_ns=sample_ns, device=device)
                surface_cache(track, packet, tmp, batch=batch, **options)
                tmp.replace(target)
                sidecar.write_text(sha + "\n", encoding="utf-8")
            finally:
                tmp.unlink(missing_ok=True)

        # Rotate oldest slots beyond max_slots (ignoring any mapped file in use).
        entries = []
        for item in root.glob("skin_*.npy"):
            if item.is_symlink() or not item.is_file():
                continue
            try:
                entries.append((item.lstat().st_mtime, item))
            except OSError:
                continue
        entries.sort(key=lambda row: row[0], reverse=True)
        kept = {target}
        for _, item in entries:
            if item in kept:
                continue
            if len(kept) < slots:
                kept.add(item)
                continue
            try:
                item.unlink()
                item.with_suffix(".sha256").unlink(missing_ok=True)
            except PermissionError:
                pass
    return target


def frame_overlay(raw, camera, model, row, state_id, data, vertices, raster):
    j = data["joints"][state_id]
    a = data["rotations"][state_id, 7:9]

    def placed(x):
        return (j[7:9, None] + x @ a.transpose(0, 2, 1)).reshape(-1, 3)

    shell = placed(exposed_boot_vertices(model,state_id))
    runner = placed(model["skate_edge_local_m"].mean(1))
    V = vertices[state_id]
    points = np.vstack((j, data["skates"][state_id].reshape(-1, 3), runner, shell, V))
    q = camera.c[row]
    uv = project_optical(q, points)
    if not np.isfinite(uv).all():
        raise ValueError(f"Projection out of bounds on layer {row}")
    depth = (points - q[:3]) @ Rotation.from_rotvec(q[3:6]).as_matrix()[2]
    uvz = np.column_stack((uv, depth))
    gear = uvz[-len(V) - len(shell) : -len(V)].reshape(2, -1, 3)
    mask = raster.render(uvz[-len(V) :], gear)
    return draw_native_overlay(
        raw,
        mask,
        uv[: len(j)],
        uv[len(j) : len(j) + 12].reshape(2, 6, 2),
        uv[len(j) + 12 : len(j) + 12 + len(runner)].reshape(2, -1, 2),
        model["parents"],
        camera.pts[row],
        camera.time_base,
    )


def _ground_track(raw, camera, row, times, path, pose, state_id, duration):
    """Draw the horizontal mass path behind the skater in this exposure's view."""
    first = np.searchsorted(times, times[state_id] - duration)
    xyz = np.vstack((path[first:state_id+1], pose["com"][state_id]))
    xyz[:-1, 2] = 0.
    q = camera.c[row]
    depth = (xyz - q[:3]) @ Rotation.from_rotvec(q[3:6]).as_matrix()[2]
    # A low sideline camera can pan away from or pass the trail.
    bad = np.flatnonzero(depth[:-1] <= 0.)
    if len(bad):
        xyz = xyz[bad[-1]+1:]
    uv = project_optical(q, xyz)
    if len(uv) < 2 or not np.isfinite(uv).all():
        return raw, None
    uv = np.rint(np.clip(uv, -1.e5, 1.e5)).astype(np.int32)
    rgb = raw.copy()
    for color, width in [((18, 31, 22), 5), ((51, 235, 123), 2)]:
        cv2.polylines(rgb, [uv[:-1]], False, color, width, cv2.LINE_AA)
    return rgb, uv[-2:]


def _mass_caption(img, markers, frame, shot, note):
    """Native 1080p overlay, after the source timestamp. Size labels to the text."""
    if markers is not None:
        for color, width in [((13, 27, 36), 4), ((255, 255, 255), 2)]:
            cv2.drawMarker(img, tuple(markers[1]), color, cv2.MARKER_CROSS, 19, width, cv2.LINE_AA)
        for color, radius in [((13, 27, 36), 7), ((51, 235, 123), 5)]:
            cv2.circle(img, tuple(markers[0]), radius, color, -1, cv2.LINE_AA)
    x, y = 238, img.shape[0] - 58
    font = cv2.FONT_HERSHEY_SIMPLEX
    for label, color in [(f"F{frame}  /  {shot}", (142, 221, 238)), (note, (253, 188, 95))]:
        if not label:
            continue
        width = cv2.getTextSize(label, font, .78, 2)[0][0] + 24
        cv2.rectangle(img, (x, y), (x + width, y + 36), (18, 24, 29), -1)
        cv2.putText(img, label, (x+12, y+26), font, .78, color, 2, cv2.LINE_AA)
        x += width


def source_sequence(path, pts, time_base):
    """Stream native images, validating timestamps even after a seek."""
    import av
    from fractions import Fraction
    from rinkspace.frame_cache import iter_video_frames

    with av.open(str(path)) as source:
        stream = source.streams.video[0]
        if stream.time_base != Fraction(*map(int, time_base)):
            raise ValueError("Native video time base mismatch")
    pts = np.asarray(pts)
    if pts.ndim != 1 or pts.dtype.kind not in "iu" or not len(pts) or np.any(np.diff(pts) <= 0):
        raise ValueError("Expected ordered native integer PTS")
    frames = iter_video_frames(path, pts_filter=pts, pixel_format="bgr24")
    try:
        for expected in pts:
            tick, image = next(frames, (None, None))
            if tick != expected:
                raise ValueError(f"Missing source PTS {expected}, decoded {tick}")
            yield image
    finally:
        frames.close()


def motion_output_schedule(track):
    """Map one actual source image to each motion state, retaining gaps at cuts."""
    from fractions import Fraction
    from .exposure_body_fit import primary

    rows=primary(track)
    axis=track.motion_axis()
    if (len(rows)!=len(axis.time_ns) or not len(rows) or
        not np.array_equal(axis.row_to_state[rows],np.arange(len(rows)))):
        raise ValueError("No primary exposure for every motion state")
    if len(np.unique(track.frame[rows]))!=len(rows):
        raise ValueError("A mixed source image represents multiple state times")
    times=np.asarray(axis.time_ns)
    if times.dtype.kind not in "iu" or np.any(times[1:]<=times[:-1]):
        raise ValueError("Expected increasing motion times in integer nanoseconds")
    unit=Fraction(*map(int,track.time_base))*1_000_000_000
    ticks=[]
    for ns in times:
        value=(int(ns)-int(times[0]))/unit
        if value.denominator!=1:
            raise ValueError("Cannot express the motion clock on the native time base")
        ticks.append(int(value))
    return {int(track.frame[r]):i for i,r in enumerate(rows)}, ticks


def render(track, packet, vertices, frames, video, *, rate, detail=None, preview=None,
           trajectory=None, trail_s=2., notes=None, overlay_opacity=None, motion_pair=None):
    """Dissolve the rendered layers with the registered weights. No resampling."""
    cv2.setNumThreads(1)
    motion = ProgrammeMotion.from_exposures(track, packet)
    pose = motion(motion.times)
    if trajectory is not None:
        path = np.asarray(trajectory["smooth_com_m"], float)
        if (not np.array_equal(trajectory["time_s"], motion.times)
                or path.shape != pose["com"].shape or not np.isfinite(path).all() or trail_s <= 0):
            raise ValueError("Expected a finite path on the fitted motion clock")
        if not np.allclose(trajectory["com_m"], pose["com"], rtol=0., atol=1.e-6):
            raise ValueError("Mass track belongs to a different fit")
    with np.load(SMPLX_MODEL) as model:
        raster = MaterialRaster(
            model["f"],
            vertices.shape[1],
            packet["skate_mesh_faces"],
            packet["skate_mesh_parts"],
            packet["skate_mesh_local_m"].shape[1],
        )
    ids, first = np.unique(track.frame, return_index=True)
    stream = isinstance(frames, (str,Path))
    if not np.array_equal(ids, ids[0] + np.arange(len(ids))) or len(vertices) != len(motion.times):
        raise ValueError("Unmatched camera, source or body size")
    if not stream and len(frames) != len(ids):
        raise ValueError("Unmatched source frame count")
    pts = track.pts[first]
    index = motion.motion_axis.row_to_state
    first = np.r_[first, len(track.frame)]
    from contextlib import ExitStack

    with ExitStack() as stack:
        if stream:
            selected = np.ones(len(ids),bool) if preview is None else np.isin(ids, list(preview))
            images = source_sequence(frames, pts[selected], track.time_base)
            stack.callback(images.close)
            pending = next(images)
            size = pending.shape[1::-1]
        else:
            size = frames.shape[1:3][::-1]

        def writer(out, fps):
            return stack.enter_context(
                review_writer(
                    Path(out), size, time_base=tuple(map(int, track.time_base)), rate=fps
                )
            )

        normal = writer(video, rate)
        if motion_pair is not None:
            if preview is not None:
                raise ValueError("The motion pair requires the entire source range")
            marked_path, raw_path, motion_rate = motion_pair
            order, ticks = motion_output_schedule(track)
            if len({Path(p).resolve() for p in (video, marked_path, raw_path)}) != 3:
                raise ValueError("Each output needs its own path")
            marked_motion = writer(marked_path, motion_rate)
            raw_motion = writer(raw_path, motion_rate)
            queued, next_state = {}, 0
        if detail is not None:
            start, end, factor, marked, original = detail
            slow = writer(marked, rate / factor)
            clean = writer(original, rate / factor)
            zero = pts[np.searchsorted(ids, start)]
        for i, frame in enumerate(ids):
            if preview is not None and frame not in preview:
                continue
            if stream:
                bgr = next(images) if pending is None else pending
                pending = None
            else:
                bgr = frames[i]
            raw = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            seen = 0.0
            for row in range(first[i], first[i + 1]):
                source = raw
                if trajectory is not None:
                    source, markers = _ground_track(raw, track, row, motion.times, path, pose, index[row], trail_s)
                layer = frame_overlay(source, track, packet, row, index[row], pose, vertices, raster)
                if trajectory is not None:
                    note = (notes or {}).get(int(frame), "")
                    if not note and "lower_body_inferred" in trajectory and trajectory["lower_body_inferred"][index[row]]:
                        note = "LEGS INFERRED"
                    _mass_caption(layer, markers, frame, track.shot[row], note)
                w = track.weight[row]
                if seen == 0:
                    img = layer
                else:
                    img = cv2.addWeighted(img, seen / (seen + w), layer, w / (seen + w), 0.0)
                seen += w
            # A dissolve from an unsolved close-up can have only the wide
            # camera registered. Its contribution to the broadcast is then
            # independent of the normalized weights of the fitted layers.
            if overlay_opacity is not None and int(frame) in overlay_opacity:
                opacity = float(overlay_opacity[int(frame)])
                if not 0. <= opacity <= 1.:
                    raise ValueError("Invalid broadcast opacity")
                img = cv2.addWeighted(raw, 1.-opacity, img, opacity, 0.)
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            normal(pts[i] - pts[0], img)
            if motion_pair is not None and frame in order:
                # Camera offsets can reverse a few rows at a shot change.
                # Never interpolate or pair a rendered model with another exposure.
                queued[order[frame]] = (img, bgr)
                while next_state in queued:
                    marked_frame, clean_frame = queued.pop(next_state)
                    marked_motion(ticks[next_state], marked_frame)
                    raw_motion(ticks[next_state], clean_frame)
                    next_state += 1
                if len(queued)>64:
                    raise ValueError("Excessive motion-clock reordering")
            if detail is not None and start <= frame <= end:
                tick = int(pts[i] - zero) * factor
                slow(tick, img)
                clean(tick, bgr)
            if preview is not None:
                cv2.imwrite(str(Path(video).with_name(f"check_{frame}.jpg")), img)
            if i % 500 == 0:
                print("review", frame, flush=True)
        if motion_pair is not None and (queued or next_state != len(ticks)):
            raise RuntimeError("Incomplete motion-clock review")


def visible_rims(faces):
    """Indices for candidate mesh edges. Visibility still requires a depth test."""
    sides = np.stack([faces,faces[:,[1,2,0]]],-1).reshape(-1,2)
    keys = np.sort(sides,axis=1)
    indices = np.lexsort(keys.T)
    rows = keys[indices]
    adjacent = np.flatnonzero(np.all(rows[:-1]==rows[1:],axis=1))
    return rows[adjacent],indices[adjacent]//3,indices[adjacent+1]//3


def _rim_samples(projected,faces,edges,material,mask,offset,*,pitch=4):
    uv = projected[:,:2].astype(np.float32)
    h,w = mask.shape
    start,u,v = uv[faces].transpose(1,0,2)
    u,v = u-start,v-start
    signed = u[:,0]*v[:,1]-u[:,1]*v[:,0]
    ij,a,b = edges
    shadow = ((signed[a]>0)!=(signed[b]>0))
    cand = np.flatnonzero(shadow & (material[a]==material[b]) & (material[a]>0))
    ij = ij[cand]
    tag = material[a[cand]]
    orig = uv[ij[:,0]]
    direction = uv[ij[:,1]]-orig
    length = np.linalg.norm(direction,axis=1)
    # Keep short contours on the pick and thin web; long edges are sampled
    # several times but barely resolved ones do not receive a full vote.
    n = np.minimum(np.ceil(length/pitch),48).astype(int)*(length>.09)
    ix = np.repeat(np.arange(len(n)),n)
    f = (np.arange(len(ix))-(np.cumsum(n)-n)[ix]+.5)/n[ix]
    mid = orig[ix]+direction[ix]*f[:,None]
    normal = (direction[ix][:,[1,0]]*[1.,-1.])/length[ix,None]
    m = mid-offset
    sensor = ((m>3)&(m<[w-4,h-4])).all(1)
    k = np.flatnonzero(sensor)
    # Offset by a little over one pixel. The far side can be the other
    # shoe or the athlete, so require actual background there.
    x,y = (m[k]+normal[k]*1.37).astype(int).T
    r,s = (m[k]-normal[k]*1.37).astype(int).T
    plus,minus = mask[y,x],mask[s,r]
    label = tag[ix[k]]
    good = ((plus==0)&(minus==label))|((minus==0)&(plus==label))
    take = k[good]
    normals = normal[take]*np.where(plus[good,None]==0,1.,-1.)
    use = ix[take]
    return mid[take],normals,tag[use],ij[use],f[take],length[use]/n[use]


def _native_profiles(image,uv,normal,group,roi,sdf):
    """Read original colour steps perpendicular to visible material rims.

    All measured coordinates stay in the 1920x1080 sensor, with uncertainty
    and a finite search range. A weak or double edge must not act as a hard
    translation. Mask disagreement is used for visibility, not as a fabricated
    subpixel measurement. Return the raw gradients as well as fitted offsets.
    """
    # cv2 puts the first pixel centre at (0,0).
    t = np.arange(-19,20,dtype=np.float32)
    normal = normal.astype('f')
    p = uv.astype('f')
    grid = p[:,None]+normal[:,None]*t[:,None]
    tang = normal[:,[1,0]]*np.array([1.,-1.],np.float32)
    def sample(g):
        return cv2.remap(image,g,None,cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE).astype('f')
    line = sample(grid)
    plus = sample(grid+tang[:,None]*1.72)
    minus = sample(grid-tang[:,None]*1.72)
    avg = (.4*line+.3*plus+.3*minus)
    def ramp(x):
        return .5*(x[:,6:-2]-x[:,2:-6])+.3*(x[:,5:-3]-x[:,3:-5])+.2*(x[:,7:-1]-x[:,1:-7])
    block = ramp(avg)
    energy = np.sqrt(np.mean(block*block,2)+1.e-8)
    def length(x):
        return np.sqrt(np.mean(x*x,2)+1.e-8)
    coherence = (energy/(.34*length(ramp(line))+.33*length(ramp(plus))+
                        .33*length(ramp(minus))+1.)).clip(0.,1.)
    pos = t[4:-4]
    # SAM supplies a broad independent clothing/ice boundary; a skate
    # edge can extend beyond it, especially on the thin blade and posts.
    sc = sdf.shape[0]/roi[2]
    at = ((grid[:,4:-4]-roi[:2])*sc-.5).astype('f')
    phi = cv2.remap(sdf,at,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)/sc
    metal = (group==4)|(group==5)
    boot = (group==2)|(group==3)
    spread = np.where(metal,4.8,np.where(boot,7.3,9.))
    outer = np.clip(energy,0,108)*coherence*np.exp(-.5*(pos[None]/spread[:,None])**2)
    outside = np.abs(phi)
    outer *= .35+.65*np.exp(-.5*(outside/np.where(metal,10.,6.)[:,None])**2)
    outer *= np.where(metal[:,None] & (block.mean(2)<0),.31,1.)
    peak = (outer[:,1:-1]>=outer[:,:-2])&(outer[:,1:-1]>=outer[:,2:])
    indices = np.arange(len(p))
    k = (outer[:,1:-1]*np.where(peak,1.,.1)).argmax(1)+1
    nearby = k[:,None]+np.arange(-1,2)
    h,g,j = energy[indices[:,None],nearby].T
    frac = np.clip(.5*(j-h)/np.maximum(2*g-h-j,.01),-.5,.5)
    extent = pos[k]+frac
    score = outer[indices,k]
    other = (outer*(np.abs(k[:,None]-np.arange(len(pos)))>4)).max(1)
    quality = np.minimum(1.,g/53.) * np.clip((g-7.)/15.,0.,1.) * coherence[indices,k]**2
    quality *= np.minimum(1.,score/(other+1.))**2
    quality *= np.clip((score-.68*other)/(score+.1),0.,1.)
    quality *= np.where(metal,.78,1.)
    quality *= np.where((h<=g)&(j<=g),1.,.18)
    short = outside[indices,k]
    quality *= np.exp(-.5*(short/np.where(metal,15.,np.where(boot,10.,6.)))**2)
    return extent,quality,g,coherence[indices,k],short,avg


def filmed_outline(track,packet,skin,frames,masks,*,stride=1,parameter_sha256='',rows=None,keep_profiles=True):
    """Sample visible material and limb outlines at original sensor resolution.

    The current state supplies only occlusion, material identity, and a search
    normal. Retain the raw source profile, model location and weight separately.
    The coordinates are not independent validation of the initial pose.
    """
    from types import SimpleNamespace
    from .programme_anatomy import skin_assignment
    for key in ['camera_sha256','source_sha256']:
        if str(masks[key])!=str(packet[key]):
            raise ValueError('Contour input differs from source')
    motion = ProgrammeMotion.from_exposures(track,packet)
    axis = motion.motion_axis.row_to_state
    if rows is None:
        rows = masks['rows'][::stride]
    rows = np.asarray(rows,int)
    z = motion(motion.times)
    order = masks['row_index'][rows]
    for key in ('frame','pts','shot'):
        np.testing.assert_array_equal(getattr(track,key)[rows],masks[key][order])
    with np.load(SMPLX_MODEL) as model:
        body = model['f'].astype(int)
        joint = skin_assignment(SimpleNamespace(weights=model['weights']))
    parts = np.eye(22,dtype=np.int16)[joint[body]].sum(1).argmax(1)
    names = np.array(['joint%02d'%k if k in [1,2,4,5,15,16,17,18,19,20,21]
                      else 'body' for k in parts])
    n = len(joint)
    shoe = packet['skate_mesh_faces']
    nv = packet['skate_mesh_local_m'].shape[1]
    heel = np.isin(packet['skate_mesh_parts'],['steel_runner','toe_pick_head'])
    raster = MaterialRaster(body,n,shoe,packet['skate_mesh_parts'],nv,
                            frames.shape[1:3][::-1],body_regions=names)
    ids = np.array([raster.body_codes[k] if k!='body' else -1 for k in names])
    number = np.r_[ids,2+heel*2,3+heel*2]
    bone_of = np.zeros(256,int)
    for k,num in raster.body_codes.items():
        if k!='body':
            bone_of[num] = int(k[5:])
    bone_of[2:6] = [7,8,7,8]
    faces = np.vstack([body,n+shoe,n+nv+shoe])
    face_material = np.r_[np.zeros(len(body),int)-1,
                          np.tile(np.unique(packet['skate_mesh_parts'],return_inverse=True)[1],2)]
    edges = visible_rims(faces)
    cv2.setNumThreads(1)
    points = []
    scores = []
    evidence = []
    state = z['joints']
    rots = z['rotations']
    first = int(track.frame.min())
    first_time = len(frames)
    if int(track.frame.max())-first+1!=first_time:
        raise ValueError('Missing original frames')
    for l,row in enumerate(rows):
        i = int(axis[row])
        J,R = state[i],rots[i]
        q = track.c[row]
        gear = J[7:9,None]+exposed_boot_vertices(packet,i)@R[7:9].transpose(0,2,1)
        xyz = np.vstack([skin[i],gear.reshape(-1,3)])
        uv = project_optical(q,xyz)
        depth = (xyz-q[:3])@Rotation.from_rotvec(q[3:6]).as_matrix()[2]
        proj = np.c_[uv,depth]
        x,y = np.maximum(np.floor(uv.min(0)-9).astype(int),0)
        u,v = np.minimum(np.ceil(uv.max(0)+9).astype(int),frames.shape[1:3][::-1])
        if x>=u-5 or y>=v-5:
            continue
        material = raster.render(proj[:n],proj[n:].reshape(2,nv,3),bounds=(x,y,u,v))
        mid,norm,lab,edge,frac,width = _rim_samples(proj,faces,edges,number,material,[x,y])
        if not len(mid):
            continue
        src = masks['roi'][order[l]]
        seg = np.unpackbits(masks['mask_bits'][order[l]],axis=-1).astype(np.uint8)
        field = cv2.distanceTransform(1-seg,cv2.DIST_L2,5)-cv2.distanceTransform(seg,cv2.DIST_L2,5)
        raw = frames[track.frame[row]-first]
        step,quality,contrast,agree,dist,pixels = _native_profiles(raw,mid,norm,lab,src,field)
        # Keep a roughly uniform sampling on the true rim including the special
        # runner and tooth, where the triangulation is orders of magnitude finer.
        bins = np.c_[lab,np.floor(mid/3.),np.floor((norm+.001)*1.4)].astype(np.int32)
        priority = np.argsort(-(quality+.03)*np.minimum(width,2.5))
        _,ih = np.unique(bins[priority],axis=0,return_index=True)
        sel = priority[ih]
        # An optical mixture has one source profile; weight each layer only
        # once. Unused candidates are retained with their measured responses.
        j = bone_of[lab[sel]]
        e0,e1 = edge[sel].T
        r = frac[sel]
        r = r*depth[e0]/((1-r)*depth[e1]+r*depth[e0])
        pos = xyz[e0]+r[:,None]*(xyz[e1]-xyz[e0])
        local = np.einsum('ni,nij->nj',pos-J[j],R[j])
        rot = R[j]
        ref = mid[sel]
        observed = ref+step[sel,None]*norm[sel]
        # Use the nearest material if the two adjacent triangles straddle a seam.
        material_key = np.zeros(len(sel),int)-1
        for k in [0,1]:
            ok = (j==7+k)
            if ok.any():
                ix = e0[ok]-n-k*nv
                lookup = np.zeros(nv,int)-1
                lookup[shoe] = face_material[len(body):len(body)+len(shoe),None]
                material_key[ok] = lookup[ix]
        points.append(np.c_[np.full(len(sel),row),j,lab[sel],e0,e1,material_key].astype('i'))
        scores.append(np.c_[local,ref,observed,norm[sel],width[sel],quality[sel],
                      contrast[sel],agree[sel],dist[sel],step[sel],r].astype('f'))
        if keep_profiles:
            evidence.append(np.clip(pixels[sel]+.5,0,255).astype(np.uint8))
        if l%400==399:
            print('profile scan',l+1,len(rows),int(track.frame[row]),flush=True)
    i,j,group,f0,f1,material = np.vstack(points).T
    data = np.vstack(scores)
    return dict(row=i,joint=j,group=group,v0=f0,v1=f1,material=material,
                material_name=np.unique(packet['skate_mesh_parts']),
                frame=track.frame[i],pts=track.pts[i],shot=track.shot[i],row_selection=rows,
                state=axis[i],motion_ns=packet['motion_state_ns'][axis[i]],
                local_m=data[:,:3],predicted=data[:,3:5],uv=data[:,5:7],
                normal=data[:,7:9],length_px=data[:,9],quality=data[:,10],
                contrast=data[:,11],tangential_agreement=data[:,12],mask_delta=data[:,13],
                offset_px=data[:,14],fraction=data[:,15],
                bgr=np.concatenate(evidence) if evidence else np.empty((0,39,3),np.uint8),
                parameter_sha256=parameter_sha256,assembly_sha256=packet['assembly_sha256'],
                source_sha256=packet['source_sha256'],camera_sha256=packet['camera_sha256'])



def evaluate_silhouettes(track, packet, skin, masks, *, stride=1):
    """Rasterise all posed vertices in the analysed mask's own pixel centres.

    Use the same cached masks for shape trials, including occlusion by the
    free boot. Record both directed rim distances. Clipped image boundaries
    and the border of the measurement crop do not constrain out-of-view skin.
    Distances are in native image pixels and inherit the mask resolution.
    """
    for k in ['source_sha256','camera_sha256']:
        if str(masks[k])!=str(packet[k]):
            raise ValueError('Silhouette source mismatch')
    motion = ProgrammeMotion.from_exposures(track,packet)
    axis = motion.motion_axis.row_to_state
    if len(skin)!=len(motion.times) or stride<1:
        raise ValueError('Invalid pose count or stride')
    state = motion(motion.times)
    rows = masks['rows'][::stride]
    index = masks['row_index'][rows]
    for field in ['pts','frame','shot']:
        np.testing.assert_array_equal(masks[field][index],getattr(track,field)[rows])
    with np.load(SMPLX_MODEL) as body:
        triangles = body['f']
        owners = body['weights'][triangles].sum(1).argmax(1)
        names = np.select([np.isin(owners,[1,2]),np.isin(owners,[4,5]),np.isin(owners,[16,17]),
                           np.isin(owners,[18,19]),np.isin(owners,[20,21])|(owners>=25),
                           np.isin(owners,[12,15,22,23,24])],
                          ['thigh','shin','arm','forearm','hand','head'],default='body')
    size = masks['mask_bits'].shape[1]
    nv = packet['skate_mesh_local_m'].shape[1]
    n = skin.shape[1]
    rr = MaterialRaster(triangles,n,packet['skate_mesh_faces'],packet['skate_mesh_parts'],
                        nv,(size,size),body_regions=names)
    labels = ['subject','body','L_boot','R_boot','L_steel','R_steel']
    labels.extend(sorted((k for k in rr.body_codes if k!='body'), key=rr.body_codes.get))
    def rim(z):
        return z-cv2.erode(z,np.ones((3,3),np.uint8))
    cv2.setNumThreads(1)
    result = []
    strips = []
    for row,i in zip(rows,index):
        g = axis[row]
        q = track.c[row]
        roi = masks['roi'][i]
        scale = roi[2]/size
        raw = np.unpackbits(masks['mask_bits'][i],axis=-1)
        gear = state['joints'][g,7:9,None]+exposed_boot_vertices(packet,g) @ state['rotations'][g,7:9].transpose(0,2,1)
        xyz = np.vstack([skin[g],gear.reshape(-1,3)])
        uv = (project_optical(q,xyz)-roi[:2])/scale-.5
        depth = (xyz-q[:3])@Rotation.from_rotvec(q[3:6]).as_matrix()[2]
        proj = np.c_[uv,depth]
        material = rr.render(proj[:n],proj[n:].reshape(2,nv,3))
        y,x = [(np.arange(size)+.5)*scale+o for o in roi[[1,0]]]
        valid = ((x>4)&(x<1916))[None,:] & ((y>4)&(y<1076))[:,None]
        valid[[0,-1]]=False
        valid[:,[0,-1]]=False
        hit = ((material>0)&valid).astype('uint8')
        seg = (raw&valid).astype('uint8')
        border = cv2.erode(valid.astype('uint8'),np.ones((3,3),np.uint8)).astype(bool)
        hb = (rim(hit)>0)&border
        sb = (rim(seg)>0)&border
        d = cv2.distanceTransform((~sb).astype('uint8'),cv2.DIST_L2,5)*scale
        rev = cv2.distanceTransform((~hb).astype('uint8'),cv2.DIST_L2,5)*scale
        def distance(values):
            if not len(values):
                return [np.nan]*3
            return [np.mean(np.minimum(values,48.)),np.median(values),np.percentile(values,95)]
        strips.append([np.bincount(material[hb],weights=w,minlength=len(labels))[:len(labels)]
                       for w in [None,np.minimum(d[hb],48.),np.minimum(d[hb],48.)*(1.-2.*seg[hb])]])
        result.append([(hit&seg).sum()/max(1,(hit|seg).sum()),scale,*distance(d[hb]),*distance(rev[sb])])
    return dict(row=rows,frame=track.frame[rows],pts=track.pts[rows],shot=track.shot[rows],
                motion_state=axis[rows],quality=masks['quality'][index],summary=np.array(result),
                parts=np.array(labels),part_count_abs_signed=np.array(strips),
                fields=np.array(['iou','pixel_pitch','pred_mean','pred_median','pred_p95',
                                 'source_mean','source_median','source_p95']))

