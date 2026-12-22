"""Compare the two frozen Okada models against the same native footwear marks."""
import argparse
from collections import defaultdict
from pathlib import Path
import json
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

from calibration.program_tracking.body_tracking.body_review_overlay import MaterialRaster
from calibration.program_tracking.body_tracking.footwear_binding import transform
from calibration.program_tracking.body_tracking.skate_physics import fk_state
from rinkspace.io import sha256
from rinkspace.viewer3d.source import SourceVideo
from joint_evidence import DATA, PROGRAM, WORK
from motion_overlay import mesh_nodes
from query_single_motion import ProgrammeMotion
from whole_camera_overlay import row_project


# One class per native three-exposure card, read directly on the source photos.
VIEWS = {
    'witness': ('oblique', 'oblique', 'occluded', 'oblique', 'end_on',
                'broadside', 'broadside', 'broadside', 'broadside'),
    'sealed': ('oblique', 'broadside', 'end_on', 'occluded', 'oblique',
               'oblique', 'oblique', 'oblique', 'broadside'),
    'confirm': ('broadside', 'broadside', 'oblique', 'occluded', 'end_on',
                'broadside', 'oblique', 'end_on', 'broadside'),
}
STRUCTURE_END = {87.20, 89.60}
STRUCTURE_OBLIQUE = {76.80, 80.40, 84.02, 86.22, 86.80, 89.20, 89.80, 90.40,
                     91.20, 92.00}
FEATURES = ('boot_outline', 'boot_sole', 'runner_lower_edge', 'toe_pick',
            'front_stanchion', 'rear_stanchion')
PARTS = (('boot_outline', ('upper', 'heel_block')),
         ('runner_lower_edge', ('steel_runner',)),
         ('toe_pick', ('toe_pick_head',)),
         ('rear_stanchion', ('rear_post',)),
         ('front_stanchion', ('front_post', 'front_nose_post')),
         ('boot_sole', ('outsole',)))
V1_SCOPE = PROGRAM / 'source_refit_v1/unchanged_scope.json'
RUNNER = WORK / 'runner_redo'
PROJ_DIR = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def source_rows(evidence, data, fresh=None):
    paths = []
    rows = []

    def add(pts, foot, feature, uv, view, role, file, **fields):
        rows.append(dict(pts=int(pts), foot=int(foot), feature=feature, uv=uv, view=view,
                         role=role, ledger=str(file), **fields))

    for role, stem in [('witness', 'visible_programme_witness'), ('sealed', 'visible_parts_sealed'),
                       ('confirm', 'visible_motion_confirm')]:
        path = data / (stem + '_readings.json')
        paths.append(path)
        for item in read(path)['rows']:
            feature = dict(steel='runner_lower_edge', sole='boot_sole', tip='toe_pick',
                           unresolved='runner_lower_edge')[item['kind']]
            window = int(item['id'].split('-')[0]) - 1
            add(item['pts'], item['foot'], feature, item['source_uv'], VIEWS[role][window],
                'historical_manual_witness' if role == 'witness' else 'development_review', path,
                status='unknown' if item['kind'] == 'unresolved' else 'observed',
                box=item['box'], source_id=role+'_'+item['id'], closed=False,
                description='Only the independently read visible part; no hidden ends.')

    geometry = PROJ_DIR / 'spin_source_skate_structures_1106.json'
    paths.append(geometry)
    fit = {(r['pts'], r['foot'], r['structure_feature'])
           for r in evidence['full_source_skate_structures']['rows']
           if r['role'] == 'fit' and r['optimization_enabled']}
    for item in read(geometry)['frames']:
        key = item['source_seconds']
        shell = item['features']['boot_outline']
        view = ('occluded' if shell['status'] == 'occluded' or (key == 89.60 and item['foot'] == 0)
                else 'end_on' if key in STRUCTURE_END else 'oblique' if key in STRUCTURE_OBLIQUE
                else 'broadside')
        width = float(np.ptp(np.asarray(shell['points_uv'])[:, 0])) if shell['closed'] else None
        for feature in FEATURES:
            if feature not in item['features']:
                continue
            f = item['features'][feature]
            add(item['pts'], item['foot'], feature, f.get('points_uv') or [], view,
                'admitted_fit_material' if (item['pts'], item['foot'], feature) in fit else 'development_review',
                geometry, status=f['status'], box=item['native_bounds_xyxy'], closed=f['closed'],
                width=width, uncertainty_px=f['pixel_uncertainty_radius_px'],
                description=f['description_zh'], source_id='structure')
    path = PROJ_DIR / 'body_leg_order.json'
    paths.append(path)
    crossing = PROJ_DIR / 'body_crossing_source_1202.json'
    for passage in read(path)['filmed_passages'][int(crossing.is_file()):]:
        for item in passage['fragments']:
            for side, name in enumerate(('left', 'right')):
                fit_role = item['role'] == 'fit'
                add(item['pts'], side, 'runner_lower_edge', item[name] or [], 'occluded',
                    'admitted_fit_material' if fit_role else 'retained_local_check', path,
                    status='observed' if item[name] else 'unknown', closed=False,
                    uncertainty_px=passage['reading_radius_px'], description=passage['leg_observations']
                    if 'leg_observations' in passage else passage['observation'], source_id='named_crossing')

    if crossing.is_file():
        paths.append(crossing)
        for item in read(crossing)['visible_runner_fragments']:
            for foot, key in enumerate(('left','right')):
                visible=item[key] or []
                add(round(item['seconds']*12800), foot, 'runner_lower_edge', visible, 'occluded',
                    'relabeled_historical_crossing' if item['seconds'] < 102.92 else 'post_release_manual_witness',
                    crossing, status='observed' if visible else 'unknown', closed=False,
                    uncertainty_px=item['uncertainty_px'], source_id='source_verified_crossing',
                    description='Side follows the user-confirmed continuous anatomical track.')

    if fresh is not None:
        paths.append(fresh)
        for item in read(fresh)['rows']:
            fields = {k: v for k, v in item.items() if k not in ('pts','foot','feature','uv','view','role')}
            add(item['pts'], item['foot'], item['feature'], item['uv'], item['view'],
                'post_release_manual_witness', fresh, **fields)
    return rows, paths


def part_number(part, foot):
    for k, (_, names) in enumerate(PARTS):
        if part in names:
            return 2 + 2*k + foot
    return 14 + foot


class ShoeRaster(MaterialRaster):
    """Draw the same depth faces with separate labels for the actual components."""

    def __init__(self, body_faces, body_count, faces, parts, shoe_count):
        super().__init__(body_faces, body_count, faces, parts, shoe_count)
        labels = [(1, body_faces)]
        for foot in range(2):
            groups = np.array([part_number(part, foot) for part in parts])
            offset = body_count + foot * shoe_count
            labels.extend((code, faces[groups == code] + offset) for code in np.unique(groups))
        self.draw_ranges = []
        first = 0
        for code, g in labels:
            self.draw_ranges.append((int(code), first, g.size))
            first += g.size
        indices = np.concatenate([g.ravel() for _, g in labels]).astype('i4')
        with self.ctx:
            self.vao.release()
            self.vao = self.ctx.vertex_array(self.program, [(self.buffer, '3f', 'vertex')],
                                             self.ctx.buffer(indices.tobytes()))


def project(motion, frames):
    ref, cam = motion.ref, motion.camera
    body, body_faces, shoes, nlower, face_sets = mesh_nodes(ref, cam, frames)
    packet = ref.binding.packet()
    times = (ref.times[frames, None] + cam.readout_times(frames)[:, None] *
             np.linspace(-.5, .5, 5)).ravel()
    state = fk_state(ref, ref.at(times), np.zeros((len(times), 69)))
    edges = packet['edges']
    rail = transform(state['R'], state['O'], edges.reshape(-1, 3)).reshape(
        len(frames), 5, 2, *edges.shape)
    parts = np.r_[packet['template']['face_parts'], ['upper']*len(face_sets[1])]
    faces = np.r_[face_sets[0], face_sets[1]+nlower]
    return body, shoes, rail, body_faces, faces, parts


def paths_for(mask, feature, foot, runner):
    labels = dict(zip((key for key, _ in PARTS), range(2, 14, 2)))
    code = labels[feature] + foot
    use = mask == code
    if feature == 'runner_lower_edge':
        # A projected lower edge hidden by another material does not enter the score.
        visible = cv2.dilate(use.astype('u1'), np.ones((3, 3), 'u1')).astype(bool)
        line = runner[foot]
        xy = np.rint(line).astype(int)
        inside = np.all((xy >= 0) & (xy < np.array(mask.shape[::-1])), axis=-1)
        xy = xy.clip(0, np.array(mask.shape[::-1])-1)
        kept = inside & visible[xy[..., 1], xy[..., 0]]
        pair = kept[:, :-1] & kept[:, 1:]
        return np.stack([line[:, :-1], line[:, 1:]], axis=2)[pair]
    if feature == 'boot_outline':
        use |= mask == 12 + foot
    points, _ = cv2.findContours(use.astype('u1'), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return np.concatenate([np.stack((q[:, 0], np.roll(q[:, 0], -1, axis=0)), axis=1)
                           for q in points]) if points else np.empty((0, 2, 2))


def native_samples(points, closed):
    """Uniform arc-length samples keep long lines from depending on click density."""
    if len(points) < 2:
        return points
    if closed:
        points = np.vstack((points, points[0]))
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=-1))]
    t = np.linspace(0, length[-1], max(2, int(length[-1]/2) + 1))
    return np.stack([np.interp(t, length, channel) for channel in points.T], axis=1)


def distances(points, segments):
    if not len(segments):
        return None, None
    a = segments[:, 0]
    span = segments[:, 1] - a
    vectors = points[:, None] - a
    frac = (vectors * span).sum(-1) / np.maximum((span**2).sum(-1), 1.e-12)
    delta = a + np.clip(frac, 0, 1)[..., None]*span - points[:, None]
    distance = np.linalg.norm(delta, axis=-1)
    match = distance.argmin(1)
    return distance[np.arange(len(points)), match], delta[np.arange(len(points)), match, 1]


def score(row, mask, runner):
    points = native_samples(np.asarray(row['uv'], float), row['closed'])
    if not len(points) or row['status'] == 'unknown':
        return dict(scored=False, missing_model=False)
    paths = paths_for(mask, row['feature'], row['foot'], runner)
    d, dy = distances(points, paths)
    if d is None:
        return dict(scored=False, missing_model=True)
    return dict(scored=True, missing_model=False, arc_p50_px=float(np.median(d)),
                arc_p95_px=float(np.percentile(d,95)), nearest_dy_px=float(np.median(dy)))


def summarize(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row['role'], row['view'], row['feature'], row['status'])].append(row)
    out = []

    def stats(values):
        return dict(n=len(values), p50_p90_p95_max=np.percentile(values,[50,90,95,100]).round(3).tolist()
                    if len(values) else None)

    for (role, view, feature, status), group in sorted(grouped.items()):
        pair = [r for r in group if r['original']['scored'] and r['v1']['scored']]
        rec = dict(role=role, view=view, feature=feature, source_status=status, rows=len(group),
                   exposures=len({r['pts'] for r in group}), paired=len(pair),
                   source_points_missing=sum(not len(r['uv']) for r in group))
        for version in ('original','v1'):
            rec[version] = dict(
                model_feature_missing=sum(r[version]['missing_model'] for r in group),
                arc_p50_px=stats([r[version]['arc_p50_px'] for r in pair]),
                arc_p95_px=stats([r[version]['arc_p95_px'] for r in pair]),
                arc_p50_source_width=stats([r[version]['arc_p50_px']/r['width'] for r in pair if r['width']]),
                arc_p95_source_width=stats([r[version]['arc_p95_px']/r['width'] for r in pair if r['width']]))
        out.append(rec)
    return out


def visual_frame(mask, frame):
    marked = frame.copy()
    for code, color in ((1, (69,140,114)),(2,(255,164,37)),(3,(68,162,255)),
                        (4,(230,47,126)),(5,(230,47,126)),(6,(219,90,244)),
                        (7,(219,90,244)),(8,(240,190,68)),(9,(240,190,68)),
                        (10,(141,211,255)),(11,(141,211,255)),(12,(255,164,37)),
                        (13,(68,162,255))):
        c, _ = cv2.findContours(np.uint8(mask == code), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(marked, c, -1, color, 1, cv2.LINE_AA)
    return marked


def comparison_card(reader, masks, rows, out):
    unique = {}
    for row in rows:
        unique.setdefault((row['pts'], row['foot']), []).append(row)
    w, h = 240, 145
    board = Image.new('RGB', (w*4, h*len(unique)), (20,30,35))
    label = ImageDraw.Draw(board)
    for i, ((pts, foot), annotations) in enumerate(unique.items()):
        raw = reader.read(pts)
        clicked = raw.copy()
        all_uv = []
        for row in annotations:
            points = np.asarray(row['uv'],float)
            if len(points):
                all_uv.extend(points)
                pen = (10,240,233) if row['feature'] == 'runner_lower_edge' else (211,228,62)
                cv2.polylines(clicked,[points.round().astype('i4')],row['closed'],pen,1,cv2.LINE_AA)
        if all_uv:
            lo, hi = np.min(all_uv, axis=0),np.max(all_uv, axis=0)
            box = np.r_[lo-[36,66], hi+[36,34]].astype(int)
        else:
            box = annotations[0]['box']
        images = [raw, clicked, *(visual_frame(mask, raw) for mask in masks[pts])]
        for column, (name, rgb) in enumerate(zip(['source','source marks','1130','V1'],images)):
            im=Image.fromarray(rgb).crop(tuple(box))
            im.thumbnail((w-4,h-21),Image.Resampling.LANCZOS)
            board.paste(im,(column*w+(w-im.width)//2,i*h+19))
            label.text((column*w+3,i*h+2),f'{pts/12800:.3f} {("L","R")[foot]} {name}',fill='white')
    board.save(out,quality=92)


def main(output, fresh=None):
    output.mkdir(exist_ok=True)
    scope = read(V1_SCOPE)
    old = WORK/'whole_anatomy_1122/glide_guarded_1130'
    v1 = PROGRAM/'source_refit_v1/player'
    for folder, expected in ((old, scope['parent_sha256']), (v1,scope['parameter_sha256'])):
        if sha256(folder/'candidate.npz') != expected:
            raise ValueError('Saved trajectory identity changed')
    one, two = ProgrammeMotion(old), ProgrammeMotion(v1)
    np.testing.assert_array_equal(one.pts,two.pts)
    if one.camera_info['state_sha256'] != two.camera_info['state_sha256']:
        raise ValueError('Cameras differ between source reads')
    rows, inputs = source_rows(read(old/'source.json'), RUNNER, fresh)
    calibrations = RUNNER/'original_boot_envelopes.npz'
    with np.load(calibrations) as archive:
        np.testing.assert_array_equal(one.pts, archive['pts'])
        contour, usable = archive['contour'],archive['usable_points']
    groups = defaultdict(list)
    for row in rows:
        ix = int(np.searchsorted(one.pts,row['pts']))
        if one.pts[ix] != row['pts']:
            raise ValueError('Non-native annotation')
        groups[ix].append(row)
        if row.get('width'):
            row['width_basis'] = 'direct_native_hand_traced_boot_outline_horizontal_span'
        elif row['view'] != 'occluded':
            pix = contour[ix,row['foot'],usable[ix,row['foot']]]
            width = float(np.ptp(pix[:,0])) if len(pix) >= 12 else 0.
            row['width'] = width if width >= 6 else None
            row['width_basis'] = 'available source-only boot envelope x span' if row['width'] else None
        else:
            row['width'] = None
            row['width_basis'] = None

    sys.path.append(str(DATA/'runtime_tools/results3d/Lib/site-packages'))
    cv2.setNumThreads(1)
    picks = {round(t*12800) for t in (27.14, 57.44, 65.76, 81.62, 85.22, 85.56,
                                    86.66, 87.20, 89.60, 102.78, 105.78, 116.82,
                                    139.54, 141.74, 164.10)}
    example_masks = {}
    ids = sorted(groups)
    raster = None
    for chunk in range(0,len(ids),8):
        selection = np.asarray(ids[chunk:chunk+8])
        for name, motion in [('original',one),('v1',two)]:
            b,s,rail,bfaces,faces,parts = project(motion,selection)
            signature = (bfaces,faces,parts)
            if raster is None:
                raster = ShoeRaster(bfaces,b.shape[2],faces,parts,s.shape[3])
                locked = signature
            else:
                for a,a2 in zip(locked,signature):
                    np.testing.assert_array_equal(a,a2)
            for j,index in enumerate(selection):
                nodes = np.concatenate((b[j],s[j].reshape(5,-1,3),rail[j].reshape(5,-1,3)),axis=1)
                xy, _ = row_project(motion.camera,index,nodes)
                bw=b.shape[2]
                sw=2*s.shape[3]
                im=raster.render(xy[:bw],xy[bw:bw+sw])
                runners=xy[bw+sw:,:2].reshape(rail.shape[2:-1]+(2,))
                pts=int(motion.pts[index])
                if pts in picks:
                    example_masks.setdefault(pts,[]).append(im.copy())
                for row in groups[index]:
                    row[name]=score(row,im,runners)
        print('source rows',min(chunk+len(selection),len(ids)),len(ids),flush=True)
    raster.ctx.release()
    examples = [r for r in rows if r['pts'] in example_masks and
                (r['status']=='observed' or r['view']=='occluded')]
    source = Path(read(RUNNER/'image_method.json')['source'])
    vid = SourceVideo(source,(1,12800))
    split = sorted(example_masks)
    for i in range(0,len(split),6):
        focus = set(split[i:i+6])
        comparison_card(vid,example_masks,[r for r in examples if r['pts'] in focus],
                        output/f'comparison_{i//6+1}.jpg')
    vid.close()
    summary=summarize(rows)
    coverage={view:len({(r['pts'],r['foot']) for r in rows if r['view']==view}) for view in
              ('broadside','oblique','end_on','occluded')}
    info=dict(source=str(source),source_sha256=sha256(source),time_base=[1,12800],
              camera_sha256=one.camera_info['state_sha256'],model_sha256=[scope['parent_sha256'],scope['parameter_sha256']],
              materials='Direct source marks by PTS and anatomical foot. Depth-tested true meshes; lower steel uses projected actual edges, no line inferred through occlusion. Source-pixel point distances use uniform arc length. Two levels of percentiles: within each marked feature first, across paired marked exposure/feet second.',
              source_width='Horizontal apparent span in native source pixels of direct boot outline or source-only envelope. Unknown or partly visible boot width stays missing.',
              independence='Post-release manual marks are independent of the frozen models as markings. Source pixels may have appeared in automatic fit stages. Historical manual witness froze after its listed development algorithm, then appears in historical model review. Fit admission is exact structure ledger or local reported fit. No claim of fully held-out images for these two programme models.',
              scope='Edited regions verified by unchanged_scope.json. View classes read on the original exposure cards, independent of either rendered pose. Missing source and projected material counted separately.',
              inputs={str(p):sha256(p) for p in [*inputs,calibrations,V1_SCOPE]},coverage=coverage,
              exposures=len(ids),source_exposure_feet=len({(r['pts'],r['foot']) for r in rows}),
              grouped=summary)
    (output/'benchmark.json').write_text(json.dumps(info,indent=2,ensure_ascii=False,allow_nan=False)+'\n','utf8')
    # JSON Lines keeps each source record and its two measured results independently auditable.
    with (output/'per_feature.jsonl').open('w',encoding='utf8') as log:
        for row in rows:
            log.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--fresh',type=Path)
    a=p.parse_args()
    main(a.output,a.fresh)
