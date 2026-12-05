"""Read-only paired original-pixel evaluation of two complete ProgrammeMotion NPZs.

Run as a module with --help. The evidence manifest owns all programme-specific
paths, window, landmark proxies and input identities. No exporter or fit is run.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from fractions import Fraction
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


class FilmClock:
    def __init__(self, pts, time_base, shots):
        self.pts = np.asarray(pts)
        self.shots = np.asarray(shots)
        tb = np.asarray(time_base)
        if (tb.shape != (2,) or tb.dtype.kind not in 'iu' or np.any(tb <= 0) or
                self.pts.ndim != 1 or len(self.pts) < 2 or self.pts.dtype.kind not in 'iu' or
                np.any(self.pts[1:] <= self.pts[:-1]) or self.shots.shape != self.pts.shape):
            raise ValueError('Invalid registered source clock')
        self.time_base = tb.tolist()
        self.tick = Fraction(*self.time_base)

    def index(self, pt, shot=None):
        if not isinstance(pt, (int, np.integer)) or isinstance(pt, bool):
            raise ValueError(f'Not an integer source PTS: {pt!r}')
        i = int(np.searchsorted(self.pts, pt))
        if i == len(self.pts) or self.pts[i] != pt or (shot is not None and self.shots[i] != shot):
            raise ValueError(f'No such source exposure/shot: {pt}, {shot}')
        return i

    def seconds(self, pt):
        return float(int(pt) * self.tick)

    def window(self, start, stop):
        ticks = [Fraction(str(s)) / self.tick for s in (start, stop)]
        if any(t.denominator != 1 for t in ticks) or ticks[0] > ticks[1]:
            raise ValueError('Window boundaries must be ordered exact source exposures')
        a, b = map(int, ticks)
        self.index(a)
        self.index(b)
        return a, b


    def transition(self, start, end):
        a, b = self.index(start), self.index(end)
        if b != a + 1 or self.shots[a] != self.shots[b]:
            raise ValueError(f'Not adjacent exposures in one shot: {start} -> {end}')
        return a, b


def bind_packet(packet, clock, source_sha, camera_sha):
    for key, expect in [('source_sha256', source_sha), ('camera_sha256', camera_sha)]:
        if str(packet[key]) != expect:
            raise ValueError(f'Motion has a different {key}')
    for key, expect in [('time_base', clock.time_base), ('pts', clock.pts)]:
        arr = np.asarray(packet[key])
        if arr.dtype.kind not in 'iu' or not np.array_equal(arr, expect):
            raise ValueError(f'Motion has a different native {key}')


def measure(row, projections):
    """One record per physical source mark, even when the A/B assignments differ."""
    from .programme_world_review import segment_error
    op = row['op']
    source = np.asarray(row['source'], dtype=float)
    keys = row['keys']
    pred = np.asarray([projections[row['pts']][key] for key in keys], dtype=float)
    if not np.isfinite(pred).all() or not np.isfinite(source).all():
        raise ValueError(f'Nonfinite source or projection: {row}')
    if op == 'unordered':
        if source.ndim != 2 or source.shape[1] != 2 or not 1 <= len(source) <= len(pred):
            raise ValueError('More source marks than model locations, or malformed marks')
        dist = np.linalg.norm(source[:, None] - pred, axis=2)
        ii, jj = linear_sum_assignment(dist)
        return [dict(key=keys[j], predicted=pred[j].tolist(), error_px=float(dist[i, j]))
                for i, j in zip(ii, jj)]
    if len(keys) != 1:
        raise ValueError('Named observation needs one landmark')
    q = pred[0]
    if op == 'rail':
        if source.ndim != 2 or not len(source) or source.shape[1] != 2 or q.shape != (3, 2):
            raise ValueError('Invalid steel fragment or projected rail')
        error = segment_error(q, source)
    elif op in ('point', 'flow') and source.shape == q.shape == (2,):
        if op == 'flow':
            q = np.asarray(projections[row['end_pts']][keys[0]]) - q
        error = np.linalg.norm(q - source)
    else:
        raise ValueError(f'Invalid operation or pixel shape: {op}')
    if not np.isfinite(error):
        raise ValueError('Nonfinite paired residual')
    return [dict(key=keys[0], predicted=q.tolist(), error_px=float(error))]


SIDES = ('left', 'right')
FLOW_FIELDS = ('pelvis', 'left_knee', 'head', 'right_boot', 'left_steel')


def read_marks(kind, doc, clock):
    """Adapt legacy source read formats; retain original row, role, side and shot."""
    marks, samples = [], []
    tables = {'cut': ('steel', 'body'), 'source_checks': ('samples',), 'cut_detail': ('rows',),
              'flow': ('rows',), 'layback': ('rows',), 'jump_steel': ('rows',), 'action_checks': ('rows',)}
    if kind not in tables:
        raise ValueError(f'Unsupported source read format: {kind}')
    if kind == 'cut':
        k = clock.index(doc['cut_pts'])
        if not k or list(clock.shots[k-1:k+1]) != doc['shots'] or clock.shots[k-1] == clock.shots[k]:
            raise ValueError('Declared cut is not the registered shot change')
    for table in tables[kind]:
        for n, r in enumerate(doc[table]):
            pt = r['pts']
            expected_shot = r.get('shot')
            if kind == 'cut' and table == 'steel':
                expected_shot = dict(zip(('pre','post'), doc['shots']))[expected_shot]
            i = clock.index(pt, expected_shot)
            shot = str(clock.shots[i])
            for key in ('source_s', 'time'):
                if key in r and abs(r[key] - clock.seconds(pt)) > 1.e-8:
                    raise ValueError(f'Seconds disagree with source PTS {pt}')
            role = r.get('role', 'source_check' if kind in ('source_checks','action_checks') else None)
            if not role:
                raise ValueError(f'Missing source role: {kind} {pt}')

            def add(landmark, op, keys, xy, **extra):
                marks.append(dict(dataset=kind, source_row=f'{table}/{n}', landmark=landmark,
                                  role=role, pts=pt, shot=shot, op=op, keys=keys, source=xy, **extra))

            if kind == 'source_checks':
                sample: dict = dict(shot=shot, pts=pt)
                for field, part in [('boot_centres','boot_mean_uv'), ('wrists','wrist')]:
                    points = r[field]
                    sample[field] = len(points)
                    if field == 'boot_centres' and 'feet' in r:
                        if len(r['feet']) != len(points) or len(set(r['feet'])) != len(points):
                            raise ValueError('Invalid named foot mapping')
                        for foot, xy in zip(r['feet'], points):
                            if foot not in SIDES: raise ValueError(f'Unknown foot: {foot}')
                            add(field, 'point', [foot+'_'+part], xy, side=foot)
                    elif points:
                        add(field, 'unordered', [s+'_'+part for s in SIDES], points)
                samples.append(sample)
            elif kind == 'jump_steel' or (kind == 'cut' and table == 'steel'):
                if type(r['side']) is not int or r['side'] not in (0, 1):
                    raise ValueError('Invalid anatomical side')
                side = SIDES[r['side']]
                if kind == 'jump_steel':
                    add('visible_steel', 'rail', [side+'_rail'], r['visible_steel'],
                        side=side, event=r['jump'], phase=r['phase'])
                else:
                    add('loaded_steel', 'point', [side+'_steel'], r['uv'], side=side)
            elif kind == 'flow':
                end = r['end_pts']
                clock.transition(pt, end)
                if type(r['kind']) is not int or not 0 <= r['kind'] < len(FLOW_FIELDS):
                    raise ValueError('Unknown flow landmark')
                field = FLOW_FIELDS[r['kind']]
                key = 'cut_'+field if field in ('head','right_boot') else field
                add(field, 'flow', [key], r['duv'], end_pts=end, features=r['features'])
            elif kind == 'action_checks':
                for field, xy in r['uv'].items():
                    key = field.replace('_boot','_boot_mean_uv')
                    add(field, 'point', [key], xy)
            else:
                group = 'layback' if kind == 'layback' else 'cut'
                for field in ('pelvis','left_knee','right_knee','head','right_boot','left_steel'):
                    if r.get(field):
                        key = group+'_'+field if field in ('head','right_boot') else field
                        add(field, 'point', [key], r[field])
    return marks, samples


def read_machine(path, entry, clock, window, image_wh, source_sha):
    """Reassociated RTMW source observations, not manual truth or new holdout."""
    shot = entry['shot']
    all_pts = clock.pts[clock.shots == shot]
    with np.load(path, allow_pickle=False) as z:
        if str(z['source_sha256']) != source_sha or not np.array_equal(z['pts'], all_pts):
            raise ValueError(f'Different source/shot clock in {path}')
        pts, whole = z['pts'], z['whole']
    if pts.dtype.kind not in 'iu' or whole.shape != (len(all_pts), 133, 3):
        raise ValueError(f'Invalid whole-body evidence in {path}')
    # Same whole-body toe pair/heel mapping used by programme_world_review.
    features = dict(left_knee=[13], right_knee=[14], left_toe=[17,18], left_heel=[19],
                    right_toe=[20,21], right_heel=[22])
    attempted = defaultdict(int)
    admitted = defaultdict(int)
    rows = []
    lo, hi = window
    for i in np.flatnonzero((pts >= lo) & (pts <= hi)):
        for field, ids in features.items():
            attempted[field] += 1
            q = whole[i,ids].mean(axis=0)
            margin = entry['image_margin_px']
            if (not np.isfinite(q).all() or q[2] <= entry['min_score'] or
                    not np.all((q[:2] > margin) & (q[:2] < np.asarray(image_wh)-margin))):
                continue
            admitted[field] += 1
            rows.append(dict(dataset='wholebody', source_row=f'{shot}/{i}/{field}', landmark=field,
                             role='machine_fit_proxy', pts=int(pts[i]), shot=shot, op='point', keys=[field],
                             source=q[:2].tolist(), detector_score=float(q[2])))
    return rows, {k:dict(attempted=n, used=admitted[k], missing=n-admitted[k]) for k,n in attempted.items()}


def project_marks(motion, cam, clock, frame_ids, proxies, mode):
    """Native poses for historical cut criteria; three predicted-row samples for delivered pixels."""
    from .rebuild_exposure_body import moving_projection
    if mode not in ('native_pose', 'moving_body'):
        raise ValueError(f'Unknown projection mode: {mode}')
    scale = float(cam.info['metres_per_scene_unit'])
    names = ['pelvis', 'left_knee', 'right_knee', 'left_wrist', 'right_wrist']
    for group in proxies:
        names += [group+'_head', group+'_right_boot']

    def nodes(t):
        s = motion(t)
        j, g = s['joints'], s['skates']
        out = [j[:,1:3].mean(1), j[:,4], j[:,5], j[:,20], j[:,21]]
        for spec in proxies.values():
            w = np.asarray(spec['boot_weights'])
            offset = np.asarray(spec['head_offset_m'])
            if w.shape != (3,) or not np.isclose(w.sum(),1) or offset.shape != (3,):
                raise ValueError('Invalid head/boot proxy specification')
            out.extend((j[:,15] + s['rotations'][:,15] @ offset,
                        np.einsum('f,nfk->nk', w, g[:,1,:3])))
        return np.concatenate((np.stack(out,1),g.reshape(len(t),12,3)),1)/scale

    result = {}
    for start in range(0, len(frame_ids), 96):
        ix = frame_ids[start:start+96]
        t = motion.times[ix]
        mid = nodes(t)
        if mode == 'native_pose':
            uv = cam.project(mid, ix)
        else:
            h = cam.readout_times(ix)/2
            before, after = (nodes(np.clip(v, motion.times[0], motion.times[-1])) for v in (t-h, t+h))
            uv = moving_projection(cam, np.stack((before,mid,after),1), ix)['uv']
        if not np.isfinite(uv).all():
            raise ValueError('Invalid native projection; no rows dropped')
        for i, p in zip(ix, uv):
            frame = dict(zip(names, p[:len(names)]))
            for side, g in zip(SIDES,p[len(names):].reshape(2,6,2)):
                frame.update({side+'_'+k:v for k,v in dict(rail=g[3:],steel=g[4],toe=g[1],heel=g[2],
                                                            boot_mean_uv=g[:3].mean(0)).items()})
            result[int(clock.pts[i])] = frame
    return result


def film_metadata(path, clock):
    import av
    with av.open(str(path)) as movie:
        video = movie.streams.video[0]
        if video.time_base != clock.tick:
            raise ValueError('Film stream and camera time bases differ')
        lo, hi = int(clock.pts[0]), int(clock.pts[-1])
        packets = sorted(packet.pts for packet in movie.demux(video)
                         if packet.pts is not None and lo <= packet.pts <= hi)
        if not np.array_equal(packets, clock.pts):
            raise ValueError('Registered programme is not the original presentation PTS sequence')
        return dict(image_wh=[video.width,video.height], stream_start_pts=video.start_time,
                    container_start_microseconds=movie.start_time, time_base=clock.time_base,
                    first_pts=lo, last_pts=hi, exposures=len(packets),
                    check='Sorted original video packet PTS in the registered interval; not averaged FPS.')


def scope_of(row, window):
    a, b = row['pts'], row.get('end_pts',row['pts'])
    if window[0] <= a <= b <= window[1]: return 'window'
    if b < window[0] or a > window[1]: return 'outside'
    return 'boundary'


def paired_stats(rows) -> dict:
    if not rows:
        return dict(n=0, distinct_start_pts=0)
    a, b = (np.array([r[k]['error_px'] for r in rows]) for k in ('baseline','candidate'))
    delta = b-a
    # Remove only numerical chatter from sign counts; retain unrounded values in every quantile and row.
    roundoff = 1.e-8
    def dist(v):
        return dict(zip(('min','p50','p90','p99','max'),map(float,np.percentile(v,[0,50,90,99,100]))))
    def where(i):
        return {k:rows[i][k] for k in ('shot','pts','source_s','end_pts','source_row','mark_index') if k in rows[i]}
    return dict(n=len(rows), distinct_start_pts=len({r['pts'] for r in rows}),
                baseline_px=dist(a), candidate_px=dist(b), paired_delta_px=dist(delta),
                candidate_worst=where(b.argmax()), largest_increase=where(delta.argmax()),
                sign_roundoff_px=roundoff, improved=int(np.sum(delta < -roundoff)),
                tied=int(np.sum(np.abs(delta) <= roundoff)), worse=int(np.sum(delta > roundoff)))


def metric_tables(rows):
    tables = []
    for extra in ((), ('side',), ('event',)):
        keys = ('dataset','mode','role','landmark',*extra)
        groups = defaultdict(list)
        for r in rows:
            if any(k not in r for k in extra): continue
            for scope in ('all_reads', r['scope']):
                groups[tuple(r[k] for k in keys)+(scope,)].append(r)
        tables.append([dict(zip(keys+('scope',),k), **paired_stats(v)) for k,v in sorted(groups.items())])
    return tables


def compare(manifest, baseline, candidate):
    from .action_clip_input import _sha256
    from .programme_world_fit import calibration
    from .programme_world_motion import ProgrammeMotion
    manifest, baseline, candidate = (Path(p).resolve(strict=True) for p in (manifest,baseline,candidate))
    spec = json.loads(manifest.read_text(encoding='utf8'))
    if spec['schema'] != 'rinkspace.paired_film_inputs.v1': raise ValueError('Unknown manifest schema')
    reg = (manifest.parent / spec['registration']).resolve(strict=True)
    if _sha256(reg) != spec['registration_sha256']: raise ValueError('Camera registration changed')
    record, pts, shots, cam = calibration(reg)
    source, camera = record['source'], record['camera']
    clock = FilmClock(pts, cam.info['source_time_base'], cam.shot_ids)
    window = clock.window(*spec['window_s'])
    meta: dict = film_metadata(source['path'], clock)
    meta.update(window_pts=list(window), window_s=[clock.seconds(x) for x in window],
                window_exposures=clock.index(window[1])-clock.index(window[0])+1)
    marks, samples, evidence = [], [], []
    for entry in spec['sources']:
        parent = {'registration':reg.parent,'manifest':manifest.parent}[entry['base']]
        path = (parent / entry['path']).resolve(strict=True)
        if _sha256(path) != entry['sha256']: raise ValueError(f'Frozen source material changed: {path}')
        kind = entry['kind']
        info = dict(entry, path=str(path))
        if kind == 'wholebody':
            rows, counts = read_machine(path, entry, clock, window, meta['image_wh'], source['sha256'])
            info['visibility_counts'] = counts
            info['clock_binding'] = 'Complete shot PTS array and source hash match original; clock inherited.'
        else:
            doc = json.loads(path.read_text(encoding='utf8'))
            if doc['source_sha256'] != source['sha256'] or doc.get('camera_sha256',camera['sha256']) != camera['sha256']:
                raise ValueError(f'Different source or camera in {path}')
            tb = doc.get('time_base', doc.get('source_time_base'))
            if (tb is None and kind != 'flow') or (tb is not None and tb != clock.time_base):
                raise ValueError(f'Different or missing source time base in {path}')
            info['clock_binding'] = 'Explicit source time base' if tb else 'Inherited from hash-matched film; both PTS exact.'
            rows, coverage = read_marks(kind, doc, clock)
            samples.extend(coverage)
            info['definition'] = doc.get('definition',doc.get('method',doc.get('coordinates')))
        modes = entry['modes']
        if not modes or len(set(modes)) != len(modes) or set(modes)-{'moving_body','native_pose'}:
            raise ValueError(f'Invalid projection modes: {modes}')
        info['source_groups'] = len(rows)
        for r in rows:
            marks.extend(dict(r, mode=m, input_id=len(evidence)) for m in modes)
        evidence.append(info)
    if not marks: raise ValueError('No source measurements to compare')

    frame_ids = defaultdict(set)
    for r in marks:
        frame_ids[r['mode']].add(clock.index(r['pts']))
        if 'end_pts' in r: frame_ids[r['mode']].add(clock.index(r['end_pts']))
    results = []
    files = {}
    for name, path in [('baseline',baseline),('candidate',candidate)]:
        files[name] = dict(path=str(path), sha256=_sha256(path))
        motion = ProgrammeMotion(path)
        bind_packet(motion.packet, clock, source['sha256'], camera['sha256'])
        uv = {m:project_marks(motion, cam, clock, np.array(sorted(ids)), spec['proxies'], m)
              for m,ids in frame_ids.items()}
        results.append([measure(r, uv[r['mode']]) for r in marks])
        del motion, uv
    rows = []
    for r, a, b in zip(marks, *results, strict=True):
        for i, (old,new) in enumerate(zip(a,b,strict=True)):
            rows.append(dict(r, source=r['source'][i] if r['op']=='unordered' else r['source'],
                             mark_index=i, scope=scope_of(r,window), source_s=clock.seconds(r['pts']),
                             baseline=old, candidate=new, delta_px=new['error_px']-old['error_px']))

    by_shot = []
    for shot in shots.tolist():
        mask = clock.shots == shot
        read = [s for s in samples if s['shot']==shot]
        chosen = [r for r in rows if r['dataset']=='source_checks' and r['mode']=='moving_body'
                  and r['shot']==shot and r['scope']=='outside']
        outside = [s for s in read if scope_of(s,window)=='outside']
        summary = {key:paired_stats([r for r in chosen if r['landmark']==key]) for key in ('boot_centres','wrists')}
        for field in summary:
            if sum(s[field] for s in outside) != summary[field]['n']:
                raise ValueError(f'Unpaired {shot}/{field} measurements')
        by_shot.append(dict(shot=shot, camera_index=cam.info['shots'][shot]['shot']['camera_index'],
                            first_pts=int(pts[mask][0]), last_pts=int(pts[mask][-1]), exposures=int(mask.sum()),
                            outside_exposures=int(np.sum(mask & ((pts<window[0]) | (pts>window[1])))),
                            source_check_samples_all=read, source_check_exposures_outside=len({s['pts'] for s in outside}),
                            outside_source_checks=summary))
    by_metric, by_side, by_event = metric_tables(rows)
    observed = {r['pts'] for r in rows} | {r['end_pts'] for r in rows if 'end_pts' in r}
    meta.update(distinct_pts_with_any_evidence=len(observed),
                distinct_window_pts_with_any_evidence=sum(window[0]<=p<=window[1] for p in observed))
    return dict(schema='rinkspace.paired_film_report.v1', **files, manifest=dict(path=str(manifest),sha256=_sha256(manifest)),
                evaluator=dict(path=str(Path(__file__).resolve()),sha256=_sha256(__file__)),
                registration=dict(path=str(reg),sha256=spec['registration_sha256']), source=source, camera=camera,
                geometry=cam.info['scene_binding'], metres_per_scene_unit=cam.info['metres_per_scene_unit'],
                programme=record.get('programme_id'), source_clock=meta, proxies=spec['proxies'], sources=evidence,
                interpretation=dict(independence='Development/reused diagnostic material. Historical fit/check roles are preserved; no independent blind validation.',
                    units='Original pixels. Point: Euclidean; flow: Euclidean vector error per within-shot transition. Negative paired delta favors candidate.',
                    source_checks='Source-index pairing; separate one-to-one assignments for A/B when unnamed. Not anatomical side evidence. Empty materials remain unobserved.',
                    steel='Loaded blade centre is a midpoint proxy. Four-jump fragment mean distance to the named projected three-node finite rail, not tip/heel or ice contact.',
                    motion='native_pose: historical within-exposure fixed body, registered camera.project. moving_body: same registered camera with source opening/mid/closing body, implicit predicted row as in programme_world_review.',
                    flow='Stored image feature tracks, historically initialized/filtered with a model and shot-local; not fresh independent tracking. No cross-cut pixel differences.',
                    machine='Whole-body detector toe-pair/heel and knee to model landmarks; source-fit proxies, not manual sides or boot centres. Sparse manual reads and dense detector samples are never pooled.',
                    scope='Inclusive original PTS window; both endpoints required for window flow. all_reads includes guard reads. Multiple modes, annotations, or endpoints do not imply independent exposures.',
                    limits='No recoding, visual acceptance, contact or 3D-depth test; packet verification alone does not establish optical independence.'),
                source_checks_by_shot=by_shot, by_metric=by_metric, by_anatomical_side=by_side,
                by_event=by_event, paired_rows=rows)


def main():
    from rinkspace.storage import configured_data_root
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('manifest','baseline','candidate','output'):
        cli.add_argument(key,type=Path)
    args = cli.parse_args()
    path = args.output.resolve()
    project = Path(__file__).resolve().parents[3]
    if (not path.is_relative_to(configured_data_root(project)) or path.is_relative_to(project)
            or 'paired_film' not in path.stem or path.suffix.lower()!='.json'):
        cli.error('Output must be a paired_film JSON report under the configured external Data root')
    if path.exists() and json.loads(path.read_text(encoding='utf8')).get('schema') != 'rinkspace.paired_film_report.v1':
        cli.error('Refusing to overwrite anything except an existing paired_film report')
    out = compare(args.manifest,args.baseline,args.candidate)
    # Write only the explicitly named report, after all inputs and projections passed.
    path.write_text(json.dumps(out, ensure_ascii=False, allow_nan=False, indent=1), encoding='utf8')
    print(f"{path}: {len(out['paired_rows'])} scored rows (includes separate projection modes), "
          f"{len(out['source_checks_by_shot'])} registered shots")


if __name__ == '__main__':
    main()

