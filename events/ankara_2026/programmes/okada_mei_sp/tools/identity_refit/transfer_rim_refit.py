"""Refine the previously located slip intervals against both visible ends of one blade."""
import argparse
import json
from pathlib import Path

import numpy as np

from calibration.program_tracking.body_tracking.absolute_motion_state import curve_from_packet
from source_joint_refit import log
from source_review import digest
from transfer_refit import TransferRefit


class RimRefit(TransferRefit):
    contact_strength = 1.65
    restrict_to_blade_windows = True

    def admit(self, path, warm):
        doc = json.loads(path.read_text('utf8'))
        assert doc['source_sha256'] == self.review['source']['sha256']
        if doc['parent'] != digest(warm / 'candidate.npz'):
            assert json.loads((warm/'source.json').read_text('utf8'))['source_transfer']['rim_source_sha256']==digest(path)
        self.blades['intervals'] = doc['intervals']
        self.rim_corridor = np.ones((len(self.pts), 2))
        self.rim_pixel = np.full((len(self.pts), 2, 2, 2), np.nan)
        self.rim_radius = np.zeros((len(self.pts), 2))
        with np.load(warm / 'joint_source_measurements.npz') as z:
            previous = z['shoe'][:, :, [3, 4]]
        for row in doc['rows']:
            if row['role'] != 'fit':
                continue
            i = np.searchsorted(self.pts, row['pts'])
            foot = row['foot']
            assert self.pts[i] == row['pts']
            pts = np.asarray(row['uv'])
            known = previous[i, foot]
            # Maintain the two conditioned material identities on the same rigid foot.
            # An end-on view cannot disambiguate orientation, so it supplies no directed factor.
            if np.linalg.norm(pts[1] - pts[0]) <= 2 * row['radius_px']:
                continue
            if np.sum((known - pts[::-1])**2) < np.sum((known - pts)**2):
                pts = pts[::-1]
            self.rim_pixel[i, foot] = pts
            self.rim_radius[i, foot] = row['radius_px']
            neighbours = np.flatnonzero(abs(self.pts - row['pts']) <= .16 * 12800)
            same_shot = self.cam.shot_ids[neighbours] == self.cam.shot_ids[i]
            neighbours = neighbours[same_shot]
            ramp = np.clip(abs(self.pts[neighbours]-self.pts[i]) / (.16 * 12800), 0, 1)
            self.rim_corridor[neighbours, foot] = np.minimum(
                self.rim_corridor[neighbours, foot], .19 + .81 * ramp**2)
        self.slip_gain *= 3.1
        self.source['source_transfer']['rim_source_sha256'] = digest(path)
        (self.out / 'source.json').write_text(json.dumps(self.source,ensure_ascii=False,separators=(',',':')), 'utf8')

    def source_path_factors(self, frames, uv, drift, add, jacobian):
        super().source_path_factors(frames, uv, drift, add, jacobian)
        for foot in (0, 1):
            rows = np.flatnonzero(np.isfinite(self.rim_pixel[frames, foot, 0, 0]))
            if not len(rows):
                continue
            frame = frames[rows]
            first = 17 + 4 * foot
            error = uv[rows, first:first+2] - self.rim_pixel[frame, foot]
            radius = self.rim_radius[frame, foot, None, None]
            diff = error - np.clip(error, -radius, radius)
            weight = 128.
            jac = None
            if jacobian is not None:
                columns = (rows[:,None]*50 + 2*first + np.arange(4)).ravel()
                jac = jacobian[columns].multiply((weight*(diff!=0)).ravel()[:,None])
            add('visible_steel_extents_'+str(foot), weight*diff, jac)


def run(parent, prepared, ledger, tracks, programme, review, output, warm, contours, path_marks, paths, rims, coupled=False):
    output.mkdir(exist_ok=True,parents=True)
    log(output,'start',parent=str(parent),warm=str(warm),source_rims=str(rims))
    m=RimRefit(parent,prepared,ledger,tracks,programme,review,output,warm,contours,path_marks,paths)
    m.admit(rims,warm)
    if coupled:
        # Acceleration and jerk are taken on each fixed world-space material
        # point throughout the approach, the support window, and the roll-out.
        m.material_derivative_weights=(16.,15.,.58)
        quality=json.loads((warm/'transfer_checks.json').read_text('utf8'))
        assert quality['after']==digest(warm/'candidate.npz')
        windows=[(v['first_pts']/12800,v['last_pts']/12800) for v in quality['stance']
                 if (v['measured']['side'][1] or 0)>.5 or v['measured']['stance'][1]>2.]
        m.blades['intervals']=sorted(set(tuple(pair) for pair in m.blades['intervals'])|set(windows))
        m.source['source_transfer']['coupled_material_derivative_weights']=m.material_derivative_weights
        m.source['source_transfer']['reviewed_parent_metrics']=digest(warm/'transfer_checks.json')
        (output/'source.json').write_text(json.dumps(m.source,ensure_ascii=False,separators=(',',':')),'utf8')
    with np.load(warm/'candidate.npz') as z:
        initial=curve_from_packet(z)
    log(output,'ready',intervals=m.blades['intervals'])
    c=m.fit(initial,[-1,0,1,2,4,5,7,8],'visible_steel_and_ice')
    m.checkpoint(c)
    log(output,'complete',path=str(output/'candidate.npz'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('parent','prepared','ledger','tracks','programme','review','output','warm','contours','path_marks','paths','rims'):
        parser.add_argument(name,type=lambda x:Path(x).resolve())
    parser.add_argument('--coupled',action='store_true')
    run(**vars(parser.parse_args()))
