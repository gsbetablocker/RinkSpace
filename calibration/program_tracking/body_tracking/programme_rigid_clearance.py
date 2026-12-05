"""Try the same articulated clearance objective locally and on a registered programme.

Outputs are experimental, not a replacement for the programme's designation. The
source window limits control support, not the clock or the evaluation denominator.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter1d

from .action_clip_input import _sha256
from .programme_seed import log
from .programme_world_motion import ProgrammeMotion


def trial_inputs(packet,events,readings=None,window=None) -> dict:
    ticks=packet['pts']; tb=np.asarray(packet['time_base']);t=ticks*float(tb[0])/tb[1]
    for doc in [events]+([] if readings is None else [readings]):
        if doc['source_sha256']!=str(packet['source_sha256']):raise ValueError('Different source for contact evidence')
        np.testing.assert_array_equal(doc['time_base'],tb)
    if readings is not None and readings['camera_sha256']!=str(packet['camera_sha256']):
        raise ValueError('Camera and support readings disagree')
    # Editing a native control also changes the centred tangents of its neighbours.
    # Keep the two edge controls on each side fixed for exact off-window evaluation.
    allowed=np.ones(len(t),bool)
    if window is not None:
        a,b=window
        if not t[0]<=a<b<=t[-1]:raise ValueError('Invalid trial source window')
        ix=np.flatnonzero((t>=a-1e-9)&(t<=b+1e-9));allowed[:]=False;allowed[ix[2:-2]]=True
    # Do not use a clearance-only adjustment to change a photographed flight, or
    # to decide an unseen stance from a close-up. Protect the Hermite support too.
    protect=np.zeros(len(t),bool)
    for event in events.get('flights',[]):
        a,b=event['takeoff'][0],event['landing'][1];protect|=(t>=a)&(t<=b)
    for event in events.get('lower_body_crop',[]):
        if event.get('both_boots_below_image'):
            a,b=event['range'];protect|=(t>=a)&(t<=b)
    allowed&=~maximum_filter1d(protect.astype(np.uint8),5,mode='nearest').astype(bool)
    planted=np.zeros((len(t),2));film=[]
    for event in events.get('spin_holds',[])+events.get('landing_support',[]):
        a,b=event['range'];side=('left','right').index(event.get('support',event.get('side')))
        planted[(t>=a)&(t<=b),side]=1
    for row in (readings or {}).get('steel',[]):
        if row['role']!='fit':continue
        pt=row['pts'];i=np.searchsorted(ticks,pt);s=row['side'];uv=np.asarray(row['uv'])
        if i>=len(t) or ticks[i]!=pt or s not in (0,1) or uv.shape!=(2,) or not np.isfinite(uv).all():
            raise ValueError('Unreadable or unbound fitted steel observation')
        if not allowed[i]:continue
        planted[i,s]=1;film.append((i,s,uv))
    return dict(allowed=allowed,planted=planted,film=film,scope=window)


def main():
    from .programme_boot_ground import fit
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('registration','parent','events','out','destination'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--loaded-steel',type=Path,help='Original source rows: steel, side, role, pts, uv')
    parser.add_argument('--window',nargs=2,type=float,metavar=('START','END'))
    args=parser.parse_args();load=lambda path:json.loads(path.read_text(encoding='utf8'))
    if args.destination.parent.resolve()!=args.parent.parent.resolve() or args.destination.suffix!='.npz':
        raise ValueError('Use a new named parameter NPZ alongside the experiment parent')
    if args.destination.exists() or args.destination.with_name(args.destination.stem+'_phase.npz').exists():
        raise FileExistsError(args.destination)
    args.out.mkdir(exist_ok=True,parents=True);m=ProgrammeMotion(args.parent)
    # Existing subframe controls or mass constraints need a joint solve, not this
    # native-angle experiment with the pelvis held fixed.
    if any(key in m.packet for key in ('fixed_pose_from_pts','contact_curve_pts','stance_ik_curve_pts','mass_plane_position_m')):
        raise ValueError('Requires the native unconstrained leg chart; existing derived curves must not be overwritten')
    inputs=trial_inputs(m.packet,load(args.events),load(args.loaded_steel) if args.loaded_steel else None,args.window)
    inputs['evidence_hashes']=[_sha256(args.events)]+([_sha256(args.loaded_steel)] if args.loaded_steel else [])
    log(args.out,'clearance_trial_start',destination=str(args.destination),scope=args.window,source=str(m.packet['source_sha256']),
        parent=_sha256(args.parent),source_files=inputs['evidence_hashes'],fit_steel_rows=len(inputs['film']),
        allowed_native_controls=int(inputs['allowed'].sum()),solver_source_sha256=_sha256(Path(__file__).with_name('programme_boot_ground.py')))
    fit(args.registration,args.out,args.parent,None,None,None,args.destination.stem,passes=360,refine=True,trial=inputs)


if __name__=='__main__':main()
