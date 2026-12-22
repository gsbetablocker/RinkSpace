"""Query the registered Okada body and skates on the original source clock."""
import argparse
import json
from pathlib import Path

import numpy as np

from calibration.program_tracking.body_tracking.mounted_programme_motion import MountedProgrammeMotion
from events.ankara_2026.programmes.okada_mei_sp.tools.identity_refit.joint_evidence import PROGRAM, WORK
from rinkspace.io import sha256


class ProgrammeMotion(MountedProgrammeMotion):
    """Preserve the programme's original interactive and Python entry points."""

    def __init__(self, model=None):
        programme_dir = Path(__file__).resolve().parents[2]
        index = programme_dir.parents[1] / 'body_fit_continuation.json'
        if model is None and index.is_file():
            row = json.loads(index.read_text(encoding='utf8'))['programmes'][programme_dir.name]
            record = json.loads((index.parent/row['current']).read_text(encoding='utf8'))
            model = (PROGRAM.parents[1]/row['parameter']).resolve()
            if (record.get('programme_id',record.get('programme'))!=programme_dir.name
                    or record['sha256']!=row['registered_sha256'] or sha256(model)!=row['sha256']
                    or record['source']['sha256']!=row['source_sha256']):
                raise ValueError(f"Replay parameters differ from the selected trajectory: {model}")
            if model.name != 'candidate.npz':
                raise ValueError(f"Expected the mounted Okada trajectory: {model}")
            model = model.parent
        if model is None:
            programme=programme_dir/'fit_v11'
            record=programme/'body_motion_pass_1130.json'
            if not record.is_file():
                record=programme/'body_refit_1130.json'
            if not record.is_file():
                record=programme/'whole_pose_1122.json'
            if not record.is_file():
                record=programme/'visible_parts_1121.json'
            model=Path(json.loads(record.read_text('utf8'))['runtime']) if record.exists() else WORK/'visible_parts'
        folder = Path(model)
        super().__init__(PROGRAM / 'source_work' / 'body_prepared', folder / 'source.json',
                         folder / 'candidate.npz', folder / 'modes.npz')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('seconds',nargs='*',type=float)
    cli.add_argument('--interactive',action='store_true',help='Prompt for one or more original video times')
    cli.add_argument('--model',type=Path)
    cli.add_argument('--out',type=Path,help='Save full model samples as NPZ')
    args=cli.parse_args()
    if not args.seconds and not args.interactive:
        cli.error('Supply original video seconds or use --interactive')
    model=ProgrammeMotion(args.model)
    def sample(seconds):
        result=model(seconds,surface=bool(args.out))
        if args.out:
            np.savez_compressed(args.out,**result)
        for t,c,low in zip(result['source_seconds'],result['system_com_m'],result['lowest_steel_m']):
            print(f'{t:.6f} s  COM {c.round(5)} m  steel L/R {low.round(5).tolist()} m')
    if args.seconds:
        sample(args.seconds)
    while args.interactive:
        try:
            line=input('原片秒数 22.120–188.680，回车退出 > ').strip()
            if not line:break
            sample([float(x) for x in line.split()])
        except ValueError as error:
            print(error)
        except EOFError:
            break
