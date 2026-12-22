"""Export a co-registered comparison for the added material evidence."""
import json,sys
from pathlib import Path
import numpy as np
from joint_evidence import WORK,write,digest
from joint_delivery import PUBLIC,FINAL,archive_params
from fit_transitions import prepared
from whole_camera_playback import export

def run():
    root=WORK/'named_delivery';reg=json.loads((PUBLIC/'jump_contact_1120.json').read_text('utf8'))
    before=json.loads((FINAL/'viewer3d.json').read_text('utf8'))
    export(prepared,root,Path(reg['registration']['path']),FINAL/'viewer3d.json',Path(reg['ledger']['path']))
    cfg=json.loads((root/'viewer3d.json').read_text('utf8'));v=cfg['variants'][0];key='okada_joint_named_1121'
    v.update(id=key,candidate_id=key,label='全节目联合解 · 增加具名鞋刀材料观测',body_reference_label='全节目联合解')
    cfg.update(variants=[v,before['variants'][0]],comparison_variants=[key,before['variants'][0]['id']],session_id=key,shot=key,
        default_variant=key,latest_review_variant=key,initial_source_pts=round(48.14*12800),review_status='材料观测增量对照，测量适用性须结合独立原片复核')
    write(root/'viewer3d.json',cfg)
    if '--archive' in sys.argv:archive_params(root,'joint_named_1121')
if __name__=='__main__':
    if '--parameters-only' in sys.argv:archive_params(WORK/'named_delivery','joint_named_1121')
    else:run()
