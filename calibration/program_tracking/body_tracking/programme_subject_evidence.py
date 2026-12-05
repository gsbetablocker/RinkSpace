"""Read source observations remeasured after a photographed subject was misidentified."""
import json
from pathlib import Path

import numpy as np

from .action_clip_input import _sha256


def filmed_limb_masks(packet, registration, out, pts, shot_ids):
    """Read replacement silhouette exposures selected from photographed limb marks."""
    files=packet.get('filmed_limb_mask_files',[])
    hashes=packet.get('filmed_limb_mask_sha256',[])
    selected=set()
    for filename,digest in zip(files,hashes,strict=True):
        path=out/'subject_review'/str(filename)
        if path.name!=str(filename) or _sha256(path)!=str(digest):
            raise ValueError('The extended limb silhouette has changed')
        with np.load(path) as z:
            shot=str(z['shot']);times=z['pts'];indices=np.searchsorted(pts,times)
            source=registration.with_name(str(z['limb_reads_file']))
            if 'outline_reads_file' in z:
                tracing=registration.with_name(str(z['outline_reads_file']))
                if _sha256(tracing)!=str(z['outline_reads_sha256']):
                    raise ValueError('A photographed shoe outline has changed')
                doc=json.loads(tracing.read_text(encoding='utf8'))
                if doc['source_sha256']!=str(packet['source_sha256']) or doc['limb_reads_sha256']!=str(z['limb_reads_sha256']):
                    raise ValueError('Wrong source for photographed shoe outlines')
                np.testing.assert_array_equal(times,[r['pts'] for r in doc['outlines'] if r['shot']==shot])
            if (str(z['source_sha256'])!=str(packet['source_sha256']) or _sha256(source)!=str(z['limb_reads_sha256'])
                    or str(z['limb_reads_sha256']) not in packet.get('source_material_fit_history',[])
                    or _sha256(out/'subject_review'/(shot+'_wide_mask.npz'))!=str(z['previous_wide_mask_sha256'])
                    or not len(indices) or np.any(np.diff(times)<=0) or np.any(indices>=len(pts))
                    or not np.array_equal(pts[indices],times) or np.any(np.asarray(shot_ids)[indices]!=shot)
                    or selected.intersection(indices)
                    or any(len(z[k])!=len(indices) for k in ('roi','mask_bits','quality'))):
                raise ValueError('The corrected outline must use the registered native film and limb observations')
            selected.update(indices)
            yield from zip(indices,z['mask_bits'],z['roi'],z['quality'],strict=True)


def load(packet, out, pts, shot_ids):
    if 'identity_evidence_manifest' not in packet:
        return None
    path = Path(str(packet['identity_evidence_manifest']))
    if _sha256(path) != str(packet['identity_evidence_sha256']):
        raise ValueError('Source identity manifest changed')
    doc = json.loads(path.read_text(encoding='utf8'))
    file = path.parent / doc['observations']
    if (_sha256(file) != doc['observations_sha256']
            or doc['source_sha256'] != str(packet['source_sha256'])
            or _sha256(out/'subject_review'/(doc['shot']+'_mask.npz')) != doc['original_mask_sha256']):
        raise ValueError('Corrected subject evidence references a different source or parent mask')
    with np.load(file) as z:
        data = {key: z[key] for key in ('pts','raw','whole','boxes','roi','mask_bits','quality','wrong_detector')}
        if str(z['source_sha256']) != doc['source_sha256']:
            raise ValueError('Corrected subject pixel data references a different source')
    times = data['pts']
    ids = np.searchsorted(pts, times)
    if (not len(ids) or np.any(np.diff(times) <= 0) or np.any(ids >= len(pts))
            or not np.array_equal(pts[ids],times) or np.any(np.asarray(shot_ids)[ids] != doc['shot'])
            or any(len(v) != len(ids) for v in data.values())
            or not np.array_equal(times[data['wrong_detector']],doc['wrong_detector_pts'])):
        raise ValueError('Corrected subject data does not match the shot and exposure clock')
    data['ids'] = ids
    mask_indices=[ids]
    masks=list(data['mask_bits'])
    rois=list(data['roi'])
    confidence=list(data['quality'])
    for extra in doc.get('supplementary_masks',[]):
        extra_file=path.parent/extra['observations']
        if _sha256(extra_file)!=extra['sha256']:
            raise ValueError('Supplementary source mask changed')
        with np.load(extra_file) as z:
            times=z['pts'];shot=extra['shot'];rows=np.searchsorted(pts,times)
            if (str(z['source_sha256'])!=doc['source_sha256'] or not len(times)
                    or np.any(np.diff(times)<=0) or np.any(rows>=len(pts))
                    or not np.array_equal(pts[rows],times) or np.any(np.asarray(shot_ids)[rows]!=shot)
                    or str(z['original_mask_sha256'])!=_sha256(out/'subject_review'/(shot+'_mask.npz'))
                    or any(len(z[key])!=len(rows) for key in ('mask_bits','roi','quality'))):
                raise ValueError('Supplementary outline uses another source or exposure')
            mask_indices.append(rows);masks.extend(z['mask_bits']);rois.extend(z['roi']);confidence.extend(z['quality'])
    data['mask_ids']=np.concatenate(mask_indices)
    if len(np.unique(data['mask_ids']))!=len(data['mask_ids']):
        raise ValueError('Duplicate source outline for an exposure')
    data['mask_bits'],data['roi'],data['quality']=masks,rois,confidence
    return data
