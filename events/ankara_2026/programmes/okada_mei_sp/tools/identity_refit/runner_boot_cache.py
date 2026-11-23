"""Bind the reusable native RGB segmentations to original footage, prompts, model and exact inference method."""
import hashlib,json
from pathlib import Path
import numpy as np
from runner_image_review import ROOT,WORK,OBS,read_json,write,digest

BASE=ROOT/'visible_boot_masks'
def identity(script,model):
    code=Path(script).read_text('utf8')
    # Includes every numerical prompt, input, preprocessing, model, mask-selection and observation operation.
    blocks=[code[code.index('def inputs('):code.index('def run(')],
        code[code.index('    import torch,'):code.index('    for a,b in jobs:')].split('movie=SourceVideo')[0],
        code[code.index('        verts=np.full'):code.index('        temp=path.with_suffix') if '        temp=path.with_suffix' in code else code.index('        np.savez_compressed(path,')]]
    recipe=hashlib.sha256(''.join(blocks).encode()).hexdigest()
    sources=dict(body=digest(OBS/'body_track_source.npz'),outline=digest(OBS/'shoe_occlusion_source.npz'),
        identity=digest(WORK/'named_delivery_whole.npz'),video=read_json(ROOT/'image_method.json')['source_sha256'],
        weights=digest(Path(model)/'model.safetensors'),preprocessing=digest(Path(model)/'preprocessor_config.json'),numerical_method=recipe)
    key=hashlib.sha256(json.dumps(sources,sort_keys=True).encode()).hexdigest()
    return key,sources

def folder(key):
    index=BASE/'active.json'
    if index.exists():
        info=read_json(index)
        if info['identity']==key:return Path(info['folder'])
    return BASE/key[:20]

def complete(dest,key,sources,pts):
    parts={}
    for a in range(0,len(pts),160):
        b=min(len(pts),a+160);path=dest/f'{a:05}_{b:05}.npz'
        with np.load(path) as z:
            np.testing.assert_array_equal(pts[a:b],z['pts'])
            assert z['quality'].shape==(b-a,2,9) and z['contour'].shape==(b-a,2,64,2)
        parts[path.name]=digest(path)
    receipt=dict(identity=key,folder=str(dest),inputs=sources,chunks=parts,exposures=len(pts))
    write(dest/'provenance.json',receipt);write(BASE/'active.json',dict(identity=key,folder=str(dest)))
    return receipt
