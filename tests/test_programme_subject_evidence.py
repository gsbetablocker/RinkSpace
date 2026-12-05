import json
import numpy as np
import pytest

from calibration.program_tracking.body_tracking.action_clip_input import _sha256
from calibration.program_tracking.body_tracking.programme_subject_evidence import filmed_limb_masks,load


def test_observed_free_leg_widens_only_its_own_source_exposures(tmp_path):
    folder=tmp_path/'subject_review'
    folder.mkdir()
    original=folder/'s17_wide_mask.npz'
    np.savez(original,pts=[100,200,300])
    source=tmp_path/'raised.json'
    source.write_text('{"source_sha256":"film"}',encoding='utf8')
    revised=folder/'raised.npz'
    np.savez(revised,pts=[200],roi=[[2,5,16]],mask_bits=[[[192]]],quality=[.9],source_sha256='film',shot='s17',
             limb_reads_file=source.name,limb_reads_sha256=_sha256(source),previous_wide_mask_sha256=_sha256(original))
    packet=dict(source_sha256='film',filmed_limb_mask_files=[revised.name],filmed_limb_mask_sha256=[_sha256(revised)],
                source_material_fit_history=[_sha256(source)])
    def read(shots):
        return list(filmed_limb_masks(packet,tmp_path/'camera.json',tmp_path,np.array([100,200,300]),shots))
    result=read(['s17','s17','s18'])
    assert len(result)==1 and result[0][0]==1 and result[0][1].tolist()==[[192]]
    with pytest.raises(ValueError,match='native film'):
        read(['s17','s18','s18'])
    source.write_text('different reading',encoding='utf8')
    with pytest.raises(ValueError,match='native film'):
        read(['s17','s17','s18'])


def test_traced_shoe_pads_parent_mask_without_resampling(tmp_path,monkeypatch):
    from contextlib import nullcontext
    from fractions import Fraction
    from types import SimpleNamespace
    import av
    from calibration.program_tracking.body_tracking import programme_source_mask as masks
    source=dict(path='film.mp4',sha256='film')
    clock=np.array([100,200])
    monkeypatch.setattr(masks,'read_binding',lambda reg:({'source':source},clock,[0,2],['s10']))
    stream=SimpleNamespace(time_base=Fraction(1,12800))
    monkeypatch.setattr(av,'open',lambda _:nullcontext(SimpleNamespace(streams=SimpleNamespace(video=[stream]))))
    folder=tmp_path/'subject_review';folder.mkdir()
    pixels=np.zeros((2,8,8),np.uint8);pixels[:,3,3]=1
    np.savez(folder/'s10_wide_mask.npz',pts=clock,roi=[[10,20,8]]*2,quality=[1.,1.],
             source_sha256='film',mask_bits=np.packbits(pixels,axis=2))
    binding=dict(source_sha256='film',time_base=[1,12800])
    limb=tmp_path/'boots.json';limb.write_text(json.dumps(binding),encoding='utf8')
    polygon=tmp_path/'traces.json'
    polygon.write_text(json.dumps(dict(binding,limb_reads_file=limb.name,limb_reads_sha256=_sha256(limb),
        outlines=[dict(shot='s10',pts=200,visible_polygon_uv=[[8,21],[10,21],[9,23]])])),encoding='utf8')
    dest=folder/'mask.npz';reg=tmp_path/'reg.json'
    masks.add_filmed_skate_outlines(reg,tmp_path,polygon,'s10',dest)
    packet=dict(binding,filmed_limb_mask_files=[dest.name],filmed_limb_mask_sha256=[_sha256(dest)],
                source_material_fit_history=[_sha256(limb)])
    [(i,bits,roi,_)]=filmed_limb_masks(packet,reg,tmp_path,clock,['s10','s10'])
    image=np.unpackbits(bits,axis=1)
    assert i==1 and list(roi)==[6,16,16]
    assert image[7,7] and image[6,3] and not image[7,8]
    polygon.write_text('{}',encoding='utf8')
    with pytest.raises(ValueError,match='shoe outline has changed'):
        list(filmed_limb_masks(packet,reg,tmp_path,clock,['s10','s10']))


def test_only_photographed_feet_are_protected_from_skate_smoothing(tmp_path):
    from calibration.program_tracking.body_tracking.programme_skate_transport import observed_skates
    file=tmp_path/'glide.json'
    file.write_text(json.dumps(dict(source_sha256='film',regions=[dict(range=[1,2],rows=[
        dict(material='left_rail',role='fit'),dict(material='right_rail',role='check')])])),
        encoding='utf8')
    weights=observed_skates(np.array([.8,.93,1,1.5,2,2.07,2.2]),[file],'film')
    np.testing.assert_allclose(weights[:,0],[0,.5,1,1,1,.5,0])
    np.testing.assert_array_equal(weights[:,1],0)
    with pytest.raises(ValueError,match='different source'):
        observed_skates(np.array([1.5]),[file],'another-film')


def test_corrected_subject_keeps_pose_separate_from_mask_only_exposures(tmp_path):
    folder=tmp_path/'subject_review'
    folder.mkdir()
    clock=np.array([100,200,300,400]);shots=np.array(['a','a','b','b'])
    original={}
    for shot in ('a','b'):
        path=folder/(shot+'_mask.npz')
        np.savez(path,pts=clock[shots==shot])
        original[shot]=_sha256(path)
    sparse=dict(roi=np.array([[2,3,8]]),mask_bits=np.array([[[128]]],dtype=np.uint8),quality=[.9],source_sha256='film')
    corrected=folder/'actor.npz'
    np.savez(corrected,**sparse,pts=[200],raw=np.zeros((1,17,3)),whole=np.zeros((1,133,3)),
             boxes=[[4,3,5,6]],wrong_detector=[True])
    outlines=folder/'outline.npz'
    np.savez(outlines,**sparse,pts=[400],original_mask_sha256=original['b'])
    manifest=folder/'manifest.json'
    doc=dict(shot='a',source_sha256='film',observations=corrected.name,observations_sha256=_sha256(corrected),
             original_mask_sha256=original['a'],wrong_detector_pts=[200],
             supplementary_masks=[dict(shot='b',observations=outlines.name,sha256=_sha256(outlines))])
    manifest.write_text(json.dumps(doc),encoding='utf8')
    packet=dict(source_sha256='film',identity_evidence_manifest=str(manifest),identity_evidence_sha256=_sha256(manifest))
    data=load(packet,tmp_path,clock,shots)
    np.testing.assert_array_equal(data['ids'],[1])
    np.testing.assert_array_equal(data['mask_ids'],[1,3])
    assert load({},tmp_path,clock,shots) is None
    with pytest.raises(ValueError,match='another source or exposure'):
        load(packet,tmp_path,clock,np.array(['a','a','b','a']))
    with pytest.raises(ValueError,match='does not match'):
        load(packet,tmp_path,np.array([100,201,300,400]),shots)
    outlines.write_bytes(b'changed evidence')
    with pytest.raises(ValueError,match='mask changed'):
        load(packet,tmp_path,clock,shots)
