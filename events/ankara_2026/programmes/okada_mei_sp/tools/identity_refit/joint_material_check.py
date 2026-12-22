"""Compare the full native mesh to the historical named material ledger, preserving ambiguous sides and boxes."""
import numpy as np,json,sys
from joint_evidence import WORK,BASE,PREVIOUS,PROGRAM,write
from fit_transitions import bind,prepared
from joint_source_objective import material_points,FEATURES
from motion_overlay import moving_projection
from calibration.program_tracking.body_tracking.skate_physics import fk_state
from joint_validation import stat

def run(extended=False):
    path=PROGRAM/'source_work/body_skate_whole_1115.json';doc=json.loads(path.read_text('utf8'))
    rows=[r for r in doc['samples'] if r['role'] in ('fit','additional_check')]
    times=np.unique([r['pts'] for r in rows])
    results={};scores={}
    models=[('r16',BASE),('previous',PREVIOUS),('joint',WORK/'delivery')]
    if extended:models.append(('named',WORK/'named_delivery'))
    for name,root in models:
        ref,cam,*_=bind(prepared,root/'source.json',root/'candidate.npz');mp=material_points(ref.binding)
        pts=ref.p['pts'];idx=np.searchsorted(pts,times);assert np.array_equal(pts[idx],times)
        yz=np.full((len(pts),2,7,2),np.nan)
        for a in range(0,len(idx),40):
            ii=idx[a:a+40];t=(ref.times[ii,None]+cam.readout_times(ii)[:,None]*np.linspace(-.5,.5,5)).ravel()
            s=fk_state(ref,ref.at(t),np.zeros((len(t),69)));geo=ref.binding.packet()
            ring=geo['upper'][np.unique(geo['collar'])]
            alpha=ref.binding.deformation(s['native'],s['frames'],skate_relative_R=s['skate_relative_R']);collar=ref.binding.deform(ring,alpha).mean(2)
            w=s['O'][:,:,None]+np.einsum('nfij,vj->nfvi',s['R'],mp);w[:,:,6]=s['O']+np.einsum('nfij,nfj->nfi',s['R'],collar)
            yz[ii]=moving_projection(cam,w.reshape(len(ii),5,-1,3),ii)['uv'].reshape(len(ii),2,7,2)
        records=[]
        for r in rows:
            i=np.searchsorted(pts,r['pts']);sides=r.get('foot_candidates',[r['foot']]);k=FEATURES.index(r['feature'])
            pred=yz[i,sides,k];low,high=r.get('pixel_box',[r['uv'],r['uv']])
            e=np.linalg.norm(pred-np.clip(pred,low,high),axis=-1)
            records.append(float(e.min()))
        scores[name]=np.array(records)
    conditions={'additional_readings':lambda r:r['role']=='additional_check',
        'fixed_side_direct_material_points':lambda r:r['role']=='fit' and len(r.get('foot_candidates',[r['foot']]))==1 and r.get('source_kind') in ('assistant_native_source_review',None) and 'pixel_box' not in r,
        'ambiguous_side_direct_points_nearest_lower_bound':lambda r:r['role']=='fit' and len(r.get('foot_candidates',[r['foot']]))==2 and r.get('source_kind')=='assistant_native_source_review' and 'pixel_box' not in r,
        'fixed_side_flow':lambda r:r.get('source_kind')=='adjacent_source_flow' and len(r.get('foot_candidates',[r['foot']]))==1}
    for condition,allowed in conditions.items():
        use=np.array([allowed(r) for r in rows]);results[condition]={name:stat(values[use]) for name,values in scores.items()}
    if extended:
        windows=json.loads((WORK/'named_method.json').read_text('utf8'))['windows'];held=np.zeros(len(rows),bool)
        seconds=np.array([r['pts']/12800 for r in rows])
        for a,b in windows:held|=(seconds>=a-1e-8)&(seconds<=b+1e-8)
        for condition,allowed in conditions.items():
            use=held&np.array([allowed(r) for r in rows]);results['withheld_'+condition]={name:stat(values[use]) for name,values in scores.items()}
    use=np.array([conditions['fixed_side_direct_material_points'](r) for r in rows]);results['by_semantic']={}
    for k in FEATURES:
        ix=use&np.array([r['feature']==k for r in rows]);results['by_semantic'][k]={name:stat(values[ix]) for name,values in scores.items()}
    write(WORK/('named_material_comparison.json' if extended else 'named_material_check.json'),dict(ledger=str(path),methods='Rolled native camera, true deformed collar and same named endpoints. An unspecified physical side yields only a nearest-side lower bound. Legacy measurements may have been used by an ancestor.',scores=results))
if __name__=='__main__':run('--compare' in sys.argv)
