"""Check local convergence of the frozen objective under a missing-shoes observation pattern."""
from pathlib import Path
import numpy as np,torch
from scipy.spatial.transform import Rotation
from joint_programme import T,array,log
from joint_occlusion_test import VisibleProximal
from joint_hypotheses import initialise_grip
from joint_workflow import verify_frozen
from joint_evidence import WORK,digest,write
from joint_validation import evaluate
from calibration.program_tracking.body_tracking.absolute_motion_state import curve_from_packet

def run():
    verify_frozen();target=WORK/'body_visible_converged';target.mkdir(exist_ok=True)
    method=dict(method_sha256=digest(__file__),fixed_objective=digest(Path(__file__).with_name('joint_programme.py')),
        change='Continue the identical missing-shoes observation objective with a line search over only the controls touching the protected interval; same first derivative terms, source weights and priors.',
        stop='Up to 12 batches of 15 quasi-Newton iterations with strong Wolfe line search; stop after two successive relative improvements below 1e-5; choose solely by training objective.')
    write(target/'method.json',method)
    fit=VisibleProximal('blind');fit.mode=target.name;fit.out=target;initialise_grip(fit)
    with np.load(WORK/'body_visible/candidate.npz') as z:start=curve_from_packet(z)
    d=np.concatenate([((start.position_controls-fit.curve.position_controls)/.15)[:,None,:],
        Rotation.from_matrix((fit.curve.rotation_controls.transpose(0,1,3,2)@start.rotation_controls).reshape(-1,3,3)).as_rotvec().reshape(len(fit.p),22,3)],axis=1)
    with torch.no_grad():fit.delta.copy_(T(d))
    ids=array(fit.idx);active=np.zeros(len(d),bool);active[np.unique(ids[fit.hidden])]=True
    fit.delta.register_hook(lambda grad:grad*T(active[:,None,None]))
    touched=active[ids].any(1);blocks=[]
    for a in range(0,fit.n,768):
        b=min(a+768,fit.n);lo=max(0,a-2)
        if touched[lo:b].any():blocks.append((lo,b,(b-a)/fit.n))
    progress=[];small=0;fit.phase_update()
    for batch in range(12):
        opt=torch.optim.LBFGS([fit.delta],lr=1.,max_iter=15,history_size=9,line_search_fn='strong_wolfe',
            tolerance_grad=1e-7,tolerance_change=1e-9)
        def value(backward):
            total=0.
            if backward:opt.zero_grad()
            for a,b,w in blocks:
                v=sum(fit.loss(a,b).values())*w
                if backward:v.backward()
                total+=float(v.detach())
            v=fit.regularizer()
            if backward:v.backward()
            return total+float(v.detach())
        fit.phase_update()
        with torch.no_grad():before=value(False)
        old=fit.delta.detach().clone();opt.step(lambda:value(True))
        with torch.no_grad():after=value(False)
        if not np.isfinite(after) or after>before:
            with torch.no_grad():fit.delta.copy_(old)
            after=before
        improvement=(before-after)/max(1,abs(before));progress.append([batch,before,after,improvement])
        log('frozen_objective_convergence',batch=batch,before=before,after=after)
        small=small+1 if improvement<1e-5 else 0
        if small==2:break
    write(target/'convergence.json',dict(batches=progress,source='permitted proximal observations; target feet unavailable'))
    fit.run(0);del fit
    evaluate(target.name,'held')
if __name__=='__main__':run()
