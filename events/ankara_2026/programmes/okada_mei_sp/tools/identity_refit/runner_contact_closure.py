"""Close the remaining blade-height residual with the same continuous whole-body translation."""
import numpy as np
from scipy.sparse import diags,eye
from scipy.sparse.linalg import splu
from calibration.program_tracking.body_tracking.absolute_motion_curve import AbsoluteMotionCurve

def close(curve,B,free,clock,shots,grid_i,grid_j,stance,use,height,source,state,ratio):
    # At fixed pose, a vertical translation of the whole athlete changes both skate
    # clearances by exactly that translation. Solve for continuous spline coefficients
    # in metres. Unconstrained flight samples anchor the solution to the observed COM.
    foot=stance.sum(1);active=use & (foot>0)
    minheight=np.min(height,axis=1);z=np.zeros(len(clock))
    # Where two contacts are named, seat the lower one first. The archived difference
    # between their heights remains evidence against an incompatible dual-contact path.
    contact_min=np.min(np.where(stance,height,np.inf),axis=1)
    z[active]=-contact_min[active]
    z[use]=np.maximum(z[use],-minheight[use])
    weight=np.where(active,8.,np.where(use&(minheight<0),5.,1.4))
    A=B[:,free].tocsr();D=diags([1.,-2.,1.],[0,1,2],shape=(B.shape[1]-2,B.shape[1])).tocsr()[:,free]
    WA=A.multiply(weight[:,None]);normal=(A.T@WA+1.2*D.T@D+eye(A.shape[1])*.024).tocsc()
    solver=splu(normal);corr=solver.solve(WA.T@z)
    events=[]
    for left,right in [(47.95,48.9),(49.36,50.24),(77.50,78.40),(117.04,117.99)]:
        for f in np.flatnonzero((source>=left)&(source<=right)&(state!=0)&(np.r_[False,state[:-1]==0]|np.r_[state[1:]==0,False])):
            ix=8*f
            if active[ix] and abs(z[ix])<.035:events.append(ix)
    if events:
        S=A[events].toarray();dual=solver.solve(S.T);rhs=z[events]-S@corr
        corr+=dual@np.linalg.lstsq(S@dual,rhs,rcond=1e-10)[0]
    pos=curve.position_controls.copy();pos[free,2]+=corr/ratio
    corrected=AbsoluteMotionCurve(curve.knots,pos,curve.rotation_controls,curve.edge_reference_quaternion)
    dz=A@corr
    report=dict(event_seconds=clock[events].tolist(),event_residual_after_m=(dz[events]-z[events]).tolist(),
        vertical_displacement_m=np.percentile(abs(dz),[50,95,99,100]).tolist(),
        maximum_displacement_in_free_flight_m=float(abs(dz[use&(foot==0)]).max()),
        method='Continuous global translation solved in native source coordinates after articulated contact; exact linear contact equations at qualified single-air transitions, with all free-flight positions anchoring the correction.')
    return corrected,report
