"""Calculate COM observables from each fitted conditional support history on the native time axis."""
import sys,numpy as np
from runner_image_review import ROOT,WORK,write,read_json
from joint_validation import JUMPS
from fit_transitions import bind,prepared
from calibration.program_tracking.body_tracking.continuous_physics import ContinuousMassGeometry
from calibration.program_tracking.body_tracking.skate_physics import fk_state
from calibration.program_tracking.body_tracking.blade_trajectory import BladeTrajectory
def run(name):
    output={tag:[] for tag,_,_ in JUMPS}
    for branch,suffix in enumerate(['','_alt1','_alt2']):
        p=WORK/(name+suffix);ref,*_=bind(prepared,p/'source.json',p/'candidate.npz')
        fn=BladeTrajectory(p/'trajectory.npz');mass=ContinuousMassGeometry(ref)
        with np.load(p/'modes.npz') as z:pts=z['pts'];state=z['decision']
        t=pts/12800
        with np.load(WORK/(name+'_whole.npz')) as z:reference=z['clear_cm']
        fixed=np.load(WORK/name/'modes.npz')['source_fixed']
        residual=np.percentile(np.abs(reference[fixed]),95)
        for tag,aa,bb in JUMPS:
            k=np.abs(t-(aa+bb)/2).argmin();lo=hi=k
            while lo>0 and state[lo-1]==0:lo-=1
            while hi+1<len(pts) and state[hi+1]==0:hi+=1
            if state[k]!=0 or t[hi]-t[lo]>1.45:
                output[tag].append(dict(branch=branch,qualified=False,reason='No bounded air path'));continue
            take=t[[lo-1,lo]];land=t[[hi,hi+1]]
            grid=np.arange(round(take[0]*400),round(land[1]*400)+1)/400
            fk=fk_state(ref,ref.at(grid-t[0]),np.zeros((len(grid),69)))
            com=mass.com(mass.from_pose(fk)[0]);steel=fn(np.array([take[0],land[1]]))['lowest_steel_m'][:,:,2]*100
            foot=np.array([[0,0],[1,0],[0,1],[1,1]],bool)[state[[lo-1,hi+1]]]
            gap=[float(abs(v[m]).max()) for v,m in zip(steel,foot)]
            def measures(i,j):
                return [max(com[i:j+1,2])-com[i,2],np.linalg.norm(com[j,:2]-com[i,:2]),grid[j]-grid[i]]
            vals=np.array([measures(i,j) for i in range(9) for j in range(len(grid)-9,len(grid))])
            # Estimate the free-flight parabola from the interior of this trajectory.
            # Test its extrapolation to either end; neither contact label enters the
            # fitted gravity, linear horizontal velocity, or endpoint differences.
            mid=(take.mean()+land.mean())/2
            u=grid-mid;core=abs(u)<.26*(land.mean()-take.mean())
            design=np.column_stack([np.ones(len(u)),u]);adjust=com.copy();adjust[:,2]+=.5*9.80665*u*u
            affine=np.linalg.lstsq(design[core],adjust[core],rcond=None)[0]
            estimate=design@affine
            diff=(adjust-estimate)*100
            flight=(grid>=take.mean())&(grid<=land.mean())
            def coast(i,j):
                dt=u[j]-u[i];vz=affine[1,2]-9.80665*u[i]
                apex=np.clip(vz/9.80665,0,dt)
                return [float(vz*apex-.5*9.80665*apex**2),float(dt*np.linalg.norm(affine[1,:2])),float(dt)]
            coast_values=np.array([coast(i,j) for i in range(9) for j in range(len(grid)-9,len(grid))])
            dynamics=dict(core_sample_count=int(core.sum()),core_velocity_at_middle_mps=affine[1].tolist(),
                extrapolated_midpoint=coast(4,len(grid)-5),extrapolated_range=np.stack([coast_values.min(0),coast_values.max(0)],1).tolist(),full_horizontal_rms_cm=float(np.sqrt((diff[flight,:2]**2).sum(1).mean())),
                full_vertical_rms_cm=float(np.sqrt((diff[flight,2]**2).mean())),take_xyz_cm=diff[4].tolist(),land_xyz_cm=diff[-5].tolist(),
                measurement='Fixed terrestrial g with affine XY, fitted in the central 52% of the conditional interval, then evaluated at both edge midpoints; same trajectory and camera.')
            # Relative plane heights and the world COM are evaluated in double precision.
            # Include cancellation error at the actual world-coordinate scale when comparing to a near-zero residual.
            roundoff_cm=float(64*np.finfo(com.dtype).eps*100*max(1.,np.abs(com).max()))
            output[tag].append(dict(branch=branch,take=take.tolist(),land=land.tolist(),
                midpoint=measures(4,len(grid)-5),range=np.stack([vals.min(0),vals.max(0)],1).tolist(),
                contact_gap_cm=gap,reference_95_cm=float(residual),roundoff_cm=roundoff_cm,qualified=bool(max(gap)<=residual+roundoff_cm),
                ballistic_extrapolation=dynamics,interpretation='Conditional fit. Brackets are adjacent native exposures, not a statistical confidence interval. Qualified means only the conditional blade-to-plane residual is within the ordinary contact-fit P95. This geometric property may be enforced by the model and does not establish source timing.'))
    write(ROOT/(name+'_jumps.json'),dict(fields=['COM rise m','COM horizontal displacement m','air seconds'],jumps=output))
if __name__=='__main__':run(sys.argv[1])
