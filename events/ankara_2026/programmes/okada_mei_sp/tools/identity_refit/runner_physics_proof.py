"""Check original-time glide clearances, human joint domains, body COM and the actual exported shoe."""
import sys,numpy as np
from runner_image_review import WORK,ROOT,read_json,write,digest
from joint_validation import stat
from calibration.program_tracking.body_tracking.blade_trajectory import BladeTrajectory
from calibration.program_tracking.body_tracking.programme_joint_limits import authored_bases,angles_joint,NAMES,JOINTS
from calibration.program_tracking.body_tracking.anatomical_chart import JointChart,JointEnvelope
from fit_transitions import bind,prepared
def run(name):
    p=WORK/name;fn=BladeTrajectory(p/'trajectory.npz');t0=160.40;t1=160.94
    source=np.arange(round(t0*400),round(t1*400)+1)/400
    fns=[BladeTrajectory(WORK/v/'trajectory.npz') for v in ['named_delivery','mounted_delivery',name]]
    curves=[m(source)['lowest_steel_m'][:,0,2]*100 for m in fns]
    target=np.searchsorted(source,160.68)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.family']='Microsoft YaHei';fig,ax=plt.subplots(figsize=(7,3.2),constrained_layout=True)
    for y,label,color in zip([curves[0],curves[-1]],['此前模型','当前模型'],['#a35135','#197888']):ax.plot(source,y,label=label,color=color,linewidth=2)
    ax.axhline(0,c='black',lw=.7);ax.legend(frameon=False);ax.set(xlabel='原片时间（秒）',ylabel='左脚最低钢点距冰面（厘米）',title='02:40 旋转支撑 · 连续三维刀轨');ax.ticklabel_format(useOffset=False)
    fig.savefig(ROOT/(name+'_spin.png'),dpi=155);plt.close(fig)
    proof=dict(spin_at_160_68_cm=[float(a[target]) for a in curves],spin_interval=[t0,t1],spin_minmax_cm=[[float(y.min()),float(y.max())] for y in curves])
    ref,*_=bind(prepared,p/'source.json',p/'candidate.npz')
    cfg=read_json(ref.source_document['programme_structure']['policy']);b=authored_bases(ref.body.J)
    with np.load(p/'result.npz') as z:
        R=z['native_body_local_R_mid'];pts=z['source_pts'];cavity=z['foot_cavity_max_violation_m_mid']
    # Exported local arrays include either the root or only its 21 descendants, as declared by shape.
    if R.shape[1]==21:local=R[:,JOINTS-1]
    elif R.shape[1]==22:local=R[:,JOINTS]
    else:raise ValueError(R.shape)
    rest=np.broadcast_to(np.eye(3),b.shape).copy()
    # Local joint flexion is compared to the registered clinical-neutral-free model bounds.
    chart=JointChart(rest,b,np.zeros((len(pts),len(JOINTS))));a=chart.evaluate(local)
    report={}
    for j,k in enumerate(NAMES):
        settings=cfg['envelopes'][k.split('_')[-1]]
        e=JointEnvelope(*np.deg2rad(settings['flex_degrees']),np.deg2rad(settings['flex_grid_degrees']),np.deg2rad(settings['swing_axes_degrees']),*np.deg2rad(settings['scale_degrees']),cfg['provenance'])
        aj=angles_joint(a,j);good=~(aj.singular|aj.outside_branch)
        from calibration.program_tracking.body_tracking.anatomical_chart import JointAngles
        usable=JointAngles(aj.twist[good],aj.swing_vector[good],aj.swing[good],aj.singular[good],aj.outside_branch[good])
        excess=e.signed_residual(usable).max(-1)
        mx=np.argmax(excess);report[k]=dict(valid=int(good.sum()),outside=int((excess>1e-8).sum()),peak=float(max(0,excess[mx])),source_seconds=float(pts[np.flatnonzero(good)[mx]]/12800))
    proof.update(joint_domain=report,foot_cavity_cm=stat(cavity*100),candidate=digest(p/'candidate.npz'))
    write(ROOT/(name+'_physics.json'),proof);print(proof['spin_at_160_68_cm'],proof['foot_cavity_cm'],flush=True)
if __name__=='__main__':run(sys.argv[1])
