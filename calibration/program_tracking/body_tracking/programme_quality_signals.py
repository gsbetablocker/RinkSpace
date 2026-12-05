"""Paired continuous-time action and material checks on a common skating clock."""
import numpy as np
from .paired_kinematics import quarter_clock,sagittal_bend
from .programme_boot_ground import rendered_clearance_points


def signals(m,events):
    t=quarter_clock(m.times);n=len(t);shell,steel=rendered_clearance_points(m.packet)
    z=[];body=[];ends=[];wrists=[];knees=[];com=[];holding=[];stance=[];side=[];chord=[]
    for k in range(0,n,160):
        s=m(t[k:k+160]);j=s['joints'];r=s['rotations'];g=s['skates'];ar=r[:,[7,8]];a=j[:,[7,8]]
        z.append(np.stack([a[:,:,2]+np.einsum('nsj,svj->nsv',ar[:,:,2],v).min(2) for v in (steel,shell)],axis=1));com.append(s['com'])
        body.append(np.einsum('nji,nkj->nki',r[:,0],j[:,[4,5,7,8,18,19,20,21]]-j[:,0,None]));ends.append(g[:,:,3:]);wrists.append(j[:,[20,21]])
        knees.append(sagittal_bend(j[:,4:6]-j[:,1:3],j[:,7:9]-j[:,4:6],r[:,1:3,:,0]))
        # Hand to free boot/steel proximity is a relative guard, not a fabricated exact grasp.
        tips=j[:,[20,21,27,30,33,36,39,42,45,48,51,54]]
        holding.append(np.linalg.norm(tips[:,:,None,None]-g[:,None],axis=-1).min(axis=(1,3)))
        chord.append(g[:,:,5,:2]-g[:,:,3,:2]);stance.append(g[:,:,4,2]);side.append(g[:,:,4,:2]);
    z,body,ends,wrists,knees,com,holding,chord,stance,side=map(np.concatenate,(z,body,ends,wrists,knees,com,holding,chord,stance,side))
    def deriv(x):return np.gradient(x,t,axis=0,edge_order=2)
    def norm(x):return np.linalg.norm(x,axis=-1)
    # Relative motion in the pelvis frame does not penalise a steady pirouette as a bad twitch.
    rel_acc=norm(deriv(deriv(body)));rail_speed=norm(deriv(ends));hspeed=norm(deriv(wrists));yaw=np.arctan2(chord[:,:,1],chord[:,:,0]);direction=chord/np.maximum(norm(chord)[:,:,None],1e-10)
    horizontal=deriv(side);slip=abs(horizontal[:,:,0]*direction[:,:,1]-horizontal[:,:,1]*direction[:,:,0]);hold=np.zeros((n,2),bool);grasp=np.zeros_like(hold)
    for h in events.get('spin_holds',[])+events.get('landing_support',[]):
        a,b=h['range'];s=('left','right').index(h.get('support',h.get('side')));ix=(t>=a)&(t<=b);hold[ix,s]=True
        if h.get('grasp'):grasp[ix,1-s]=True
    az=np.full((n,2),np.nan);ix=np.flatnonzero(hold.any(1));
    for k in range(0,len(ix),200):
        ids=ix[k:k+200];u=t[ids];az[ids,0]=m.com_acceleration(u)[:,2];az[ids,1]=az[ids,0]
        kk=ids[ids%4==0];kk=kk[kk>0]
        if len(kk):az[kk,1]=m.com_acceleration(np.nextafter(t[kk],-np.inf))[:,2]
    return dict(t=t,z=z,knees=knees,rail_speed=rail_speed,arm_speed=hspeed,turn_frame_acc=rel_acc,
                hold=hold,grasp=grasp,hand_gap=holding,az=az,slip=slip,middle_z=stance,yaw=yaw,chord=norm(chord),com=com)


def physical_guard(a,b,lo,hi,eligible) -> dict:
    ids=np.arange(4*lo,min(4*hi,len(a['t'])));ids=ids[eligible[ids//4]];why=[];out={}
    if not len(ids):return dict(veto=['no_evaluable_time'],gain_mm=0.,measures={})
    for k,p in enumerate(('steel','shell')):
        y,x=[s['z'][ids,k] for s in (a,b)];old=y<-.02;new=x<-.02
        newly=int(np.sum(~old&new));under=float(np.max(np.maximum(-x,0)-np.maximum(-y,0)))
        if newly or under>.004:why.append('new_or_deeper_'+p)
        out[p]=dict(before_20mm=int(old.any(1).sum()),after_20mm=int(new.any(1).sum()),new_foot_samples=newly,worst_added_depth_m=under,before_min_m=float(y.min()),after_min_m=float(x.min()))
    # Do not hide a new supported COM spike behind another bad moment in this block.
    hold=a['hold'][ids];h=hold.any(1)
    if h.any():
        x,y=[s['az'][ids[h]] for s in (a,b)];deficit=np.maximum(-9.80665-y,0)-np.maximum(-9.80665-x,0)
        out['support_az']=dict(before_min=float(x.min()),after_min=float(y.min()),new_excess=float(deficit.max()))
        if deficit.max()>.45:why.append('supported_COM_impulse')
        for field,tol,absolute in [('slip',.30,False),('middle_z',.018,True)]:
            x,y=[s[field][ids][hold] for s in (a,b)];
            if absolute:x,y=abs(x),abs(y)
            out['support_'+field+'_max_increase']=float(np.max(y-x))
            if np.max(y-x)>tol:why.append('support_'+field)
        for foot in range(2):
            on=hold[:,foot]&(a['chord'][ids,foot]>.05)&(b['chord'][ids,foot]>.05)
            if on.any():
                d=np.angle(np.exp(1j*(b['yaw'][ids[on],foot]-a['yaw'][ids[on],foot])))
                if np.max(np.abs(d))>np.deg2rad(22):why.append('stance_heading')
    grip=a['grasp'][ids]
    if grip.any():
        x,y=[s['hand_gap'][ids][grip] for s in (a,b)];out['grasp_added_gap_m']=float((y-x).max())
        if (y-x).max()>.012:why.append('hand_free_skate_grasp')
    for key,tol_abs,tol_tail in [('rail_speed',1.25,.65),('arm_speed',1.9,.95),('turn_frame_acc',28.,9.)]:
        x,y=[s[key][ids] for s in (a,b)];peak=float(np.max(y-np.maximum(x,np.percentile(x,95,axis=0))));tail=float(np.max(np.percentile(y,95,axis=0)-np.percentile(x,95,axis=0)))
        out[key]=dict(increase_over_local_tail=peak,p95_change=tail)
        if peak>tol_abs or tail>tol_tail:why.append(key+'_tail')
    x,y=[s['knees'][ids] for s in (a,b)];bad=np.maximum(-y-10,0)-np.maximum(-x-10,0)
    if not np.isfinite(bad).all() or bad.max()>2:why.append('knee_reversal')
    # A conservative leg-order screen away from near-coincident ankles is a separate final check.
    gain=[1000*(np.maximum(0,-a['z'][ids,k]).max()-np.maximum(0,-b['z'][ids,k]).max()) for k in (0,1)]
    return dict(veto=why,gain_mm=float(max(gain)),measures=out)
