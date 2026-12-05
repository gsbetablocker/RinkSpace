"""Fit the anatomical chains through a hand-to-ice step and the high free-leg arc."""
import json
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import maximum_filter1d
from scipy.spatial.transform import Rotation,Slerp
from .programme_world_fit import calibration
from .programme_world_motion import ProgrammeMotion,quat_matrices,make_quat,evaluate_fk
from .programme_native_repair import leg_start
from .programme_seed import write_packet,log
from .action_clip_input import _sha256


def extended_ankle(hip,ankle,reach,camera,turn):
    """Intersect the measured ankle ray with the source-supported leg reach."""
    ray=ankle-camera;ray/=np.linalg.norm(ray,axis=1,keepdims=True).clip(.001)
    depth=((hip-camera)*ray).sum(1)
    miss=hip-camera-ray*depth[:,None]
    dist=np.sqrt(np.maximum(reach**2-(miss*miss).sum(1),0))
    two=camera[:,None]+ray[:,None]*(depth[:,None]+dist[:,None]*[-1,1])[:,:,None]
    corot=np.einsum('nij,nkj->nki',turn,two-hip[:,None])
    prior=np.sum((two-ankle[:,None])**2,2)/.28**2
    best=prior[0];back=np.zeros((len(two),2),int)
    for i in range(1,len(two)):
        drift=corot[i-1,:,None]-corot[i,None,:]
        cost=best[:,None]+np.sum(drift*drift,2)/.021**2
        back[i]=cost.argmin(0);best=cost.min(0)+prior[i]
    choice=np.zeros(len(two),int);choice[-1]=best.argmin()
    for i in range(len(two)-1,0,-1):choice[i-1]=back[i,choice[i]]
    return two[np.arange(len(two)),choice]


def fit(reg,out,path,details,version,*,additional=(),surface_references=()):
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix,matrix_to_axis_angle
    rec,pts,names,cam=calibration(reg);fn=ProgrammeMotion(path);pack=fn.packet;scale=cam.info['metres_per_scene_unit']
    actions=[]
    sit_evidence=[]
    for evidence in (details,*additional):
        data=json.loads(evidence.read_text(encoding='utf8'))
        if data['source_sha256']!=rec['source']['sha256']:raise ValueError('Wrong native movement photographs')
        actions.extend(data['actions'])
        if any(action.get('form')=='sit_turn' for action in data['actions']):
            sit_evidence.append(_sha256(evidence))
    p=pack['pelvis_world_m'];mat=quat_matrices(pack['local_quaternion']);final=mat.copy();root=p.copy()
    with np.load(path.parent/(path.stem+'_phase.npz')) as z:phases=dict(z)
    native=[];shoes=[]
    for name in names:
        with np.load(path.with_suffix('')/(name+'.npz')) as z:native.append(z['joint55_uv']);shoes.append(z['skate6_uv'])
    native=np.concatenate(native);shoes=np.concatenate(shoes)
    def T(x):return torch.as_tensor(x,dtype=torch.float32,device='cuda')
    mount=pack['mount_local_m'];parent=pack['parents'];rest=pack['rest'];old=evaluate_fk(p,mat,pack,mount)
    labels=['pelvis','head','left_knee','right_knee','left_wrist','right_wrist','left_boot','right_boot']
    bone=[0,15,4,5,20,21]
    for action in actions:
        support=int(action['support']=='right')
        sit=action.get('form')=='sit_turn'
        spin=sit or action.get('form') in ('bent_camel','extended_turn','front_catch','turning_transition','back_catch')
        flying=action.get('form')=='flying_entry'
        a,b=action['range'];ii=np.flatnonzero((fn.times>a-.25)&(fn.times<b+.25));t=fn.times[ii];n=len(ii)
        taper=np.clip(np.minimum(t-a+.22,b+.22-t)/.22,0,1);taper=taper*taper*(3-2*taper)
        yaw=np.zeros(n)
        if spin:
            yaw=phases['phase'][ii].copy()
            if 'source_turn_interval' in action:
                u,v=action['source_turn_interval'];rate=2*np.pi/(v-u)
                remain=np.isfinite(yaw)
                pivot=np.where(remain)[0][-1] if remain.any() else 0
                angle=yaw[pivot] if remain.any() else 0.
                yaw[~remain]=angle+rate*(t[~remain]-t[pivot])
                ii_phase=(t>=a)&(t<=b)
                phases['phase'][ii[ii_phase]]=yaw[ii_phase]
            good=np.isfinite(yaw)
            if not good.any():raise ValueError('No source rotation phase for turning action')
            yaw=np.interp(t,t[good],yaw[good])
        turn_matrix=Rotation.from_rotvec(np.stack((0*yaw,0*yaw,-yaw),1)).as_matrix()
        turn=T(turn_matrix)
        boot_weights=np.array([.12,.44,.44]) if sit else np.full(3,1/3)
        boot_weights_t=T(boot_weights)[None,None,:,None]
        uv0=np.concatenate((native[ii][:,bone],np.einsum('nfkc,k->nfc',shoes[ii,:,:3],boot_weights)),1)
        target=uv0.copy();weight=np.zeros((n,len(labels)))
        for k,label in enumerate(labels):
            seen=[(r['pts']/12800,r['uv'][label]) for r in action['rows'] if label in r['uv']]
            if len(seen)<2:continue
            ts,xy=map(np.array,zip(*seen))
            # A straight chord between widely spaced views cuts across the spin.
            # Transmit only the observed correction to the already turning model.
            relative_motion=(spin and not sit) or flying
            interp=xy-uv0[np.searchsorted(t,ts-1e-7),k] if relative_motion else xy
            obs=PchipInterpolator(ts,interp,extrapolate=False)(t)+(uv0[:,k] if relative_motion else 0)
            valid=np.isfinite(obs).all(1);dist=np.min(abs(t[:,None]-ts),axis=1)
            target[valid,k]=obs[valid]
            weight[valid,k]=np.maximum(0 if spin else .07,1-dist[valid]/(.065 if spin else .16 if 'boot' in label else .11))
            if sit:
                weight[valid,k]=np.clip(1-dist[valid]/.16,.50,1.)
        if sit:
            # Follow the identified support/free shoes through every pass.
            # A detector can put both knees on the near leg in an end view.
            photo=[]
            for name in names:
                with np.load(out/'subject_review'/(name+'_limbs.npz')) as z:
                    if str(z['source_sha256'])!=rec['source']['sha256']:
                        raise ValueError('Different source for bent-knee observations')
                    photo.extend(z['whole'])
            photo=np.asarray(photo)[ii]
            inside=(t>=a)&(t<=b)
            ankle_uv=T(np.nan_to_num(photo[:,15:17,:2]))
            ankle_conf=np.zeros((n,2))
            for side in (0,1):
                foot=photo[:,15+side];knee=photo[:,13+side]
                diff=np.linalg.norm(foot[:,:2]-target[:,6+side],axis=1)
                other=np.linalg.norm(foot[:,:2]-target[:,7-side],axis=1)
                unique=np.clip((other-diff+24)/60,.12,1.)
                ankle_conf[:,side]=np.nan_to_num(inside*unique*np.clip((foot[:,2]-1.6)/2,0,1)/(1+(diff/78.)**4))
                weight[:,2+side]=inside*unique*np.clip((knee[:,2]-1.6)/2,0,1)/(1+(diff/78.)**4)
                target[:,2+side]=np.nan_to_num(knee[:,:2])
            ankle_conf=T(ankle_conf)
            # The pelvis can orbit the planted foot. In side view the old
            # fit sometimes put both hip pivots outside the athlete's dress.
            trunk_ids=[5,6,11,12]
            trunk_uv=T(np.nan_to_num(photo[:,trunk_ids,:2]))
            trunk_conf=T(inside[:,None]*np.nan_to_num(np.clip((photo[:,trunk_ids,2]-1.3)/2.,0.,1.)))
            arm_uv=T(np.nan_to_num(photo[:,7:11,:2]))
            arm_conf=inside[:,None]*np.nan_to_num(np.clip((photo[:,7:11,2]-1.5)/2.,0.,1.))
            old_arm_residual=np.linalg.norm(native[ii,18:22]-np.nan_to_num(photo[:,7:11,:2]),axis=-1)
            arm_anchor=T(1-arm_conf*np.clip((old_arm_residual-12)/36,0.,1.))
            arm_conf=T(arm_conf)
        # Interpolate out the wrong limb identity before choosing a new bend plane.
        bad=(np.linalg.norm(target[:,-1]-uv0[:,-1],axis=1)>48)&(weight[:,-1]>.15)
        bad=maximum_filter1d(bad.astype(int),3,mode='nearest').astype(bool)
        loc=mat[ii].copy()
        for group in ([] if sit else np.split(np.flatnonzero(bad),np.flatnonzero(np.diff(np.flatnonzero(bad))>1)+1)):
            if not len(group):continue
            u=max(0,group[0]-1);v=min(n-1,group[-1]+1)
            for h in range(22):
                loc[group,h]=Slerp([t[u],t[v]],Rotation.from_matrix(mat[ii[[u,v]],h]))(t[group]).as_matrix()
        state=evaluate_fk(p[ii],loc,pack,mount)
        desired=state[2][:,:,:3].mean(2).copy();strength=np.zeros((n,2))
        for foot in (0,1):
            old_boot=old[2][ii,foot,:3].mean(1)
            _,J=cam.with_jacobian(old_boot[:,None]/scale,ii);J=J[:,0]/scale
            lifted=old_boot+(np.linalg.pinv(J)@(target[:,6+foot]-uv0[:,6+foot])[:,:,None]).squeeze(-1)
            strength[:,foot]=np.clip(weight[:,6+foot]*2,0,1)
            desired[:,foot]=lifted
        straight=action.get('form')=='extended_turn'
        if straight:
            foot=1-support;hip=state[0][:,1+foot];knee=state[0][:,4+foot];ankle=state[0][:,7+foot]
            length=np.linalg.norm(knee-hip,axis=1)+np.linalg.norm(ankle-knee,axis=1)
            lever=state[2][:,foot,:3].mean(1)-ankle
            on_ray=extended_ankle(hip,desired[:,foot]-lever,.993*length,cam.midpoint['centre'][ii]*scale,turn_matrix)
            desired[:,foot]=(on_ray+lever)*taper[:,None]+desired[:,foot]*(1-taper[:,None])
            strength[:,foot]=np.maximum(strength[:,foot],taper)
        seed_ankle=loc[:,[7,8]].copy()
        loc=leg_start(loc,p[ii],pack,mount,desired,strength)
        if not sit:loc[bad,8]=seed_ankle[bad,1]
        nodes=np.concatenate((old[0][ii,:22],old[2][ii].reshape(n,12,3)),axis=1)
        native0=np.concatenate((native[ii,:22],shoes[ii].reshape(n,12,2)),axis=1)
        _,jac=cam.with_jacobian(nodes/scale,ii);J=T(jac/scale);origin=T(nodes-p[ii,None]);image0=T(native0)
        base=T(loc[:,:22]);goal=T(target);wt=T(weight);strength=T(taper)
        offsets=T(rest[1:22]-rest[parent[1:22]]);boot_local=T(mount)
        delta=torch.nn.Parameter(T(np.zeros((n,22,3))));dp=torch.nn.Parameter(T(np.zeros((n,3))))
        if sit or flying:
            mass_ids=pack['mass_ids'];mass=T(pack['mass_fraction']);offset=T(pack['mass_offsets'])
        if flying:
            from .programme_world_stability import momentum_cost
            start,end=action['air_range']
            air=np.flatnonzero((t>=start)&(t<=end))
            flight_time=T(t[air]-.5*(start+end))
            basis=torch.stack((torch.ones_like(flight_time),flight_time),1)
            linear=basis@torch.linalg.pinv(basis)
            gravity=flight_time[:,None].square()*T([0.,0.,.5*9.80665])
            left_before=T(np.clip((start-t)/.07,0,1));right_after=T(np.clip((t-end)/.07,0,1))
            inertia=T(pack['mass_inertia'])
            reference_com=T(old[3][ii]-p[ii])
        initial=np.arctan2(loc[:,[4,5],2,1],loc[:,[4,5],1,1]).clip(.005,2.85)
        if straight:initial[:,1-support]=np.minimum(initial[:,1-support],.25+2.65*(1-taper))
        flex=torch.nn.Parameter(T(initial));origin_flex=T(initial)
        node_weight=np.array([.16,.10,.10,.18,.05,.05,.18,.15,.01,.12,.12,.01,.12,.10,.10,.08,.08,.08,.05,.05,.03,.03]+[.58]*6+[.015]*6)
        if spin:
            node_weight[22:]=.16
            node_weight[22+6*support:28+6*support]=.65
        oldw=T(node_weight);timestep=T(cam.readout_times(ii))
        features={}
        for key in ('left_steel_ends','right_toe','right_colour_seam'):
            observed=[(r['pts']/12800,r[key]) for r in action['rows'] if key in r]
            if len(observed)<2:continue
            ts,xy=map(np.array,zip(*observed))
            dist=abs(t[:,None]-ts).min(1)
            active=((t>=ts[0])&(t<=ts[-1]))*np.exp(-(dist/.13)**2)
            features[key]=(T(PchipInterpolator(ts,xy)(np.clip(t,ts[0],ts[-1]))),T(active))
        start_p=T(p[ii]);rr=T(old[1][ii,0]);anchor=T(np.array([.55,.46,.46,.24,.25,.25,.21,.50,.55,.20,.30,.30,.26,.22,.22,.30,.58,.58,.5,.5,.42,.42]))
        opt=torch.optim.Adam([{'params':[delta,flex],'lr':.028},{'params':[dp],'lr':.008}])
        if sit:
            witnesses=[]
            for reference in surface_references:
                ref=ProgrammeMotion(reference)
                with np.load(reference.with_suffix('')/'surface_interior.npz') as z:
                    if str(z['parameter_sha256'])!=_sha256(reference) or str(ref.packet['source_sha256'])!=rec['source']['sha256']:
                        raise ValueError('Different motion or image source for skin contacts')
                    rows=z['frames']
                    use=(rows>=ii[0])&(rows<=ii[-1])&(z['gap']<-.012)
                    rows=rows[use];bones=z['joint'][use];offsets0=z['offset'][use];normals=z['normal'][use]
                if not len(rows):continue
                state=ref(ref.times[rows]);batch=np.arange(len(rows));rb=state['rotations'][batch[:,None],bones]
                points=state['joints'][batch[:,None],bones]+(rb@offsets0[:,:,:,None]).squeeze(-1)
                normal_world=(rb[:,1]@normals[:,:,None]).squeeze(-1)
                while (bones>=22).any():
                    bones=np.where(bones>=22,parent[bones],bones)
                inv=state['rotations'][batch[:,None],bones].transpose(0,1,3,2)
                lever=(inv@(points-state['joints'][batch[:,None],bones])[:,:,:,None]).squeeze(-1)
                normal=(inv[:,1]@normal_world[:,:,None]).squeeze(-1)
                witnesses.append((torch.as_tensor(rows-ii[0],device='cuda'),torch.as_tensor(bones,device='cuda'),T(lever),T(normal)))
        for iteration in range(540):
            r=base@axis_angle_to_matrix(delta)
            hinge=axis_angle_to_matrix(torch.stack((flex,0*flex,0*flex),2))
            r=torch.cat((r[:,:4],hinge,r[:,6:]),1)
            pos=[dp];mats=[r[:,0]]
            for k in range(1,22):
                h=parent[k];pos.append(pos[h]+(mats[h]@offsets[k-1]));mats.append(mats[h]@r[:,k])
            j=torch.stack(pos,1);R=torch.stack(mats,1)
            boots=j[:,[7,8],None]+(R[:,[7,8],None]@boot_local[:,:,:,None]).squeeze(-1)
            nd=torch.cat((j,boots.reshape(n,12,3)),1);shift=nd-origin
            dv=torch.cat((shift[1:2]-shift[:1],.5*(shift[2:]-shift[:-2]),shift[-1:]-shift[-2:-1]))/.02
            row=(image0[:,:,1]/1079-.5).clamp(-.5,.5)
            projected=image0+(J@(shift+dv*(row*timestep[:,None])[:,:,None])[:,:,:,None]).squeeze(-1)
            boot_uv=projected[:,22:].reshape(n,2,6,2)[:,:,:3]
            uv=torch.cat((projected[:,bone],(boot_uv*boot_weights_t).sum(2)),1)
            named=(torch.sqrt(1+(uv-goal).square().sum(2)/4.0**2)-1)
            ref=(torch.sqrt(1+(projected-image0).square().sum(2)/6.**2)-1)
            loss=(wt*named).sum()/wt.sum().clamp_min(1)*15+(oldw*ref).mean()*2
            parameters=torch.cat((delta.flatten(1),flex-origin_flex,dp*3),1)
            loss+=.7*((delta.square().sum(2)/anchor**2).mean()+dp.square().sum(1).mean()/(.19 if sit else .095)**2)
            rel=R[:,[4,5,7,8,16,17,18,19,20,21]].transpose(-1,-2)@R[:,:1]
            dq=matrix_to_axis_angle(rel[1:]@rel[:-1].transpose(-1,-2))
            loss+=.43*dq.square().sum(-1).mean()/.20**2
            loss+=(torch.diff(parameters,n=2,dim=0).square().sum(1).mean()/.105**2+
                  .4*torch.diff(parameters,dim=0).square().sum(1).mean()/.20**2)
            endpoints=torch.cat((j[:,[4,5,7,8,18,19,20,21]],boots[:,:,[3,5]].reshape(n,4,3)),1)
            moving=(turn[:,None]@(endpoints-dp[:,None])[:,:,:,None]).squeeze(-1)
            second=torch.diff(moving,n=2,dim=0);third=torch.diff(second,dim=0)
            loss+=2.0*(second.square().sum(-1).mean()/.011**2+third.square().sum(-1).mean()/.006**2)
            loss+=.16*torch.relu(second.norm(dim=-1)-.028).square().amax()/.015**2
            # Even coincident frame endpoints can loop in between when adjacent
            # joints make large opposite twists. Regularize the actual rotations.
            anatomical=r[:,[1,2,4,5,7,8,16,17,18,19,20,21]]
            rel_step=anatomical[1:]@anatomical[:-1].transpose(-1,-2)
            ident=torch.eye(3,device=r.device)
            speed_norm=(rel_step-ident).square().sum((-1,-2)).clamp_min(1e-12).sqrt()/2**.5
            loss+=.9*(speed_norm.square().mean()/.135**2+
                      torch.diff(rel_step,dim=0).square().sum((-1,-2)).mean()/(2*.066**2))
            loss+=.65*torch.relu(speed_norm-.32).square().amax()/.095**2
            if spin:
                base_head=turn@r[:,0]
                head_step=base_head[1:]@base_head[:-1].transpose(-1,-2)
                loss+=((head_step-ident).square().sum((-1,-2)).mean()/.18**2+
                       torch.diff(head_step,dim=0).square().sum((-1,-2)).mean()/.075**2)
                station=boots[:,support,4]+start_p
                advance=torch.diff(station,dim=0)
                loss+=(strength[1:]*torch.relu(advance.norm(dim=1)-.029).square()).mean()/.009**2
                loss+=torch.diff(advance,dim=0).square().sum(1).mean()/.008**2
            phase=(1-strength)**2
            loss+=(phase*parameters.square().sum(1)).mean()/.06**2
            reach=torch.linalg.vector_norm((rr.transpose(-1,-2)@dp[:,:,None]).squeeze(-1),dim=1)
            loss+=.4*torch.relu(reach-(.34 if sit else .13)).square().mean()/.025**2
            floor0=(boots[:,support,3:,2]+start_p[:,None,2]).min(1).values
            if flying:
                minima=boots[:,:,3:,2].min(2).values+start_p[:,None,2]
                loss+=((left_before*torch.relu(minima[:,0].abs()-.045).square()+
                        right_after*torch.relu(minima[:,1].abs()-.045).square()).mean()/.024**2)
                centre=(mass[None,:,None]*(j[:,mass_ids]+(R[:,mass_ids]@offset[:,:,None]).squeeze(-1))).sum(1)
                loss+=(centre[air]-reference_com[air]).square().sum(1).mean()/.025**2
                flight=centre[air]+start_p[air]+gravity
                loss+=(flight-linear@flight).square().sum(1).mean()/.0035**2
                loss+=.65*momentum_cost(j,R,mass_ids,offset,mass,inertia,[air])
            else:
                loss+=torch.relu(floor0.abs()-.050).square().mean()/.021**2
            if 'touching_hand' in action:
                hand=20 if action['touching_hand']=='left' else 21
                palm=j[:,hand,2]+start_p[:,2]
                handmask=(goal[:,hand-16,1]-goal[:,6+support,1]).abs()<32
                loss+=(wt[:,hand-16]*handmask*torch.relu(palm.abs()-.145).square()).mean()/.048**2
                station=boots[:,support,4,:2]+start_p[:,:2]
                along=boots[:,support,5,:2]-boots[:,support,3,:2]
                along=torch.nn.functional.normalize(along[:-1]+along[1:],dim=1)
                slip=(torch.diff(station,dim=0)*torch.stack((-along[:,1],along[:,0]),1)).sum(1)
                loss+=(strength[1:]*torch.relu(slip.abs()-.007).square()).mean()/.007**2
            if 'left_steel_ends' in features:
                target_ends,seen=features['left_steel_ends']
                ends=projected[:,[25,27]]
                middle=(ends-target_ends).mean(1)
                chord=(ends[:,0]-ends[:,1])-(target_ends[:,0]-target_ends[:,1])
                loss+=(seen*(torch.sqrt(1+middle.square().sum(-1)/9)-1)).mean()*8
                loss+=(seen*(torch.sqrt(1+chord.square().sum(-1)/36)-1)).mean()*5
                # A gliding rocker may roll onto its front or back; constrain only
                # the large false pitch in this source-confirmed gliding step.
                vertical=(boots[:,0,3,2]-boots[:,0,5,2]).abs()
                loss+=(seen*torch.relu(vertical-.041).square()).mean()/.019**2
            if 'right_toe' in features:
                for key,point in [('right_toe',projected[:,29]),('right_colour_seam',.35*projected[:,28]+.65*projected[:,30]+.065*(projected[:,29]-projected[:,30]))]:
                    mark,seen=features[key]
                    loss+=(seen*(torch.sqrt(1+(point-mark).square().sum(-1)/36)-1)).mean()*2.5
            if action.get('form')=='bent_camel':
                # The native side views show an extended right support, left
                # thigh near horizontal and folded lower leg throughout this hold.
                body_z=j[:,:,2]+start_p[:,None,2]
                loss+=(strength*torch.relu(flex[:,support]-.19).square()).mean()/.105**2
                loss+=(strength*torch.relu((body_z[:,4]-body_z[:,1]).abs()-.085).square()).mean()/.045**2
                loss+=(strength*torch.relu((body_z[:,15]-body_z[:,0]).abs()-.155).square()).mean()/.07**2
            elif sit:
                # The support knee stays folded as the free skate sweeps
                # around it. Use the source knees to locate its bend plane.
                loss+=(strength*torch.relu(1.42-flex[:,support]).square()).mean()/.19**2
                ankle_error=projected[:,7:9]-ankle_uv
                loss+=1.5*(ankle_conf*(torch.sqrt(1+ankle_error.square().sum(-1)/7.**2)-1)).mean()
                trunk_error=projected[:,[16,17,1,2]]-trunk_uv
                loss+=5.*(trunk_conf*(torch.sqrt(1+trunk_error.square().sum(-1)/8.**2)-1)).mean()
                # Preserve the clear elbow and wrist trajectories while the
                # pelvis moves enough for the outstretched leg to reach.
                arm_error=projected[:,18:22]-image0[:,18:22]
                loss+=2.2*(arm_anchor*(torch.sqrt(1+arm_error.square().sum(-1)/2.5**2)-1)).mean()
                loss+=2.*(arm_conf*(torch.sqrt(1+(projected[:,18:22]-arm_uv).square().sum(-1)/7.**2)-1)).mean()
                loss+=2.5*(torch.sqrt(1+torch.diff(arm_error,dim=0).square().sum(-1)/1.4**2)-1).mean()
                for frames,bones,lever,normal in witnesses:
                    wr=R[frames[:,None],bones]
                    wp=j[frames[:,None],bones]+(wr@lever[:,:,:,None]).squeeze(-1)
                    wn=(wr[:,1]@normal[:,:,None]).squeeze(-1)
                    gap=((wp[:,0]-wp[:,1])*wn).sum(-1)
                    overlap=torch.relu(-.010-gap)
                    loss+=2.5*(overlap/.010).square().mean()+.28*(overlap/.018).square().amax()
                loss+=(strength*torch.relu(-.025-floor0).square()).mean()/.012**2
                loss+=(strength*torch.relu(floor0-.044).square()).mean()/.020**2
                rise=(boots[:,support,3,2]-boots[:,support,5,2]).abs()
                loss+=(strength*torch.relu(rise-.065).square()).mean()/.022**2
                centre=start_p+(mass[None,:,None]*(j[:,mass_ids]+(R[:,mass_ids]@offset[:,:,None]).squeeze(-1))).sum(1)
                loss+=.65*(torch.diff(centre,n=3,dim=0).square().sum(-1)*strength[2:-1]).mean()/.0024**2
                for lag in (1,2,3):
                    acc=(centre[2*lag:,2]-2*centre[lag:-lag,2]+centre[:-2*lag,2])/(.02*lag)**2
                    loss+=(strength[lag:-lag]*torch.relu(-9.80665-acc).square()).mean()/2.**2
            elif action.get('form') in ('extended_turn','front_catch'):
                loss+=(strength*torch.relu(flex[:,1-support]-.40).square()).mean()/.16**2
            if action.get('grasp'):
                wrists=j[:,[20,21]]
                # A grasp constrains the wrist to within hand length of the
                # shell. Which hand is visible changes through each revolution.
                gap=torch.cdist(wrists,boots[:,1-support,:3]).amin((1,2))
                loss+=(strength*torch.relu(gap-.14).square()).mean()/.043**2
            opt.zero_grad();loss.backward();opt.step()
            with torch.no_grad():
                flex.clamp_(.002,2.91)
                if straight: flex[:,1-support].clamp_(max=.25+2.66*(1-strength))
            if iteration in (220,365,465):
                for g in opt.param_groups:g['lr']*=.48
        Q=r.detach().cpu().numpy()
        # Join to precisely the parent state outside the continuous source interval.
        previous=final[ii,:22]
        change=Rotation.from_matrix((previous.transpose(0,1,3,2)@Q).reshape(-1,3,3)).as_rotvec().reshape(n,22,3)
        final[ii,:22]=previous@Rotation.from_rotvec((change*taper[:,None,None]).reshape(-1,3)).as_matrix().reshape(n,22,3,3)
        root[ii]=(1-taper[:,None])*root[ii]+taper[:,None]*(p[ii]+dp.detach().cpu().numpy())
    dest=path.parent/(version+'.npz')
    quat=make_quat(final)
    old_quat=pack['local_quaternion']
    changed=np.any(abs(final-mat)>2.e-10,axis=(2,3))
    quat=np.where((quat*old_quat).sum(-1,keepdims=True)<0,-quat,quat)
    quat=np.where(changed[:,:,None],quat,old_quat)
    quat[1:]*=np.cumprod(np.where((quat[1:]*quat[:-1]).sum(-1)<0,-1.,1.),axis=0)[:,:,None]
    packet=dict(pack,pelvis_world_m=root,local_quaternion=quat)
    if sit_evidence:
        packet['sit_motion_reads_sha256']=np.asarray(sit_evidence)
    write_packet(dest,**packet)
    write_packet(path.parent/(version+'_phase.npz'),**phases)
    log(out,'native_movement_refit',reads=sum(len(e['rows']) for e in actions),path=str(dest),sha256=_sha256(dest))
    return dest


def review_sit(reference, candidate, evidence):
    from .programme_world_player import dump

    notes = json.loads(evidence.read_text(encoding='utf8'))
    fn = ProgrammeMotion(candidate)
    if notes['source_sha256'] != str(fn.packet['source_sha256']):
        raise ValueError('Different source for the sit-spin checks')
    if 'sit_motion_reads_sha256' in fn.packet and _sha256(evidence) not in fn.packet['sit_motion_reads_sha256']:
        raise ValueError('Different sit-spin observations for this motion')
    fit_pts = {r['pts'] for action in notes['actions'] for r in action['rows']}
    checks = notes['checks']
    if any(r['pts'] in fit_pts for r in checks):
        raise ValueError('Sit-spin fitting exposure also listed for checking')
    rows = []
    for read in checks:
        for side,label in enumerate(('left_boot','right_boot')):
            row = dict(pts=read['pts'],source_s=read['pts']*notes['time_base'][0]/notes['time_base'][1],
                       foot=label,uv=read['uv'][label])
            for key,path in [('before',reference),('after',candidate)]:
                with np.load(path.with_suffix('')/(read['shot']+'.npz')) as shard:
                    i=int(np.searchsorted(shard['pts'],read['pts']))
                    if shard['pts'][i]!=read['pts'] or str(shard['source_sha256'])!=notes['source_sha256']:
                        raise ValueError('Wrong exposure for sit-spin image review')
                    center=np.array([.12,.44,.44])@shard['skate6_uv'][i,side,:3]
                    row[key+'_px']=float(np.linalg.norm(center-row['uv']))
            rows.append(row)
    def summary(k):
        values=[r[k+'_px'] for r in rows]
        return dict(n=len(values),median_px=float(np.median(values)),max_px=float(np.max(values)))
    result=dict(source_sha256=notes['source_sha256'],reference_sha256=_sha256(reference),parameter_sha256=_sha256(candidate),
                reads_sha256=_sha256(evidence),before=summary('before'),after=summary('after'),checks=rows)
    dump(candidate.with_suffix('')/'sit_motion_review.json',result)
    return result
