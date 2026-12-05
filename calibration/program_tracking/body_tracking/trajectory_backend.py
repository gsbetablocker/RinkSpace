"""Trajectory-first preparation/solve on the existing continuous body backend.

All states, attached shoes and factors use the same FK, native projection and
JointContactProblem. A missing FS ice plane removes invented ice rows only for
that scene; Ankara retains its finite ice objective.
"""
from pathlib import Path
from types import SimpleNamespace
from dataclasses import asdict
import argparse,copy,json,time,os
import numpy as np
from scipy.interpolate import BSpline
from scipy.spatial.transform import Rotation
from scipy.sparse import csr_matrix,vstack,hstack,diags
from scipy.sparse.linalg import lsmr
from . import BODY_SKATE_FIT_HELP
from .rebuild_prepare import load,digest
from .fullbody_round import write_json
from .body_clock import source_seconds,time_base
from .absolute_motion_curve import AbsoluteMotionCurve,clamped_cubic_knots,greville_times,_log
from .absolute_motion_state import absolute_reference,curve_metadata
from .action_integration import ClipReference
from .sequence_refit import SequenceJoint,SequenceActions
from .sequence_dynamics import TemporalContactFactors
from .skate_binding import SkateBinding
from .skate_template import SkateParameters
from .skate_checkpoint import checkpoint_identity,validate_curve_only_checkpoint
from .skate_run_policy import RunPolicy
from .continuous_motion_factors import ActualMotionFactors
from .continuous_physics import ContinuousMassGeometry,ConfirmedFlightFactors
from .spin_grasp_factors import SpinGraspFactors,tolerant_support_response
from .skate_physics import fk_state,batch_features,body_constraint_jacobian,NORMALIZATION
from .skate_contact import trapezoid_time_weights
from .body_execution import BodyExecution,BodyExecutionConfig
from .skate_delivery import export_candidate
from .programme_camera import ProgrammeCamera,StaticCropCamera
from .trajectory_probe import GROUPS,body_groups
from .weighted_blocks import block,verify
from .programme_action_factors import (action_policy, SourceTurnPath, ProgrammeRootTrust,
    choose_source_path_hypothesis, record_action_factors, action_direction_check)

class GripOnly(SpinGraspFactors):
    def continuous_support(self,x,jacobian):return np.empty(0),csr_matrix((0,self.problem.size))if jacobian else None,[]

class EpisodeSupport:
    """Finite source-gated support; either foot, multiple episodes, no locking."""
    def __init__(self,problem,document,*,episode=None):
        self.episode=episode
        self.mode='normal_runner' if episode is None else episode.get('contact_mode','normal_runner')
        self.confidence=1. if episode is None else float(episode.get('factor_reliability',1.))
        self.p=problem;self.ref=problem.reference;pts=self.ref.p['pts'];rows={}
        if self.ref.ice_plane_known:
            episodes = document.get('source_episode_review',{}).get('episodes',[]) if episode is None else [episode]
            for e in episodes:
                if e['kind']!='support_candidate'or e.get('foot')not in (0,1):continue
                ids=np.flatnonzero((pts>=e['start_pts'])&(pts<=e['end_pts_inclusive']))[::2]
                for i,w in zip(ids,trapezoid_time_weights(self.ref.times[ids],singleton_duration_s=.04)if len(ids)else[]):rows[i,e['foot']]=max(rows.get((i,e['foot']),0.),w)
        keys=sorted(rows);self.indices=np.array([k[0]for k in keys],int);self.feet=np.array([k[1]for k in keys],int);self.dt=np.array([rows[k]for k in keys]);self.times=self.ref.times[self.indices];self.base=self.ref.at(self.times);self.B=problem.body.state.basis(self.times)
    def evaluate(self,x,jacobian=False):
        if not len(self.times):return dict(residual=np.empty(0),jac=csr_matrix((0,self.p.size))if jacobian else None,parts={'episode_support':0.},metrics={})
        d=self.p.body.state.increments(x,self.times);s=fk_state(self.ref,self.base,d);f=batch_features(self.p.binding,s['R'],s['O'],s);eligible=self.p.binding.packet()['template']['support_feature_ids']['glide'];ids=np.array([i for i,k in enumerate(f['ids'])if k in eligible]);ii=np.arange(len(self.times))
        if self.mode=='toe_pick':
            ids=np.array([i for i,k in enumerate(f['semantics']) if k=='toe_pick'])
        if self.mode=='heel':
            rear=np.array([edge[np.argmin(edge[:,0])] for edge in self.p.binding.packet()['edges']])
            normals=s['R'][ii,self.feet,2]
            local_h=normals@rear.T
            which=np.argmin(local_h,axis=1)
            q=rear[which]
            height=self.p.binding.ratio*(s['O'][ii,self.feet,2]+local_h[ii,which])
        else:
            h=f['height'][ii[:,None],self.feet[:,None],ids[None]]
            best=ids[np.argmin(h,axis=1)]
            height=f['height'][ii,self.feet,best]
            q=f['local_point'][ii,self.feet,best]
        cfg=getattr(self.ref,'grasp_relations',None);cfg={}if not cfg else cfg['factor_parameters']['continuous_support'];scale=float(cfg.get('scale_m',.08));weight=self.confidence*float(cfg.get('weight',20.));tolerance=float(cfg.get('deadzone_m',.025));response,slope=tolerant_support_response(height,tolerance);w=np.sqrt(self.dt*weight)/scale;r=w*response;J=None
        if jacobian:
            e=dict(rows=[(i,int(self.feet[i]),q[i],-1.)for i in ii],row_upper_vertex=[-1]*len(ii),times=self.times);D=-NORMALIZATION*body_constraint_jacobian(self.ref,s,d,self.p.body.state.active,self.B,e);J=hstack((csr_matrix((len(r),17)),diags(w*slope)@D),format='csr')
        return dict(residual=r,jac=J,parts={'episode_support':float(r@r/2)},weighted_blocks=[block('episode_support',r,J,dict(
            source_pts=self.ref.p['pts'][self.indices],unit='m',scale=scale,finite_weight=weight))],metrics=dict(episode_support=dict(samples=len(r),feet=self.feet.tolist(),source_pts=self.ref.p['pts'][self.indices].tolist(),raw_height_m=height.tolist(),finite_weight=weight,scale_m=scale,contact_mode=self.mode,tolerance_is_not_accuracy_gate=True)))

class PrimaryActions:
    def __init__(self,problem,parent,mass,document,warm=None):
        from .episode_factor_adapter import EpisodeScopedFactor,validate_unique_episode_ids
        self.split_jacobian_only=getattr(problem,'bounded_memory',False)
        self.log=getattr(problem,'log',None)
        self.motion=ActualMotionFactors(problem,parent,substeps=getattr(problem,'motion_prior_substeps',1))
        self.grasp=SimpleNamespace(last={'image_cost':0.})
        self.factors=[self.motion]
        repair=document.get('scoped_candidate_import')
        if repair:
            from .programme_repair_factors import ProgrammeComponentIce, ProgrammeRootCurvature
            self.factors.extend((ProgrammeComponentIce(problem,repair),ProgrammeRootCurvature(problem,repair)))
            if opening_lunge := repair.get('opening_lunge'):
                from .programme_repair_factors import ProgrammeOpeningLunge
                self.factors.append(ProgrammeOpeningLunge(problem,opening_lunge))
        if document.get('trajectory_reference')=='model_com':
            from .programme_com import ModelCOMMotionFactor
            self.factors.append(ModelCOMMotionFactor(problem,mass,document['com_motion_policy']))
        opening=document.get('programme_opening',{})
        if opening.get('enabled'):
            from .programme_opening import ProgrammeOpeningFactors
            for evidence in opening['evidence']:
                if digest(evidence['path'])!=evidence['sha256']:raise ValueError('Opening source evidence changed')
            self.factors.append(ProgrammeOpeningFactors(problem,opening))
        self.turn_factors=[]
        policy=action_policy(document)
        episodes=document.get('source_episode_review',{}).get('episodes',[])
        if policy:
            validate_unique_episode_ids(episodes)
            by_id={e['episode_id']:e for e in episodes}
            self.factors.append(ProgrammeRootTrust(problem,warm))
            for e in episodes:
                if e['kind']=='support_candidate' and e.get('foot') in (0,1) and problem.reference.ice_plane_known:
                    self.factors.append(EpisodeScopedFactor(EpisodeSupport(problem,document,episode=e),e['episode_id']))
                if e.get('turn_direction_sign') in (-1,0,1):
                    turn=SourceTurnPath(problem,e,warm)
                    self.turn_factors.append(turn)
                    self.factors.append(EpisodeScopedFactor(turn,e['episode_id']))
                if e['kind']=='step_relation' and e.get('optimization_enabled',False):
                    from .step_relations import StepRelationFactors
                    self.factors.append(EpisodeScopedFactor(StepRelationFactors(problem,e,by_id),e['episode_id']))
            from .source_contact_image import NativeSupportContactFactors
            for e in episodes:
                bands=e.get('native_support_bands',[])
                if bands and problem.reference.ice_plane_known:
                    support=NativeSupportContactFactors(problem,native_bands=bands)
                    self.factors.append(EpisodeScopedFactor(support,e['episode_id']+'_source_band'))
            if policy.get('structure_enabled'):
                from .programme_anatomy import ProgrammeAnatomy
                anatomy=ProgrammeAnatomy(problem,document)
                self.factors.append(anatomy)
                structure=document.get('programme_structure',{})
                if structure.get('enabled'):
                    from .programme_surface import ProgrammeSurfaceFactor
                    from .programme_joint_limits import ProgrammeJointLimits
                    if structure.get('policy_sha256') and digest(structure['policy'])!=structure['policy_sha256']:raise ValueError('Structure policy changed')
                    cfg=json.loads(Path(structure['policy']).read_text(encoding='utf8'))
                    anchor_path=structure.get('chart_anchor')
                    if anchor_path and digest(anchor_path)!=structure['chart_anchor_sha256']:raise ValueError('Fixed anatomical branch anchor changed')
                    anchor=load(anchor_path) if anchor_path else None
                    surface_path=Path(structure['surface_witnesses'])
                    if digest(surface_path)!=structure['surface_witnesses_sha256']:
                        raise ValueError('Surface association version changed')
                    anatomy.hinges_enabled=False
                    surface=ProgrammeSurfaceFactor(problem,document,load(surface_path),scale_m=cfg['geometry']['surface_scale_m'])
                    if structure.get('collar_fit')=='oriented_surface':
                        own_collar=int(np.count_nonzero(surface.response_signs<0))
                        if not own_collar:raise ValueError('The oriented surface ledger has no own-shank/collar crossings')
                        if self.log is not None:
                            self.log.write(json.dumps(dict(event='collar_fit',method='oriented_surface',
                                own_shank_collar_witnesses=own_collar,planar_section_usage='diagnostic'))+'\n')
                    self.factors.append(surface)
                    self.factors.append(ProgrammeJointLimits(problem,cfg,warm if warm is not None else np.zeros(problem.body.size),anchor=anchor))
                    if structure.get('source_grasp_factors'):
                        from .programme_grasp import ProgrammeGraspFactors
                        self.factors.append(ProgrammeGraspFactors(problem,document))
        else:
            self.factors.append(EpisodeSupport(problem,document))
        relations=getattr(problem.reference,'grasp_relations',None)
        if relations and relations.get('grip_interval'):
            relations=copy.deepcopy(relations);relations['support_intervals']=[];held=relations['grip_interval'];tb=time_base(problem.reference.p);relations['context_source_seconds']=[held['start_pts']*tb[0]/tb[1]-.04,held['end_pts']*tb[0]/tb[1]+.04];self.grasp=GripOnly(problem,relations);self.factors.append(self.grasp)
        flights=[e for e in episodes if e['kind']=='flight_visible_candidate']
        validate_unique_episode_ids(flights)
        if not policy or policy.get('flight_dynamics_enabled',True):
            for e in flights:
                self.factors.append(EpisodeScopedFactor(ConfirmedFlightFactors(
                    problem,mass,episode=e,event_average=bool(policy)),e['episode_id']))
    def evaluate(self,x,jacobian=False):
        out=dict(residual=[],jac=[],parts={},metrics={},weighted_blocks=[],factor_row_counts=[])
        for factor in self.factors:
            started=time.perf_counter()
            v=factor.evaluate(x,jacobian);out['residual'].append(v['residual'])
            if jacobian and self.log is not None:
                self.log.write(json.dumps(dict(event='action_factor_linearization',factor=type(factor).__name__,
                    episode=getattr(factor,'episode_id',None),rows=len(v['residual']),
                    seconds=time.perf_counter()-started))+'\n')
            if jacobian and not self.split_jacobian_only:out['jac'].append(v['jac'])
            out['parts'].update(v['parts']);out['metrics'].update(v['metrics']);out['weighted_blocks'].extend(v.get('weighted_blocks',[]));out['factor_row_counts'].append((type(factor).__name__,len(v['residual'])))
        out['residual']=np.concatenate(out['residual'])
        out['jac']=vstack(out['jac'],format='csr') if jacobian and not self.split_jacobian_only else None
        return out

def seed_reference(shared,initial,document,camera):
    initial=dict(initial)
    if'hand_local_R'in initial:
        from .hand_state import SCHEMA,MEAN
        initial.update(hand_pose_schema_version=np.array(SCHEMA),hand_mean_convention=np.array(MEAN),
            hand_pose_origin=np.asarray(initial.get('hand_pose_origin','explicit frozen saved hands; unobserved context retains generic model hand prior')),
            hand_prior_sha256=np.array(digest(shared.root/'initial.npz')))
    t=shared.times
    half_readout=np.abs(camera.readout_times(np.arange(len(t))))/2
    exposure_lo,exposure_hi=np.min(t-half_readout),np.max(t+half_readout)
    half=max(half_readout);lo,hi=t[0]-half-.005,t[-1]+half+.005
    explicit=shared.root/'absolute_seed_state.npz'
    if explicit.is_file():
        from .absolute_motion_state import curve_from_packet
        from .sequence_skate_state import shoe_curve_from_packet
        packet=load(explicit)
        validate_curve_only_checkpoint(packet)
        for key,name in(('prepared_input_sha256','input.npz'),('prepared_initial_sha256','initial.npz')):
            if str(packet[key])!=digest(shared.root/name):raise ValueError('Explicit prior seed identity changed: '+key)
        curve=curve_from_packet(packet,seed=True);shoe=shoe_curve_from_packet(packet,seed=True)
        # A frozen seed needs every actual exposure node. The extra padding
        # used when creating new knots is not part of that observation clock.
        if shoe is None or any(c.knots[3]>exposure_lo or c.knots[-4]<exposure_hi for c in (curve,shoe)):
            raise ValueError('Explicit prior seed does not cover the complete exposure clock')
        # ClipReference's temporary P spline is superseded by this exact saved
        # absolute curve. Reuse that curve rather than fitting another dense
        # initialization spline solely to construct the read-only reference.
        skipped_temporary_root_fit='root_curve_schema' not in initial
        if skipped_temporary_root_fit:
            initial=dict(initial,P=curve.basis_sparse(t)@curve.position_controls,
                root_curve_schema=np.array('rinkspace.source-clock-root-bspline.v1'),
                root_curve_knots=curve.knots,root_curve_controls=curve.position_controls,
                root_curve_degree=np.array(3))
        seed=ClipReference(shared,shared.root,shared.p,initial);ref=absolute_reference(seed,curve,root=shared.root)
        ref.relative_skate_curve=shoe;ref.binding.reference=ref
        return ref,dict(body_controls=len(curve.position_controls),shoe_controls=len(shoe.position_controls),
            explicit_prior_state=str(explicit),explicit_prior_state_sha256=digest(explicit),
            no_prior_reset_to_warm_pose=True,whole_seconds=source_seconds(shared.p)[[0,-1]].tolist(),
            skipped_unused_dense_temporary_seed_fit=skipped_temporary_root_fit)
    absolute=source_seconds(shared.p);origin=absolute[0];breaks=np.arange(lo,hi,.24)
    dense=[]
    for e in document.get('source_episode_review',{}).get('episodes',[]):
        a=max(lo,e['start_pts']/12800.-origin-.1);b=min(hi,e['end_pts_inclusive']/12800.-origin+.1)
        if b>a:dense.extend(np.arange(a,b,.06))
    changes=np.flatnonzero(shared.p.get('shot_ids',np.full(len(t),'single'))[1:]!=shared.p.get('shot_ids',np.full(len(t),'single'))[:-1])
    for i in changes:dense.extend(t[i]+np.array([-.04,-.02,0.,.02,.04,.06]))
    breaks=np.unique(np.r_[lo,breaks,dense,hi]);breaks=breaks[(breaks>=lo)&(breaks<=hi)]
    # Pure initialization against saved P; this is not source accuracy evidence.
    for attempt in range(8):
        knots=clamped_cubic_knots(breaks);B=BSpline.design_matrix(t,knots,3,extrapolate=True).tocsr();C=np.stack([lsmr(B,initial['P'][:,j],damp=.001,atol=1e-8,btol=1e-8,maxiter=300)[0]for j in range(3)],axis=1)
        init=dict(initial,P=B@C,root_curve_schema=np.array('rinkspace.source-clock-root-bspline.v1'),root_curve_knots=knots,root_curve_controls=C,root_curve_degree=np.array(3))
        seed=ClipReference(shared,shared.root,shared.p,init)
        try:curve=AbsoluteMotionCurve.seed_from_reference(seed.at,breaks,source_seconds=t);break
        except ValueError as error:
            if'path'not in str(error)and'branch'not in str(error):raise
            g=greville_times(knots);dense_t=np.unique(np.r_[g,t]);v=seed.at(dense_t);R=np.concatenate((v['Q'][:,None],v['local_R']),1);angles=np.linalg.norm(_log(R[:-1].swapaxes(-1,-2)@R[1:]),axis=-1);extra=[]
            for a,b in zip(g[:-1],g[1:]):
                if np.any(angles[(dense_t[:-1]>=a)&(dense_t[1:]<=b)].sum(0)>=np.pi-1e-5):extra.append((a+b)/2)
            if not extra:raise
            breaks=np.unique(np.r_[breaks,extra])
    else:raise ValueError('Source rotation path remains unresolved in initialization')
    curve=AbsoluteMotionCurve(knots,C,curve.rotation_controls)
    relative=initial.get('skate_relative_R',np.broadcast_to(np.eye(3),(len(t),2,3,3)))
    shoe_knots=clamped_cubic_knots(np.r_[lo,np.arange(lo+.45,hi,.45),hi]);gt=greville_times(shoe_knots)
    from scipy.spatial.transform import RotationSpline
    Rshoe=np.stack([RotationSpline(t,Rotation.from_matrix(relative[:,f]))(gt).as_matrix()for f in range(2)],1)
    shoe=AbsoluteMotionCurve(shoe_knots,np.zeros((len(gt),3)),Rshoe)
    ref=absolute_reference(seed,curve,root=shared.root);ref.relative_skate_curve=shoe;ref.binding.reference=ref
    return ref,dict(body_controls=len(C),shoe_controls=len(gt),P_seed_max_solver_m=float(np.max(np.linalg.norm(curve.basis(t)@C-initial['P'],axis=-1))),no_fixed_dense_pose_added_back=True,whole_seconds=absolute[[0,-1]].tolist())

def load_reference(project,prepared,source_evidence=None,*,native_library=None):
    from rinkspace.storage import AssetStore
    from rinkspace.viewer3d.prepare import FullSurface
    from .footwear_layout import OBSERVATION_LAYOUT
    from .footwear_geometry import INITIAL
    prepared=Path(prepared);p=load(prepared/'input.npz');initial=load(prepared/'initial.npz');document=json.loads(Path(source_evidence if source_evidence is not None else prepared/'source_evidence.json').read_text(encoding='utf-8'))
    structure=document.get('programme_structure',{})
    collar_fit=structure.get('collar_fit','section_surrogate')
    if collar_fit=='oriented_surface':
        from .programme_surface import CAVITY_RESPONSE_POLICY,MOVING_NORMAL_MODE
        if (not action_policy(document).get('structure_enabled') or not structure.get('enabled')
                or structure.get('surface_response_policy')!=CAVITY_RESPONSE_POLICY
                or structure.get('surface_normal_mode')!=MOVING_NORMAL_MODE):
            raise ValueError('Oriented collar fitting requires the current own-collar surface response')
    elif collar_fit!='section_surrogate':raise ValueError('Unknown collar fit method: '+str(collar_fit))
    model=json.loads((prepared/'model_identity.json').read_text(encoding='utf-8'));model_path=Path(model['path']);assert digest(model_path)==model['sha256']
    surface=FullSurface(SimpleNamespace(root=prepared,packet=p,model_path=model_path));fixed=load(prepared/'fixed_binding.npz')if(prepared/'fixed_binding.npz').exists()else None
    shared=SimpleNamespace(root=prepared,p=p,times=p['fit_time_seconds'],body=surface.body,geometry=INITIAL.copy()if fixed is None else fixed['shared_geometry'],layout=OBSERVATION_LAYOUT,binding=SimpleNamespace(x=np.zeros(17)),new_refinements=[],refinements=[],hashes=dict(input=digest(prepared/'input.npz'),observations=digest(prepared/'observations.npz'),model=model['sha256']))
    if'shot_ids'in p:
        candidate_camera=document.get('programme_camera_candidate',{})
        record=candidate_camera.get('record')
        if record and digest(record)!=candidate_camera['record_sha256']:raise ValueError('Candidate camera record changed')
        camera=ProgrammeCamera(project,p,p['shot_ids'],record_path=record,native_library=native_library);info=camera.info
    else:
        spec=load(prepared/'static_camera.npz');camera=StaticCropCamera(p,spec['K_input'],spec['R_w2c'],spec['C_world_m']);info=json.loads((prepared/'camera_context.json').read_text(encoding='utf-8'))
    from .programme_skate_evidence import programme_observation_path
    ref,seed_report=seed_reference(shared,initial,document,camera);ref.bounded_memory=True;ref.source_document=document;ref.observations_path=programme_observation_path(prepared,document);ref.export_source_path=prepared/'export_source.npz';ref.ice_plane_known=bool(document['scene_contract']['ice_plane_known']);ref.ice_policy=None
    ref.identity_dependencies=dict(hand_sha256=digest(prepared/'initial.npz'),timing_sha256=digest(prepared/'input.npz'))
    ref.binding=SkateBinding(ref,surface,info)
    if fixed is not None:
        ref.binding.base_parameters=SkateParameters(**json.loads(str(fixed['base_skate_parameters_json'])));ref.binding.R0=fixed['R_FB_initial'];ref.binding.t0=fixed['t_FB_initial_solver'];ref.binding.x=fixed['x'];ref.binding._parameter_key=None;ref.binding._packet=None
        if 'fixed_boot_geometry_json' in fixed:
            fixed_boot=json.loads(str(fixed['fixed_boot_geometry_json']))
            ref.binding.fixed_upper_height_log=float(fixed_boot['upper_height_log'])
            ref.binding.respect_open_collar=bool(fixed_boot['respect_open_collar'])
            ref.fixed_skate_mount=ref.binding.fixed_skate_mount=bool(fixed_boot['fixed_skate_mount'])
        if bool(fixed['collar_constraints_enabled']) and collar_fit=='section_surrogate':ref.binding.enable_collar_constraints()
    ref.binding.resolve_collar_vertex_sections=bool(structure.get('resolve_collar_vertex_sections',False))
    ref.binding.reference=ref;ref.fixed_checkpoint_identity=checkpoint_identity(ref.binding,project,info)
    ref.footwear_observations=dict(visible_rows=[],blade_rows=[],landmark_rows=[],provenance={'source':'explicit programme structure document; no invented FS steel pixels'})
    ref.grasp_relations=json.loads((prepared/'grasp_relations.json').read_text(encoding='utf-8'))if(prepared/'grasp_relations.json').exists()else None
    ref.grasp_geometry=json.loads((prepared/'palm_grip_geometry.json').read_text(encoding='utf-8'))if(prepared/'palm_grip_geometry.json').exists()else None
    return ref,camera,info,document,seed_report

def primary_policy(problem):
    joints=problem.body.oj;weight=np.full(len(joints),.07);weight[np.isin(joints,GROUPS['face'])]=.025;weight[np.isin(joints,GROUPS['torso'])]=.35;weight[np.isin(joints,GROUPS['lower_limbs'])]=.45;weight[np.isin(joints,[15,16])]=.045
    problem.objective_block_weights=dict(body_pixels=np.repeat(weight,2),finite_network_pose_prior=.2,finite_parent_root_prior=.04,dynamic_foot_compatibility=.35,finite_relative_skate_wear_prior=.6,full_source_skate_structure=5.,complete_runner_extent=5.,complete_visible_structure_extent=5.,native_source_support_contact=2.,source_pixel_edge_profile=3.)
    problem.trajectory_primary_mode=True;problem.image_safe_trials=True;problem.source_group_baseline={}
    return dict(schema='rinkspace.trajectory-primary-policy.v1',priority=['P/G with reliable torso and source support','both attached skates and finite physics','decoration'],body_confidences=dict(face=.025,torso=.35,lower=.45,upper=.07,boot_occluded_ankle=.045),source_budget_multipliers={k:v for k,v in problem.objective_block_weights.items()if'source'in k or'extent'in k},raw_UV_sigma_use_unchanged=True,finite_ice_and_footwear_objective_retained=True,internal_mm_structure_not_delivery_gate=True,FS_reference_or_holdout_used_for_policy=False)

def configure_programme_weights(problem,base,document,x):
    """The same declared production weights for solve, proposal and replay."""
    action=action_policy(document)
    weights=primary_policy(problem)
    if repair:=document.get('scoped_candidate_import'):
        problem.objective_block_weights.update(repair['weights'])
        weights['scoped_repair_weights']=repair['weights']
    whole=document.get('whole_skate_source')
    if whole:
        problem.objective_block_weights.update(whole['weights'])
        weights['whole_skate_source_weights']=dict(whole['weights'])
    if document.get('programme_exmr') or document.get('programme_audit_repair'):
        if document.get('programme_structure',{}).get('collar_fit')=='oriented_surface':
            weights['collar_fit']=dict(objective='current oriented intersections of actual shank skin and shoe inner sidewalls',
                planar_section_usage='diagnostic',foot_cavity_retained=True)
        body=problem.body
        inside=body.obs['inside_tracked_shoe_proxy'][body.frames[body.of],body.oj]
        ankle=np.isin(getattr(body,'model_oj',body.oj),[15,16])
        row_weight=problem.objective_block_weights['body_pixels'][::2].copy()
        row_weight[ankle]=weights['body_confidences']['lower']
        row_weight[ankle&inside]=weights['body_confidences']['boot_occluded_ankle']
        problem.objective_block_weights['body_pixels']=np.repeat(row_weight,2)
        weights.update(raw_UV_sigma_use_unchanged=False,
            ankle_source_policy=dict(inside_skate_proxy_rows=int(np.sum(ankle&inside)),
                other_admitted_ankle_rows=int(np.sum(ankle&~inside)),
                proxy_sigma='native pixel distance inside a tracked shoe',
                other_ankle_sigma='admitted source estimate'))
    if document.get('trajectory_reference')=='model_com':
        weights.update(trajectory_reference='model_com',mass_is_proxy=True,
            priority=['complete model COM trajectory with original source evidence','both attached skates and finite physics','decoration'],
            com_motion_policy=document['com_motion_policy'])
    if action:
        family_weights=dict(episode_support=1., rotation_direction_path=12.,source_facing_cone=2.,rotation_path_impulse=1.4,
            flight_integrated_com=1.,flight_specific_momentum=.8,native_source_support_contact=2.,
            programme_parent_root_trust=.24,self_collision=.75,signed_joint_relation=.65,
            step_runner_lateral=1.,step_runner_travel=.5)
        if document.get('programme_structure',{}).get('enabled'):
            joint_weight=float(document['programme_structure'].get('anatomical_domain_weight',8.))
            if not np.isfinite(joint_weight) or joint_weight<=0:
                raise ValueError('Finite positive anatomical domain objective weight required')
            family_weights.update(surface_intersection=16.,anatomical_joint_domain=joint_weight,self_collision=.15,source_supported_grasp=1.)
        if document.get('com_motion_policy',{}).get('confirmed_flight_acceleration_scale_mps2') is not None:
            family_weights['flight_dense_com_acceleration']=1.
        declared=base.evaluate(x[17:],False)['weighted_blocks']
        for entry in declared:
            family=entry.name.rsplit('/',1)[-1]
            if family in family_weights:
                problem.objective_block_weights[entry.name]=family_weights[family]
            elif entry.name.startswith('episode/'):
                raise ValueError('No declared weight for '+entry.name)
        problem.objective_block_weights['temporal_contact_mode']=.55
        weights.update(action_revision=action,episode_family_weights=family_weights,
            robust_runner_mode_weight=.55,
            exact_episode_weight_keys=[b.name for b in declared if b.name.startswith('episode/')])
    evidence=document.get('programme_skate_evidence')
    if evidence is not None:
        new=evidence['weights']
        problem.objective_block_weights.update(manual_native_leg=new['manual_landmark'],
            ordered_native_skate=new['ordered_contour'],reviewed_native_support=new['native_support'])
        weights.update(priority=['P/G and reliable body source', 'attached shoes and basic physics', 'decoration'],
                       reviewed_source_weights=dict(new),conditional_plane_xy_is_diagnostic=True)
    return weights


def run(project,prepared,output,*,wall_seconds,max_accepted,resume=None,gpu_linear=False,device_batch=1024,quality_baseline=None,freeze_root=False,diagnostic_profile=False,protected_source_evidence=None,source_episode_choices=None,warm_start=None,save_linear_cache=False,source_conditioned_step=False,source_evidence=None,verify_action_direction=False,scoped_import=None,proposal=None,proposal_only=False,scoped_motion_targets=None):
    project,prepared,output=map(Path,(project,prepared,output))
    if output.exists():raise FileExistsError(output)
    if resume is not None and warm_start is not None:raise ValueError('Choose resume or a revised-objective warm start')
    start_parameter=Path(resume if resume is not None else warm_start) if resume is not None or warm_start is not None else None
    preloaded_start=None if start_parameter is None else load(start_parameter)
    if preloaded_start is not None:validate_curve_only_checkpoint(preloaded_start)
    output.mkdir(parents=True);log_path=output/'progress.jsonl';print(json.dumps(dict(main_log=str(log_path.resolve()),whole_prepared_state=True)),flush=True);started=time.perf_counter()
    source_evidence=Path(source_evidence)if source_evidence is not None else prepared/'source_evidence.json'
    ref,camera,info,document,seed=load_reference(project,prepared,source_evidence);write_json(output/'seed_report.json',seed)
    repair=document.get('scoped_candidate_import')
    preserve_context=bool(repair and repair.get('retain_parent_objective_context'))
    if preserve_context and not (scoped_import is not None or resume is not None):
        raise ValueError('An observation-only refit needs a verified scoped import or exact resume')
    if scoped_import is not None and (not repair or resume is not None or warm_start is not None):
        raise ValueError('Scoped import needs an explicit revised objective and exclusive start mode')
    if proposal is not None and (not repair or (scoped_import is None and resume is None)):
        raise ValueError('An external proposal requires a verified scoped import or its exact resume')
    if proposal_only and not proposal:
        raise ValueError('--proposal-only requires explicit proposals')
    if repair and scoped_import is None and resume is None:
        raise ValueError('Choose scoped import or exact resume for this repair objective')
    motion_spec=None
    if scoped_motion_targets is not None:
        from .programme_skate_evidence import programme_observation_path
        if not (preserve_context and (scoped_import or resume) and max_accepted != 0) or proposal or source_conditioned_step:
            raise ValueError('Scoped motion requires a verified import or exact resume')
        motion_path=Path(scoped_motion_targets)
        motion_spec=json.loads(motion_path.read_text(encoding='utf-8'))
        if (motion_spec['source_sha256'] != document['source_sha256'] or
                motion_spec['observations_sha256'] != digest(programme_observation_path(prepared,document)) or
                motion_spec['parent_sha256'] != repair['parent_sha256'] or
                motion_spec['camera_sha256'] != info['state_sha256']):
            raise ValueError('Reviewed motion regions belong to different native inputs')
        motion_spec['sha256']=digest(motion_path)
        if resume is not None and motion_spec.get('surface_proposal_from_rejected'):
            raise ValueError('Exact resume refreshes its current geometry instead of using old trial directions')
    import_receipt=None
    if scoped_import is not None:
        from .scoped_candidate import import_scoped_candidate
        parent_packet,import_x,import_receipt=import_scoped_candidate(
            ref,camera,prepared,document,repair,Path(scoped_import))
    step_policy=document.get('programme_structure',{}).get('solver_step',{})
    if source_conditioned_step and step_policy.get('cavity_collar_nonincrease_guard',False):
        feedback=step_policy.get('local_source_trust_feedback',{})
        if not (gpu_linear and feedback.get('enabled')
                and feedback.get('include_existing_structure_and_body_guards')):
            raise ValueError('Cavity trial guard requires GPU linear algebra and complete source-conditioned feedback')
    archived_direction=step_policy.get('archived_source_direction') or {}
    residual_only_replay=bool(archived_direction.get('residual_only_replay',False))
    if residual_only_replay and (not (source_conditioned_step and gpu_linear and max_accepted==1
            and (warm_start is not None or resume is not None))
            or save_linear_cache or verify_action_direction or diagnostic_profile):
        raise ValueError('Residual-only replay requires one archived source-conditioned step and no requested Jacobian')
    saved=None;parent_steps=0;start_packet=None
    if resume is not None or warm_start is not None:
        from .skate_checkpoint import validate_checkpoint_identity
        from .absolute_motion_state import curve_from_packet
        from .sequence_skate_state import shoe_curve_from_packet
        start_packet=preloaded_start
        if resume is not None and motion_spec is not None and str(start_packet['source_evidence_sha256'])!=digest(source_evidence):
            raise ValueError('Exact scoped motion resume changed the source objective')
        camera_change=document.get('programme_camera_candidate',{})
        if (camera_change and warm_start is not None and
                json.loads(str(start_packet['camera_binding_json']))['state_sha256']!=info['state_sha256']):
            old_camera=json.loads(str(start_packet['camera_binding_json']))
            if old_camera['state_sha256']!=camera_change['parent_camera_sha256']:
                raise ValueError('Explicit camera-block parent binding mismatch')
            expected=dict(ref.fixed_checkpoint_identity,camera_binding_json=start_packet['camera_binding_json'])
            validate_checkpoint_identity(start_packet,expected)
            write_json(output/'camera_block_transition.json',dict(parent=old_camera,candidate=info,
                explicit_revised_objective=True,same_global_body_and_scale=True,old_candidate_unchanged=True))
        else:validate_checkpoint_identity(start_packet,ref.fixed_checkpoint_identity)
        saved=start_packet if resume is not None else None
        for field,path in(('prepared_input_sha256',prepared/'input.npz'),('prepared_observations_sha256',ref.observations_path)):
            if str(start_packet[field])!=digest(path):raise ValueError('Start changed immutable prepared identity: '+field)
        ref.absolute_curve=curve_from_packet(start_packet,seed=True)
        ref.relative_skate_curve=shoe_curve_from_packet(start_packet,seed=True)
        old_stage=start_parameter.parent.parent
        selection=json.loads((old_stage/'solve/candidate_selection.json').read_text(encoding='utf-8'))
        parent_steps=int(selection['retained_step'])+int(start_packet.get('parent_accepted_steps',0))
        receipt='resume.json' if saved is not None else 'warm_start.json'
        write_json(output/receipt,dict(parameter=str(start_parameter),parameter_sha256=digest(start_parameter),
            parent_accepted_steps=parent_steps,original_seed_retained=True,
            original_objective_retained=saved is not None,baseline=str(old_stage/'primary_quality_baseline.json')))
    from .ice_soft import IceSoftPolicy
    inherited=parent_packet if preserve_context and scoped_import is not None else saved
    if inherited is not None:
        policy=IceSoftPolicy(**json.loads(str(inherited['ice_soft_policy_json'])))
    else:
        policy_path=prepared/'ice_soft_policy.json'
        if not policy_path.is_file():raise FileNotFoundError('Prepared input must carry its explicit finite ice policy: '+str(policy_path))
        policy=IceSoftPolicy(**json.loads(policy_path.read_text(encoding='utf-8'))['policy'])
    execution=BodyExecution(BodyExecutionConfig(workers=12,blas_threads=1,gpu_batch_size=device_batch,local_derivatives='analytic',compatibility_backend='cuda_resident'));execution.attach(ref)
    with log_path.open('a',encoding='utf-8',buffering=1)as log,execution.limits():
        # Bind the GPU DLL before large host CSR and device Gram allocations.
        # The local object keeps the loader mapping valid throughout this run.
        linear_runtime=None
        if gpu_linear and not residual_only_replay:
            import torch
            from .body_gpu_linear import CuDSS
            linear_runtime=CuDSS()
            log.write(json.dumps(dict(event='cuda_linear_runtime_preloaded',
                library=linear_runtime.path,cuda=torch.version.cuda))+'\n')
        sec=source_seconds(ref.p);problem=SequenceJoint(ref,camera,ref.observations_path,tuple(sec[[0,-1]]),document.get('supports',[]),output/'solve',log,'sequence_skates_v1',optimize_shared=False,ice_policy=policy,record_acceptance_before_jacobian=True)
        if motion_spec is not None:
            from .scoped_motion_step import target_observations
            target_observations(problem,motion_spec)
        log.write(json.dumps(dict(event='actual_body_observations',path=str(problem.body.ledger_path),
            sha256=digest(problem.body.ledger_path),active_rows=len(problem.body.oj)))+'\n')
        problem.body.compatibility_difference_step=1e-8
        x=np.r_[ref.binding.x,np.zeros(problem.body.size)]
        if scoped_import is not None:
            x=import_x
        if start_packet is not None:
            if start_packet['x'].shape!=x.shape:raise ValueError('Start control layout changed')
            np.testing.assert_array_equal(problem.body.state.knots,start_packet['absolute_knots'])
            x=start_packet['x'].copy()
        action=action_policy(document)
        problem.action_warm_relative_trf=bool(action.get('structure_enabled'))
        if problem.action_warm_relative_trf:
            log.write(json.dumps(dict(event='trust_region_origin',coordinate='increment from warm programme state'))+'\n')
        mass=ContinuousMassGeometry(ref)
        base=PrimaryActions(problem,ref,mass,document,warm=x[17:])
        # Legacy resumes historically associate against the prior and restore
        # stored assignments below. A new source objective uses the warm state.
        association_x=x[17:] if action else np.zeros(problem.body.size)
        problem.action_factors=SequenceActions(problem,ref,mass,document,association_x,base_factors=base)
        root_columns=17+(np.arange(problem.body.state.m)[:,None]*69+np.arange(3)[None]).ravel()
        profile_root=x[root_columns].copy()
        if freeze_root:
            problem.active_parameter_indices=np.setdiff1d(np.arange(17,problem.size),root_columns)
            problem.local_control_seconds='whole-programme fixed-P conditional profile; Q/local/skates remain free'
        protected_columns=np.empty(0,int)
        if protected_source_evidence is not None:
            if freeze_root:raise ValueError('Separate source-protected initialization and fixed-P diagnostic modes')
            old_source=json.loads(Path(protected_source_evidence).read_text(encoding='utf-8'))
            stamps=sorted({int(v['pts'])for v in old_source.get('full_source_skate_structures',{}).get('rows',[])}|
                {int(v['pts'])for v in old_source.get('unassigned_source_skate_sets',[])})
            frames=np.searchsorted(ref.p['pts'],stamps);np.testing.assert_array_equal(ref.p['pts'][frames],stamps)
            tau=np.abs(camera.readout_times(frames));nodes=(ref.times[frames,None]+tau[:,None]*np.linspace(-.5,.5,5)).ravel()
            body_controls=np.unique(problem.body.state.basis(nodes).indices)
            chain=np.r_[np.arange(6),*[np.arange(6+(j-1)*3,9+(j-1)*3)for j in(1,2,4,5,7,8)]]
            body_columns=17+(body_controls[:,None]*69+chain[None]).ravel()
            shoe_controls=np.unique(problem.body.state.shoe_curve.basis_sparse(nodes).indices)
            shoe_columns=17+problem.body.state.body_size+(shoe_controls[:,None]*6+np.arange(6)[None]).ravel()
            protected_columns=np.unique(np.r_[body_columns,shoe_columns])
            problem.active_parameter_indices=np.setdiff1d(np.arange(17,problem.size),protected_columns)
            problem.local_control_seconds='global source-protected initialization; existing source-chain controls held, all other global controls free; later full joint release required'
            write_json(output/'source_control_protection.json',dict(source=str(protected_source_evidence),source_sha256=digest(protected_source_evidence),
                source_pts=stamps,columns=protected_columns.tolist(),new_source_not_frozen=True,no_separate_window_or_XYZ_stitching=True,not_final_joint_freeze=True))
        if action.get('primary_controls_only') and not freeze_root and not len(protected_columns):
            # Global control selection, never fit or stitch separate clips.
            body_columns=np.arange(17,17+problem.body.state.body_size)
            local=(body_columns-17)%69
            joints=np.where(local>=6,1+(local-6)//3,0)
            retained=body_columns[(local<6) | np.isin(joints,[1,2,3,4,5,6,7,8,9,10,11,12])]
            problem.active_parameter_indices=np.r_[retained,np.arange(17+problem.body.state.body_size,problem.size)]
            problem.local_control_seconds='whole programme P/Q, torso, legs and attached relative shoes'
        held_flights=document.get('programme_structure',{}).get('solver_step',{}).get('preserve_reviewed_flight_controls',[])
        if held_flights:
            if (not isinstance(held_flights,list) or any(not isinstance(name,str) for name in held_flights)
                    or len(set(held_flights))!=len(held_flights)):
                raise ValueError('Expected unique reviewed flight episode IDs')
            flight_factors={f.episode_id:f.factor for f in base.factors
                            if isinstance(getattr(f,'factor',None),ConfirmedFlightFactors)}
            if set(held_flights)-flight_factors.keys():
                raise ValueError('Unknown preserved flight episode')
            state=problem.body.state
            clocks=[flight_factors[name].times for name in held_flights]
            for factor in base.factors:
                dense=getattr(factor,'flight_rows',{})
                for name in held_flights:
                    if name in dense:
                        clocks.append(factor.times[dense[name][:,None]+np.arange(3)].ravel())
            held_times=np.unique(np.concatenate(clocks))
            body=np.unique(state.basis(held_times).indices)
            shoes=np.unique(state.shoe_curve.basis_sparse(held_times).indices)
            held=np.r_[17+(body[:,None]*69+np.arange(69)).ravel(),
                       17+state.body_size+(shoes[:,None]*6+np.arange(6)).ravel()]
            selected=getattr(problem,'active_parameter_indices',np.arange(17,problem.size))
            problem.active_parameter_indices=np.setdiff1d(selected,held)
            protected_columns=np.union1d(protected_columns,held)
            write_json(output/'preserved_flight_controls.json',dict(
                episodes=held_flights,columns=held.tolist(),samples=len(held_times),
                all_source_and_physics_rows_retained=True,existing_nonincrease_guards_retained=True,
                scope='Conditional continuation of the complete programme with exact saved flight controls'))
        if getattr(ref,'fixed_skate_mount',False):
            body_columns=np.arange(17,17+problem.body.state.body_size)
            problem.active_parameter_indices=np.intersect1d(
                getattr(problem,'active_parameter_indices',body_columns),body_columns)
            problem.local_control_seconds='whole-programme body; shared shoe geometry and static ankle mount'
        focus=(repair['focus_pts'] if repair else
               document.get('programme_audit_repair',{}).get('followup_intervals_pts'))
        if focus is not None:
            stamps=np.asarray(focus)
            pts=ref.p['pts']
            if (stamps.ndim!=2 or stamps.shape[1]!=2 or not len(stamps) or stamps.dtype.kind not in 'iu'
                    or np.any(stamps[:,0]>stamps[:,1]) or not np.isin(stamps,pts).all()):
                raise ValueError('Follow-up intervals must use ordered native source PTS')
            windows=ref.times[np.searchsorted(pts,stamps)]
            state=problem.body.state
            # Select coefficients by their full cubic support. Every programme
            # residual and guard remains active, including both sides of a window.
            active=np.flatnonzero(np.any((state.knots[:-4,None]<=windows[:,1])
                                        & (state.knots[4:,None]>=windows[:,0]),axis=1))
            if repair:
                windows_by_track=repair.get('tracks_by_window')
                if windows_by_track is not None:
                    if len(windows_by_track)!=len(windows):raise ValueError('Repair track selection and source windows differ')
                    pieces=[]
                    for window,tracks in zip(windows,windows_by_track,strict=True):
                        controls=np.flatnonzero((state.knots[:-4]<window[1])&(state.knots[4:]>window[0]))
                        axes=np.r_[np.arange(3) if -1 in tracks else np.empty(0,int),
                                   *[3+3*track+np.arange(3) for track in tracks if track>=0]]
                        if np.any((axes<0)|(axes>=69)):raise ValueError('Invalid repair track')
                        pieces.append((69*controls[:,None]+axes).ravel())
                    columns=17+np.unique(np.concatenate(pieces))
                else:columns=17+(69*active[:,None]+np.arange(69)).ravel()
            else:columns=17+(69*active[:,None]+np.arange(69)).ravel()
            selected=getattr(problem,'active_parameter_indices',np.arange(17,problem.size))
            problem.active_parameter_indices=np.intersect1d(selected,columns)
            if not len(problem.active_parameter_indices):
                raise ValueError('The follow-up windows have no active body coefficients')
            problem.local_control_seconds=sec[np.searchsorted(pts,stamps)].tolist()
        protected_values=x[protected_columns].copy()
        if saved is not None:
            from .action_objective_context import validate_resume_selection
            validate_resume_selection(problem,old_stage)
        if inherited is not None:
            if 'multiplier' not in inherited or inherited['multiplier'].shape!=problem.al.multiplier.shape:
                raise ValueError('Resume changed cavity row layout')
            problem.al.multiplier[:]=inherited['multiplier']
            problem.al.penalty=float(inherited['penalty'])
        problem.linear_solver_backend=('archived_nonlinear_replay' if residual_only_replay else
                                       'cuda_resident' if gpu_linear else 'sparse_direct')
        problem.linear_runtime=linear_runtime
        problem.release_factorization_on_relinearize=bool(document.get('programme_exmr') or document.get('programme_audit_repair'))
        problem.checkpoint_extra=dict(programme_context_json=np.array(json.dumps(document.get('programme_scope',document['scene_contract']),sort_keys=True)),prepared_input_sha256=np.array(digest(prepared/'input.npz')),prepared_observations_sha256=np.array(digest(ref.observations_path)))
        if document.get('programme_structure',{}).get('enabled') and start_packet is not None:
            modes=problem.action_factors.modes
            modes.modes=start_packet['sequence_contact_modes'].copy()
            modes.status=start_packet['sequence_contact_status'].copy()
            modes.record=json.loads(str(start_packet['sequence_contact_association_json']))
            from .weighted_blocks import signature
            modes.association_signature=signature(modes.modes,modes.status)
        if action:
            from .action_objective_context import bind_action_objective_context
            if preserve_context and scoped_import is not None:
                parent_context=bind_action_objective_context(problem,base,repair['parent_evidence'],saved=parent_packet)
                log.write(json.dumps(dict(event='parent_action_objective_context',**parent_context))+'\n')
            context_record=bind_action_objective_context(problem,base,source_evidence,
                saved=saved,legacy_stage=old_stage if saved is not None else None)
            log.write(json.dumps(dict(event='action_objective_context',**context_record))+'\n')
        weights=configure_programme_weights(problem,base,document,x)
        write_json(output/'objective_policy.json',weights)
        np.savez_compressed(output/'objective_block_weights.npz',**problem.objective_block_weights)
        problem.checkpoint_extra.update(objective_phase=np.array(action.get('stage','trajectory_primary')),objective_policy_sha256=np.array(digest(output/'objective_policy.json')),objective_block_weights_sha256=np.array(digest(output/'objective_block_weights.npz')))
        problem.checkpoint_extra['parent_accepted_steps']=np.array(parent_steps)
        if repair:
            problem.checkpoint_extra['scoped_import_parent_sha256']=np.array(repair['parent_sha256'])
        if document.get('programme_structure',{}).get('enabled'):
            problem.checkpoint_extra['programme_structure_json']=np.array(json.dumps(document['programme_structure'],sort_keys=True))
            for factor in base.factors:
                if type(factor).__name__=='ProgrammeJointLimits':
                    problem.checkpoint_extra.update(anatomical_basis=factor.chart.basis,anatomical_rest_R=factor.chart.rest,
                        anatomical_reference_twist=factor.chart.reference_twist,anatomical_policy_json=np.array(json.dumps(factor.configuration,sort_keys=True)))
        if saved is not None:
            previous=load(old_stage/'objective_block_weights.npz')
            if set(previous)!=set(problem.objective_block_weights):raise ValueError('Resume objective blocks changed')
            for k,v in previous.items():np.testing.assert_array_equal(v,problem.objective_block_weights[k])
        # A continuation must not silently choose different source segments or
        # physical-identity branches at its new starting pose. Build frozen
        # associations from the same archived global seed, then record them.
        extra_associations={};source_episode_choices=dict(source_episode_choices or {})
        known_episodes={name for name,_ in problem.action_factors.extra_unassigned_episodes}
        if warm_start is not None:
            for name in known_episodes:
                key='source_association_extra_'+name+'_choice'
                if key in start_packet:
                    source_episode_choices.setdefault(name,int(start_packet[key]))
        if set(source_episode_choices)-known_episodes:raise ValueError('Unknown explicit source association hypothesis')
        from .action_objective_context import resume_source_choices,restore_source_masks,restore_source_episode
        source_episode_choices=resume_source_choices(source_episode_choices,saved)
        source_context=inherited if preserve_context else (start_packet if document.get('programme_structure',{}).get('enabled') else saved)
        if source_context is not None:
            restore_source_masks(problem.action_factors.contour,source_context,'source_association_contour_')
            restore_source_masks(problem.action_factors.extent,source_context,'source_association_runner_extent_')
            unassigned=problem.action_factors.unassigned
            if unassigned is not None and unassigned.episode_factors:
                restore_source_episode(unassigned,source_context,'source_association_unassigned_',
                    choice_key='source_association_episode_choice')
        reviewed=getattr(problem.action_factors,'reviewed_skates',None)
        whole=problem.action_factors.whole_skate
        if repair and whole is not None:
            if inherited is None:
                whole.associate(x[17:])
            else:
                whole.restore_checkpoint(inherited)
        structure_extent=problem.action_factors.structure_extent
        if repair and inherited is not None and structure_extent is not None:
            structure_extent.restore_checkpoint(inherited)
        if reviewed is not None:
            matches=None if source_context is None else source_context.get('ordered_source_association_json')
            if matches is not None and (preserve_context or str(source_context.get('source_evidence_sha256',''))==digest(source_evidence)):
                reviewed.ordered.restore(json.loads(str(matches)))
            elif inherited is not None:
                raise ValueError('Exact resume requires ordered source associations from the same ledger')
            else:reviewed.ordered.associate(x[17:])
        hypothesis_records=[]
        for episode_id,factor in problem.action_factors.extra_unassigned_episodes:
            prefix='source_association_extra_'+episode_id+'_'
            if document.get('programme_structure',{}).get('enabled') and source_context is not None:
                restore_source_episode(factor,source_context,prefix)
            elif episode_id in source_episode_choices:
                choice=source_episode_choices[episode_id]
                if type(choice)is not int or not 0<=choice<len(factor.episode_factors):raise ValueError('Invalid explicit episode choice: '+episode_id)
                factor.episode_choice=choice
                factor.episode_costs=[v.evaluate(x[17:],False)['image_cost']for v in factor.episode_factors]
                factor.evaluate(x[17:],False)
                hypothesis_records.append(dict(episode_id=episode_id,choice=choice,
                    parent_choice=None if saved is None or prefix+'choice'not in saved else int(saved[prefix+'choice']),
                    common_warm_state_image_costs=factor.episode_costs,
                    meaning='Explicit conditional association hypothesis; source anatomical identity remains unconfirmed; no UV/type/support change'))
            elif saved is not None:
                restore_source_episode(factor,saved,prefix)
            else:
                # Newly read source tracks have no anatomical identity. Choose
                # one episode association on the actual common warm state,
                # record both scores, then keep it fixed during this solve.
                factor.evaluate(x[17:],False)
            extra_associations[prefix+'choice']=np.array(factor.episode_choice)
            extra_associations[prefix+'candidate_costs']=np.asarray(factor.episode_costs)
            selected=factor.episode_factors[factor.episode_choice]
            for field in('fixed_choice','visible_mask'):
                value=getattr(selected,field,None)
                if value is not None:extra_associations[prefix+field]=np.asarray(value).copy()
        if hypothesis_records:
            write_json(output/'source_association_hypotheses.json',hypothesis_records)
            problem.checkpoint_extra['source_association_hypotheses_json']=np.array(json.dumps(hypothesis_records,sort_keys=True))
        elif saved is not None and'source_association_hypotheses_json'in saved:
            problem.checkpoint_extra['source_association_hypotheses_json']=saved['source_association_hypotheses_json'].copy()
        initial_action=problem.action_factors.evaluate(x[17:] if document.get('programme_structure',{}).get('enabled') else np.zeros(problem.body.size),False)
        if problem.action_factors.whole_skate is not None:
            factor=problem.action_factors.whole_skate
            frames=np.searchsorted(ref.p['pts'],[int(round(t*12800)) for t in (84.64,84.76,84.80,151.02)])
            check=factor.check_direction(x[17:],frames)
            write_json(output/'whole_skate_direction.json',check)
            if check['relative']>5.e-3 and check['max_abs']>2.e-6:
                raise ValueError('Native whole-skate directional derivative disagrees')
        frozen={}
        for label,factor in(('contour',problem.action_factors.contour),('runner_extent',problem.action_factors.extent)):
            if factor is None:continue
            for field in('fixed_choice','visible_mask'):
                value=getattr(factor,field,None)
                if value is not None:frozen['source_association_'+label+'_'+field]=np.asarray(value).copy()
        unassigned=problem.action_factors.unassigned
        if unassigned is not None and unassigned.episode_choice is not None:
            frozen['source_association_episode_choice']=np.array(unassigned.episode_choice)
            frozen['source_association_unassigned_candidate_costs']=np.asarray(unassigned.episode_costs)
            selected=unassigned.episode_factors[unassigned.episode_choice]
            for field in('fixed_choice','visible_mask'):
                value=getattr(selected,field,None)
                if value is not None:frozen['source_association_unassigned_'+field]=np.asarray(value).copy()
        frozen.update(extra_associations)
        if repair and whole is not None:
            frozen.update(whole.checkpoint_fields())
        if repair and structure_extent is not None:
            frozen.update(structure_extent.checkpoint_fields())
        if reviewed is not None:
            frozen['ordered_source_association_json']=np.array(json.dumps(reviewed.ordered.association_record(),sort_keys=True))
        association_origin=('restored saved fixed source associations; missing historical diagnostic scores remain empty'
            if inherited is not None else 'archived global seed for existing tracks; recorded first common warm state for new episode tracks')
        problem.checkpoint_extra.update(frozen,source_association_origin=np.array(association_origin),source_evidence_sha256=np.array(digest(source_evidence)))
        np.savez_compressed(output/'source_associations.npz',**frozen)
        # Compare source quality before an expensive complete J. A rejected
        # trial's infinity marker must never become an initial linear-system RHS.
        frozen_baseline=None
        if saved is not None:frozen_baseline=old_stage/'primary_quality_baseline.json'
        elif quality_baseline is not None:frozen_baseline=Path(quality_baseline)
        original={} if frozen_baseline is None else json.loads(frozen_baseline.read_text(encoding='utf-8'))
        guard_observations=None;population=original.get('body_observation_reference')
        if population is not None:
            if digest(population['path'])!=population['sha256']:raise ValueError('Fixed body quality population changed')
            old_observations=load(population['path']);np.testing.assert_array_equal(old_observations['pts'],ref.p['pts'])
            guard_observations=old_observations['use']
            if np.any(guard_observations & ~problem.body.obs['use']):raise ValueError('An old body evidence row disappeared')
            for key in('uv','sigma_px'):np.testing.assert_array_equal(old_observations[key][guard_observations],problem.body.obs[key][guard_observations])
        if frozen_baseline is not None and not diagnostic_profile and not action:
            source_limits=json.loads(frozen_baseline.read_text(encoding='utf-8'))['source'];repairs=[];original_x=x.copy()
            for fraction in(1.,.75,.5,.25,0.):
                candidate=original_x.copy();candidate[17:]*=fraction
                v=problem.action_factors.evaluate(candidate[17:],False);bad=[]
                for row in v['metrics'].get('visible_runner_contours',[])+v['metrics'].get('visible_unassigned_skate_contours',[]):
                    if row['id']not in source_limits:continue
                    before,radius=source_limits[row['id']];after=float(np.percentile(row['outside_visible_band_px'],95))
                    if after>before+.25*radius:bad.append(dict(id=row['id'],before=before,after=after,limit=before+.25*radius))
                repairs.append(dict(fraction=fraction,rejected_rows=bad))
                if not bad:x=candidate;break
            else:raise ValueError('Archived seed fails its own frozen source baseline')
            write_json(output/'source_initialization_guard.json',dict(original_baseline=str(frozen_baseline),trials=repairs,selected_fraction=fraction,one_global_control_state=True,no_per_frame_or_per_shot_repositioning=True))
        if saved is None and not document.get('programme_structure',{}).get('enabled') and (action.get('propose_rotation_path') or action.get('structure_enabled')) and base.turn_factors:
            x=choose_source_path_hypothesis(problem,x,base.turn_factors,output,frozen_baseline)
        elif saved is not None and action and base.turn_factors:
            write_json(output/'source_path_hypotheses.json',dict(seed_selected=False,
                exact_resume_state_preserved=True,parameter_sha256=digest(start_parameter)))
        tick=time.perf_counter()
        need_first_jacobian=not residual_only_replay and (not repair or (max_accepted!=0 and proposal is None))
        log.write(json.dumps(dict(event=('initial_linearization_start' if need_first_jacobian
                                        else 'initial_replay_residual_start'),setup_seconds=tick-started))+'\n')
        first=problem.evaluate(x,need_first_jacobian)
        first_J=time.perf_counter()-tick if need_first_jacobian else None
        if repair:
            from .scoped_candidate import require_full_repair_rows,verify_import_projection
            coverage=require_full_repair_rows(problem,first,jacobian=need_first_jacobian)
            write_json(output/'initial_repair_factor_rows.json',coverage)
            if saved is not None:
                from .weighted_blocks import signature
                current=first['residual']
                saved_sha=str(saved['scoped_weighted_residual_sha256'])
                record=dict(original_weighted_residual_sha256=saved_sha,rows=len(current),
                            weighted_cost=float(current@current/2))
                if 'scoped_weighted_residual' in saved:
                    prior=saved['scoped_weighted_residual']
                    if signature(prior)!=saved_sha:
                        raise ValueError('Saved weighted residual changed')
                    np.testing.assert_allclose(current,prior,rtol=0,atol=2e-8,
                                               err_msg='Exact resume changed actual weighted rows')
                    record.update(resumed_weighted_residual_sha256=signature(current),
                                  max_abs_difference=float(np.max(np.abs(current-prior))))
                else:
                    current_sha=signature(np.round(current,9))
                    if current_sha!=saved_sha:
                        raise ValueError('Exact resume changed the weighted rows after 1e-9 quantization')
                    record.update(resumed_weighted_residual_sha256=current_sha,quantization=1e-9)
                write_json(output/'resumed_residual.json',record)
            if verify_action_direction:
                from .programme_repair_factors import repair_direction_check
                write_json(output/'repair_direction_check.json',repair_direction_check(problem,base,x[17:]))
            if import_receipt is not None:
                projection_check = verify_import_projection
                if repair.get('registered_camera_transition'):
                    from .scoped_candidate import record_import_reprojection
                    projection_check = record_import_reprojection
                projection_check(problem,import_receipt,repair['parent_result'])
                import_receipt.update(revised_evidence_sha256=digest(source_evidence),
                    active_columns=problem.active_parameter_indices.tolist(),weighted_blocks=coverage)
                if preserve_context:
                    with np.load(repair['parent_result'], allow_pickle=False) as parent_result:
                        parent_body_rows = int(parent_result['source_observation_objective_use'].sum())*2
                    body_rows = len(next(b for b in first['weighted_blocks'] if b.name=='body_pixels').residual)
                    before = parent_packet['scoped_weighted_residual']
                    after = first['residual']
                    other_before, other_after = before[parent_body_rows:], after[body_rows:]
                    import_receipt['same_pose_objective'] = dict(
                        parent_body_scalar_rows=parent_body_rows, revised_body_scalar_rows=body_rows,
                        parent_body_cost=float(before[:parent_body_rows]@before[:parent_body_rows]/2),
                        revised_body_cost=float(after[:body_rows]@after[:body_rows]/2),
                        parent_nonbody_scalar_rows=len(other_before), revised_nonbody_scalar_rows=len(other_after),
                        nonbody_max_abs_difference=(float(np.max(abs(other_before-other_after)))
                            if other_before.shape==other_after.shape else None))
                    if registry := repair.get('phase_objective_replay_registry'):
                        from .scoped_candidate import compare_objective_replay
                        if digest(registry['path']) != registry['sha256']:
                            raise ValueError('Parent named weighted rows changed')
                        named=json.loads(Path(registry['path']).read_text(encoding='utf-8'))['blocks']
                        declared={'body_pixels','actual_model_com_acceleration'}
                        declared.update(b.name for b in first['weighted_blocks']
                                        if b.name.endswith('/flight_dense_com_acceleration'))
                        import_receipt['same_pose_named_objective']=compare_objective_replay(
                            before,named,first['weighted_blocks'],declared)
                    else:
                        np.testing.assert_allclose(other_after,other_before,rtol=0,atol=2e-8,
                            err_msg='Observation-only refit changed fixed non-body residuals at the baseline pose')
                write_json(output/'scoped_import.json',import_receipt)
        if action:
            record_action_factors(problem,first,output/'initial_action_factors.json',jacobian=need_first_jacobian)
            if need_first_jacobian and (verify_action_direction or save_linear_cache
                    or (saved is None and (warm_start is None or diagnostic_profile)
                        and problem.action_factors.whole_skate is None)):
                action_direction_check(problem,x,first,output/'weighted_direction_check.json')
            else:
                log.write(json.dumps(dict(event='action_direction_diagnostic_deferred',
                    requested_by='--verify-action-direction',complete_trial_guards_retained=True))+'\n')
        if save_linear_cache:
            snapshot_start=time.perf_counter()
            cache=output/'linear_cache';cache.mkdir()
            for name,a in(('data',first['jac'].data),('indices',first['jac'].indices),('indptr',first['jac'].indptr),('residual',first['residual']),('x',x)):np.save(cache/(name+'.npy'),a)
            write_json(cache/'identity.json',dict(shape=list(first['jac'].shape),prepared_input_sha256=digest(prepared/'input.npz'),prepared_observations_sha256=digest(ref.observations_path),objective_policy_sha256=digest(output/'objective_policy.json'),actual_weighted_CSR=True))
            log.write(json.dumps(dict(event='first_J_snapshot',seconds=time.perf_counter()-snapshot_start))+'\n')
        write_json(output/'weighted_registry.json',verify(first['weighted_blocks'],first['residual'],first['jac']))
        write_json(output/'initial_metrics.json',dict(groups=body_groups(problem,first),weighted_parts={b.name:float(b.residual@b.residual/2)for b in first['weighted_blocks']},structure=first['gate']))
        from .programme_quality_guard import build_programme_guards
        guards=build_programme_guards(problem,base,ref,mass,document,first,original,
            guard_observations,use_saved_source_baseline=frozen_baseline is not None)
        guard,source_checks=guards.check,guards.source_checks
        baseline,torso_before,turn_before=guards.baseline,guards.torso_before,guards.turn_before
        joint_peaks,surface_peak=guards.joint_peaks,guards.surface_peak
        flight_guard,dense_flight_guard,cavity_trial_guard=(
            guards.flight_guard,guards.dense_flight_guard,guards.cavity_trial_guard)
        problem.additional_trial_quality=guard
        if repair:
            from .scoped_candidate import weighted_residual_identity
            problem.accepted_value_checkpoint=weighted_residual_identity
        proposal_surfaces={}
        if repair:
            from .programme_quality_guard import ScopedProgrammeGuard
            saved_guard=None
            if saved is not None:
                guard_path=old_stage/'scoped_guard_baseline.npz'
                if digest(guard_path)!=str(saved['scoped_guard_baseline_sha256']):
                    raise ValueError('Exact resume changed the frozen scoped guard baseline')
                saved_guard=load(guard_path)
            scoped_guard=ScopedProgrammeGuard(problem,base,repair,first,x,saved=saved_guard)
            guard_path=output/'scoped_guard_baseline.npz'
            if saved is None:
                np.savez_compressed(guard_path,**scoped_guard.checkpoint())
            else:
                import shutil
                shutil.copyfile(old_stage/'scoped_guard_baseline.npz',guard_path)
            problem.checkpoint_extra['scoped_guard_baseline_sha256']=np.array(digest(guard_path))
            problem.full_candidate_guard=scoped_guard.checks
            from .programme_skate_replay import ScopedSurfaceGuard
            surface_cost_path=output/'scoped_parent_costs.json'
            if saved is None:
                residual=first['residual']
                costs=[float(residual@residual/2),first['weighted_parts']['surface_intersection']]
                write_json(surface_cost_path,costs)
            else:
                previous=old_stage/surface_cost_path.name
                if digest(previous)!=str(saved['scoped_parent_costs_sha256']):
                    raise ValueError('Exact resume changed the scoped parent objective costs')
                costs=json.loads(previous.read_text(encoding='utf-8'))
                surface_cost_path.write_bytes(previous.read_bytes())
            problem.checkpoint_extra['scoped_parent_costs_sha256']=np.array(digest(surface_cost_path))
            parent_x=np.r_[x[:17],np.zeros(problem.body.size)]
            if preserve_context:
                parent_x=x if saved is None else saved['scoped_parent_parameter_vector']
                problem.checkpoint_extra['scoped_parent_parameter_vector']=parent_x.copy()
            problem.scoped_surface_trial=ScopedSurfaceGuard(problem,base,document,parent_x,output,costs,
                                                           proposal_surfaces=proposal_surfaces)
            retained_path=old_stage/'retained_surface.json' if saved is not None else None
            if motion_spec is not None and retained_path is not None and retained_path.is_file():
                problem.scoped_surface_trial.bind_current_scan(x,retained_path)
        if problem.action_factors.contour is not None:
            problem.early_source_trial_quality=lambda z: source_checks(problem.action_factors.source_trial_rows(z[17:]))
        if source_conditioned_step:
            if not gpu_linear or not action.get('structure_enabled') or problem.action_factors.contour is None:
                raise ValueError('Source-conditioned step requires the full programme physics and GPU objective')
            if step_policy:
                limit=np.full(problem.size,float(step_policy['rotation_control_component_rad']))
                limit[root_columns]=float(step_policy['root_control_component_m'])/ref.binding.ratio
                if 'shoe_rotation_control_component_rad' in step_policy:
                    limit[17+problem.body.state.body_size:]=float(step_policy['shoe_rotation_control_component_rad'])
                problem.source_control_step_base=limit.copy()
                problem.source_proposal_options=dict(retain_affine_cuts=bool(step_policy.get('retain_affine_cuts',False)),
                    affine_guard_reserve_fraction=float(step_policy.get('affine_guard_reserve_fraction',0.)),
                    early_nonlinear_ready_feedback=bool(step_policy.get('early_nonlinear_ready_feedback',False)),early_complete_nonlinear_proposal=bool(step_policy.get('early_complete_nonlinear_proposal',False)),
                    check_fraction_before_refinement=bool(not preserve_context
                        and (document.get('programme_exmr') or document.get('programme_audit_repair'))
                        and step_policy.get('early_complete_nonlinear_proposal')),
                    refine_failed_full_checks=preserve_context)
                local_feedback=bool(step_policy.get('local_source_trust_feedback',{}).get('enabled'))
                inherited=None
                if local_feedback and start_packet is not None and 'source_numerical_step_limit'in start_packet:
                    prior=np.asarray(start_packet['source_numerical_step_limit'],float)
                    prior_base=np.asarray(start_packet['source_numerical_step_base'],float)
                    if prior.shape!=limit.shape or prior_base.shape!=limit.shape or not np.isfinite(prior).all() or np.any(prior<=0) or np.any(prior>prior_base):
                        raise ValueError('Saved numerical trust controls changed layout or domain')
                    np.testing.assert_array_equal(prior_base,limit)
                    fraction=float(start_packet['source_numerical_accepted_fraction'])
                    agreement=float(start_packet['source_numerical_model_agreement'])
                    growth=2. if fraction==1. and agreement>.75 else 1.
                    limit=np.minimum(limit,growth*prior)
                    inherited=dict(parameter_sha256=digest(start_parameter),growth=growth,
                        preceding_accepted_fraction=fraction,preceding_model_agreement=agreement,
                        contracted_controls=int(np.count_nonzero(limit<prior_base)))
                trust_seed=step_policy.get('numerical_trust_seed')
                if local_feedback and trust_seed and (start_packet is None or 'source_numerical_step_limit'not in start_packet):
                    if digest(trust_seed['path'])!=trust_seed['sha256']:raise ValueError('Numerical trust seed changed')
                    proposal=load(trust_seed['path']);np.testing.assert_array_equal(proposal['x'],x)
                    selected=proposal['selection'];expected=getattr(problem,'active_parameter_indices',np.arange(17,problem.size))
                    np.testing.assert_array_equal(selected,expected);learned=proposal['numerical_trust_limit']
                    if learned.shape!=selected.shape or not np.isfinite(learned).all() or np.any(learned<=0) or np.any(learned>limit[selected]):
                        raise ValueError('Invalid saved local numerical trust')
                    limit[selected]=learned
                    inherited=dict(numerical_direction_seed=trust_seed,accepted_motion_from_seed=False,
                        contracted_controls=int(np.count_nonzero(limit<problem.source_control_step_base)))
                problem.source_control_step_limit=limit
                if local_feedback:
                    problem.source_nonlinear_direction_quality=lambda z: source_checks(problem.action_factors.source_trial_rows(z[17:],include_unassigned=True))
                    problem.early_source_trial_quality=problem.source_nonlinear_direction_quality
                write_json(output/'source_step_trust.json',dict(policy=step_policy,inherited_numerical_trust=inherited,
                    meaning='Local optimization trust box; not anatomical ROM, accuracy tolerance, or per-frame clipping.',
                    all_global_controls_still_coupled=True, frozen_root=freeze_root))

            archived = step_policy.get('archived_source_direction')
            if archived is not None:
                archive_path = Path(archived['path'])
                if cavity_trial_guard is None or digest(archive_path) != archived['sha256']:
                    raise ValueError('Archived direction requires exact identity and the cavity trial guard')
                packet = load(archive_path)
                np.testing.assert_array_equal(packet['x'], x)
                selection = getattr(problem, 'active_parameter_indices', np.arange(17, problem.size))
                np.testing.assert_array_equal(packet['selection'], selection)
                move = packet['direction']
                learned = packet['numerical_trust_limit']
                if (move.shape != selection.shape or learned.shape != selection.shape
                        or not np.isfinite(move).all() or not np.isfinite(learned).all()
                        or np.any(learned <= 0.) or np.any(learned > problem.source_control_step_limit[selection])
                        or np.any(np.abs(move) > learned + 1e-12)):
                    raise ValueError('Archived direction changed control support or its learned trust box')
                problem.archived_source_direction = dict(move=move, limits=learned,
                    path=str(archive_path), sha256=archived['sha256'], residual_only=residual_only_replay)
            from .programme_source_step import all_source_margins
            complete_guard_feedback=bool(step_policy.get('local_source_trust_feedback',{}).get('include_existing_structure_and_body_guards'))
            proposal_context={}
            def proposal_margins(value):
                margins=all_source_margins(problem,value,baseline,turn_before,torso_before,guard_observations)
                if complete_guard_feedback:
                    from .programme_guard_proposals import ProgrammeGuardProposals
                    context=ProgrammeGuardProposals(problem,value,margins,guard,joint_peaks,surface_peak,
                        signed_joint_domains=bool(step_policy.get('signed_joint_proposal_domains',False)),
                        flight_guard=flight_guard,dense_flight_guard=dense_flight_guard,
                         cavity_trial_guard=cavity_trial_guard)
                    proposal_context['current']=context
                    return context.margins
                return margins
            problem.source_conditioned_margins=proposal_margins
            if complete_guard_feedback:
                if not local_feedback:raise ValueError('Complete guard feedback requires local numerical trust')
                problem.source_nonlinear_direction_quality=lambda z: proposal_context['current'].check(z)
                problem.release_source_proposal=proposal_context.clear
        if diagnostic_profile:problem.image_safe_trials=False
        quality=dict(source=baseline,torso=torso_before,turn_episodes=turn_before,stage_reset_allowed=False)
        if population is not None:quality['body_observation_reference']=population
        if 'body_source_revision' in original:quality['body_source_revision']=original['body_source_revision']
        if flight_guard is not None:quality['flight_guard']=flight_guard.record()
        if dense_flight_guard is not None:quality['dense_flight_guard']=dense_flight_guard.record()
        if cavity_trial_guard is not None:
            quality['cavity_collar_trial_guard'] = cavity_trial_guard.record()
        write_json(output/'primary_quality_baseline.json',quality);problem.jacobian_seconds_hint=first_J or 0.
        motion_proposals=()
        if motion_spec is not None:
            from .scoped_motion_step import scoped_proposals, trial_receipt
            problem.checkpoint_extra['scoped_motion_targets_sha256']=np.array(motion_spec['sha256'])
            selected,directions,scale,measurements=scoped_proposals(problem,first,x,guards,scoped_guard,
                                                                      guard_observations,motion_spec,output)
            # Release the programme CSR before replaying independent full states.
            flight_prefix='episode/entry_flight_core/'
            baseline_for_trials=dict(residual=first['residual'], weighted_blocks=[b for b in first['weighted_blocks']
                if b.name.startswith(flight_prefix)])
            del first
            motion_proposals=trial_receipt(problem,baseline_for_trials,selected,directions,scale,measurements,output,motion_spec)
            del baseline_for_trials
        else:
            del first
        print(json.dumps(dict(event='primary_fit_start',frames=len(ref.times),variables=problem.size,first_full_J_seconds=first_J,wall_seconds=wall_seconds)),flush=True)
        remaining=None if wall_seconds is None else max(30.,wall_seconds-(time.perf_counter()-started)-30.)
        proposals=motion_proposals
        if proposal is not None:
            from .scoped_candidate import proposal_vector
            from .weighted_blocks import signature
            proposed=[]
            for path in map(Path,proposal):
                vector=proposal_vector(problem,path,repair['parent_sha256'],
                                       parent_vector=parent_x if preserve_context else None)
                proposed.append((path.stem,vector))
                if preserve_context:
                    proposal_surfaces[signature(vector)]=path.parent.parent/'retained_surface.json'
            proposals=tuple(proposed)
            write_json(output/'proposal_inputs.json',[
                dict(path=str(Path(path).resolve()), sha256=digest(path)) for path in proposal])
        result,report=problem.solve(x,RunPolicy(wall_seconds=remaining,max_accepted=max_accepted,max_outer=1,allow_penalty_growth=False,stagnation_window=12),proposals=proposals,proposal_only=proposal_only or motion_spec is not None)
        if freeze_root:np.testing.assert_array_equal(result[root_columns],profile_root)
        if len(protected_columns):np.testing.assert_array_equal(result[protected_columns],protected_values)
        if problem.action_factors.whole_skate is not None and not repair:
            problem.action_factors.whole_skate.associate(result[17:])
            problem.cache=problem.cache_x=None
        final=problem.evaluate(result,False)
        full_checks=guard(final,.05)
        if repair:
            reused_surface=None
            if saved is not None and (old_stage/'retained_surface.json').is_file():
                reused_surface=json.loads((old_stage/'retained_surface.json').read_text(encoding='utf8'))
                if digest(reused_surface['surface_path'])!=reused_surface['surface_sha256']:
                    raise ValueError('Resume changed the retained surface cache')
            problem.scoped_surface_trial.finalize(result,final,reused=reused_surface)
            full_checks.update(scoped_guard.checks(result,final))
            write_json(output/'final_repair_factor_rows.json',require_full_repair_rows(problem,final))
            write_json(output/'opening_curvature_validation.json',scoped_guard.opening_validation(result,final))
        write_json(output/'final_metrics.json',dict(groups=body_groups(problem,final),
            weighted_parts={b.name:float(b.residual@b.residual/2)for b in final['weighted_blocks']},
            structure=final['gate'],primary_guards=full_checks,
            physical_diagnostics={key:final.get('action_metrics',{}).get(key) for key in (
                'opening_source_standing','opening_lunge','anatomical_joint_domain','surface_intersection',
                'source_supported_grasp','actual_model_com_acceleration','confirmed_flight_dense_com')}))
        if action:record_action_factors(problem,final,output/'final_action_factors.json',jacobian=False)
        for factor in base.factors:
            if type(factor).__name__=='ProgrammeJointLimits':factor.export(result[17:],output/'anatomical_frames.npz')
            if type(factor).__name__=='ModelCOMMotionFactor':
                factor.export(result[17:],output/'com_physics_quadrature.npz',
                    parameter_sha256=digest(output/'solve/candidate.npz'),source_evidence_sha256=digest(source_evidence))
        export_started=time.perf_counter()
        candidate=absolute_reference(ref,problem.body.state.current_curve(result[17:]),root=prepared);candidate.relative_skate_curve=problem.body.state.shoe_current_curve(result[17:]);candidate.binding=copy.copy(ref.binding);candidate.binding.reference=candidate
        packet=export_candidate(prepared,output,candidate,camera,info,document.get('supports',[]),write=False)
        native_state=candidate.at(candidate.times)
        C,Rot=mass.evaluate(native_state,np.zeros((len(candidate.times),69)))
        packet['com_world_mid']=mass.com(C)
        if document.get('programme_exmr') or document.get('programme_audit_repair'):
            packet['com_projection_world_mid']=packet['com_world_mid'].copy()
            packet['com_projection_world_mid'][:,2]=0.
            packet['trajectory_reference']=np.array('model_com')
            key='programme_audit_repair' if document.get('programme_audit_repair') else 'programme_exmr'
            packet[key+'_json']=np.array(json.dumps(document[key],sort_keys=True))
        if document.get('trajectory_reference')=='model_com':
            from .programme_com import export_com_diagnostics
            packet.update(export_com_diagnostics(mass,candidate.times,C,Rot))
            packet.update(com_physics_quadrature_path=np.array(str(output/'com_physics_quadrature.npz')),
                com_physics_quadrature_sha256=np.array(digest(output/'com_physics_quadrature.npz')))
        elif document.get('programme_exmr') or document.get('programme_audit_repair'):
            from .programme_com import export_com_diagnostics
            packet.update(export_com_diagnostics(mass,candidate.times,C,Rot))
        if action:
            body_fk=fk_state(candidate,native_state,np.zeros((len(candidate.times),69)))
            packet['native_body_local_R_mid']=body_fk['local_R']
            packet['native_body_FK_world_R_mid']=body_fk['Q'][:,None]@body_fk['frames']
            packet['source_action_ledger_sha256']=np.array(digest(source_evidence))
        if repair and (lunge := repair.get('opening_lunge')):
            packet['opening_lunge_prior_json']=np.array(json.dumps(lunge,sort_keys=True))
            left, right = lunge['right_support_pts']
            packet['opening_lunge_inferred_contact_mask']=(ref.p['pts']>=left)&(ref.p['pts']<=right)
        packet.update(P_velocity_world_mps=candidate.root_derivative(candidate.times,1)*candidate.binding.ratio,source_shot_ids=ref.p.get('shot_ids',np.full(len(ref.times),'FS_cam7')),trajectory_evidence_status=np.where(np.asarray(problem.body.obs['use']).sum(1)>=4,'source_constrained_estimate','temporal_inference'),position_uncertainty_status=np.full(len(ref.times),'conditional_scale_and_depth; no independent accuracy acceptance'),ice_plane_known=np.array(ref.ice_plane_known),sequence_contact_modes=problem.action_factors.modes.modes,sequence_contact_status=problem.action_factors.modes.status,
            shared_betas=np.asarray(ref.p['shared_betas']).copy(),shared_body_scale=np.asarray(ref.p['body_scale']).copy())
        from .actual_observation_ledger import update_actual_observation_ledger
        update_actual_observation_ledger(packet,problem.body)
        packet['source_observation_objective_known']=np.array(True)
        fitted=output/'fitted';fitted.mkdir(exist_ok=True)
        pending=fitted/'result.pending.npz'
        pack_started=time.perf_counter()
        with pending.open('xb') as stream:
            np.savez_compressed(stream,**packet)
        pending.replace(fitted/'result.npz')
        log.write(json.dumps(dict(event='result_export',seconds=time.perf_counter()-export_started,
            compression_seconds=time.perf_counter()-pack_started,single_atomic_write=True))+'\n')
        summary=dict(parameter=str(output/'solve/candidate.npz'),result=str(output/'fitted/result.npz'),source_frames=len(ref.times),whole_seconds=sec[[0,-1]].tolist(),accepted_steps=parent_steps+problem.accepted,source_evidence=str(source_evidence),source_evidence_sha256=digest(source_evidence),additional_accepted_steps=problem.accepted,retained_step=parent_steps+report['selection']['retained_step'],stop=report['stop'],first_full_J_seconds=first_J,wall_seconds=time.perf_counter()-started,engineering_ready=True,trajectory_candidate=True,external_validation_status='not_evaluated_here',source_visual_review='pending',accuracy_accepted=False,ice_plane_known=ref.ice_plane_known,primary_guard_baseline=str(output/'primary_quality_baseline.json'),no_per_shot_alignment=True)
        summary.update(root_profile_fixed=freeze_root,diagnostic_profile=diagnostic_profile,
            source_protected_initialization=protected_source_evidence is not None,
            original_primary_guards_pass=not any(v['rejected']for v in full_checks.values()),
            trajectory_candidate=not diagnostic_profile)
        write_json(output/'run_summary.json',summary);write_json(output/'result_status.json',{k:summary[k]for k in ('engineering_ready','trajectory_candidate','external_validation_status','source_visual_review','accuracy_accepted')});print(json.dumps(dict(event='trajectory_primary_complete',accepted=problem.accepted,result=summary['result'])),flush=True)
    execution.close();return summary

def main():
    ap=argparse.ArgumentParser(epilog=BODY_SKATE_FIT_HELP)
    for name in ('project','prepared','output'):ap.add_argument('--'+name,type=Path,required=True)
    ap.add_argument('--source-evidence',type=Path,help='Versioned objective document on the same immutable prepared inputs')
    ap.add_argument('--wall-seconds',type=float,help='Optional explicit wall budget; omitted means no wall budget')
    ap.add_argument('--max-accepted',type=int,help='Optional accepted-step checkpoint boundary; omitted means no accepted-step budget')
    ap.add_argument('--memory-gib',type=float,default=0.,help='Optional Windows process commit ceiling in GiB; 0 records telemetry only')
    ap.add_argument('--warm-start',type=Path,help='Same immutable input and prior, explicitly revised objective');ap.add_argument('--resume',type=Path);ap.add_argument('--gpu-linear',action='store_true');ap.add_argument('--device-batch',type=int,default=1024);ap.add_argument('--quality-baseline',type=Path)
    ap.add_argument('--scoped-import',type=Path,help='Verify exact scoped geometry, then bind a declared new objective')
    ap.add_argument('--proposal',type=Path,action='append',
                    help='Same-layout scoped controls to check on the complete imported objective, in order')
    ap.add_argument('--proposal-only',action='store_true',
                    help='Evaluate supplied proposals, then export the best retained state without a new linear step')
    ap.add_argument('--freeze-root',action='store_true');ap.add_argument('--diagnostic-profile',action='store_true')
    ap.add_argument('--protected-source-evidence',type=Path)
    ap.add_argument('--save-linear-cache',action='store_true',
        help='Save the first actual weighted CSR for trajectory_root_init or an explicit equivalence check')
    ap.add_argument('--verify-action-direction',action='store_true',
        help='Also run the centred full-state derivative diagnostic on a continuation')
    ap.add_argument('--source-conditioned-step',action='store_true',
        help='Try one guarded whole-state step accounting for near-limit source evidence before TRF')
    ap.add_argument('--scoped-motion-targets',type=Path,
        help='Generate a metric-constrained native motion proposal from bound source regions')
    ap.add_argument('--source-episode-choice',action='append',default=[],metavar='EPISODE=INDEX',help='Explicit conditional source association; preserves source identity unknown')
    a=ap.parse_args()
    choices={}
    for item in a.source_episode_choice:
        name,choice=item.rsplit('=',1)
        if name in choices:raise ValueError('Duplicate source episode hypothesis')
        choices[name]=int(choice)
    if a.output.exists():raise FileExistsError(a.output)
    from .memory_guard import ProcessMemoryGuard
    memory=ProcessMemoryGuard(a.output.parent/(a.output.name+'_resources'),a.memory_gib)
    try:run(a.project,a.prepared,a.output,wall_seconds=a.wall_seconds,max_accepted=a.max_accepted,resume=a.resume,gpu_linear=a.gpu_linear,device_batch=a.device_batch,quality_baseline=a.quality_baseline,freeze_root=a.freeze_root,diagnostic_profile=a.diagnostic_profile,protected_source_evidence=a.protected_source_evidence,source_episode_choices=choices,warm_start=a.warm_start,save_linear_cache=a.save_linear_cache,source_conditioned_step=a.source_conditioned_step,source_evidence=a.source_evidence,verify_action_direction=a.verify_action_direction,scoped_import=a.scoped_import,proposal=a.proposal,proposal_only=a.proposal_only,scoped_motion_targets=a.scoped_motion_targets)
    except MemoryError as error:
        write_json(a.output/'MEMORY_LIMIT.json',dict(status='host_allocation_failed',
            error_type=type(error).__name__,error=str(error),**memory.snapshot()))
        raise
    finally:memory.close()
if __name__=='__main__':main()
