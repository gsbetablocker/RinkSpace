"""Source-clock result catalog and read-only display geometry."""
from __future__ import annotations
from pathlib import Path
import hashlib,json
import mmap
import numpy as np
from .cache_use import cache_use, published_mesh_identity
from scipy.interpolate import BSpline
from rinkspace.storage import AssetStore
from rinkspace.metric_scale import estimate_uniform_scale
from .open_boot_topology import shell_triangles as open_shell_triangles


MESH_CACHE_SCHEMA='rinkspace.viewer-mesh-cache.v5'
HAND_POSE_SCHEMA='rinkspace.hand-local-R.v1'
HAND_MEAN_CONVENTION='flat_hand_mean=True; actual local rotations; no additive mean'


def uses_legacy_presentation(catalog):
    """Keep the original viewer layout only for the legacy event and programme."""
    from rinkspace.event_profile import LEGACY

    if LEGACY is None or LEGACY.viewer_config is None:
        return False
    profile = getattr(catalog, "profile", None)
    return ((profile is None or profile.directory == LEGACY.directory)
            and catalog.config.get("event", LEGACY.event_id) == LEGACY.event_id
            and catalog.config.get("programme") == LEGACY.viewer_config.parent.name)


def programme_body_presentation():
    """Body and separate footwear materials, opening in 3D perspective free view."""
    return dict(trajectory_reference='com',initial_view='free',initial_wear_inspection=False,
                initial_boot_opacity=.62,initial_visible=dict(surface=True,skeleton=False,shoes=True,
                trajectory=False,pelvis=False,com=False,blade_material=True,contact=False,com_projection=False,
                pelvis_trajectory=False,boards=True,rink_lines=True))


def load_npz(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}

def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def _positive_scalar(value,label):
    value=float(np.asarray(value))
    if not np.isfinite(value) or value<=0:raise ValueError('Invalid '+label)
    return value


def _array(value,shape,label):
    value=np.asarray(value)
    if value.shape!=shape or not np.isfinite(value).all():raise ValueError('Invalid '+label)
    return value


def _rotations(value,shape,label):
    value=_array(value,shape,label)
    if not np.allclose(np.swapaxes(value,-1,-2)@value,np.eye(3),rtol=0,atol=1e-6) or not np.allclose(np.linalg.det(value),1.,rtol=0,atol=1e-6):
        raise ValueError('Invalid proper rotation: '+label)
    return value


def _faces(value,vertices,label):
    value=np.asarray(value)
    if value.dtype.kind not in 'iu' or value.ndim not in (2,3) or value.shape[-1]!=3 or (value.ndim==3 and value.shape[0]!=2) or np.any(value<0) or np.any(value>=vertices):
        raise ValueError('Invalid '+label)
    return value.astype(np.int32,copy=False)


def _text_scalar(value,label):
    value=np.asarray(value)
    if value.shape!=() or value.dtype.kind!='U' or not str(value):raise ValueError('Invalid '+label)
    return value


def hand_state(saved,n,variant):
    """Read actual local hand rotations; legacy results keep their default tail."""
    fields=('hand_pose_schema_version','hand_pose_origin','hand_mean_convention','hand_prior_sha256')
    metadata={key:str(_text_scalar(saved[key],key)) for key in fields if key in saved}
    schema=metadata.get('hand_pose_schema_version')
    if schema is not None and schema!=HAND_POSE_SCHEMA:raise ValueError('Unsupported hand pose schema: '+schema)
    if 'hand_mean_convention' in metadata and metadata['hand_mean_convention']!=HAND_MEAN_CONVENTION:
        raise ValueError('Unsupported hand mean convention')
    requires_hand=schema is not None or any('exmr_hand_nofoot' in str(variant.get(key,'')) for key in ('id','label','prior_label','result'))
    if 'hand_local_R_mid' not in saved:
        if requires_hand:raise ValueError('Explicit hand-schema/ExMR candidate is missing hand_local_R_mid')
        return None,dict(available=False,origin='legacy default tail; no estimated hand channel')
    if schema is not None and any(key not in metadata for key in fields):
        raise ValueError('Declared hand schema requires hand origin, mean convention and prior SHA256')
    hands=_rotations(saved['hand_local_R_mid'],(n,2,15,3,3),'hand_local_R_mid')
    return hands,dict(available=True,**metadata)


def source_support_state(saved,n):
    """Copy distinct saved source labels/masks, without deriving contact."""
    out={}
    for target in ('source_action_phase','source_support_mode','source_support_confidence','support_image_in_optimization'):
        key=target+'_mid' if target+'_mid' in saved else target
        if key not in saved:continue
        values=np.asarray(saved[key])
        shapes=((n,),(n,2)) if target in ('source_action_phase','support_image_in_optimization') else ((n,2),)
        if values.shape not in shapes:raise ValueError('Invalid '+key)
        if target=='support_image_in_optimization':
            if values.dtype.kind!='b':raise ValueError('Invalid '+key)
        elif target=='source_support_confidence':
            if values.dtype.kind not in 'fiu' or not np.isfinite(values).all() or np.any((values<0)|(values>1)):raise ValueError('Invalid '+key)
        elif values.dtype.kind!='U':raise ValueError('Invalid '+key)
        out[target]=values.copy()
    return out


def motion_diagnostics_state(saved,n,ratio,required=()):
    """Read saved diagnostics once; never estimate COM or material points.

    The three blade stations are fixed material identities, ordered rear,
    middle, front on each existing foot 0/1. A moving witness is a separate
    contact candidate and cannot substitute for a material station.
    """
    fields={'com_world_mid':((n,3),'com_world_mid'),
            'blade_material_world_mid':((n,2,3,3),'blade_material_world_mid'),
            'skate_witness_world_mid':((n,2,3),'skate_witness')}
    if not isinstance(required,(list,tuple)) or any(key not in fields for key in required):
        raise ValueError('Invalid required_saved_diagnostics')
    for key in required:
        if key not in saved:raise ValueError('Required saved motion diagnostic is absent: '+key)
    return {target:_array(saved[key],shape,key)*ratio
            for key,(shape,target) in fields.items() if key in saved}


def skate_state(saved,n,ratio):
    """Read the versioned, already attached skate without another transform.

    The legacy 48 landmarks remain observations only. All geometry and lengths
    receive exactly the same display-unit reexpression as the saved body.
    """
    out={key:_text_scalar(saved[key],key) for key in ('template_version','binding_version','parameter_provenance_json')}
    if not isinstance(json.loads(str(out['parameter_provenance_json'])),dict):raise ValueError('Invalid parameter provenance')
    for part in ('lower','upper','cavity','footbed'):
        source='skate_'+part+'_world_mid';points=np.asarray(saved[source])
        if points.ndim!=4 or points.shape[:2]!=(n,2) or points.shape[2]<3 or points.shape[-1]!=3 or not np.isfinite(points).all():raise ValueError('Invalid '+source)
        out['skate_'+part]=points*ratio
        if part!='footbed':
            key='skate_'+part+'_faces';faces=_faces(saved[key],points.shape[2],key)
            if faces.ndim!=2 or not len(faces):raise ValueError('Invalid shared topology: '+key)
            out[key]=faces
    parts=np.asarray(saved['skate_lower_face_parts'])
    if parts.shape!=(len(out['skate_lower_faces']),) or parts.dtype.kind!='U' or np.any(parts==''):raise ValueError('Invalid skate lower face parts')
    out['skate_lower_face_parts']=parts
    regions=np.asarray(saved['skate_upper_region_ids'])
    if regions.shape!=(len(out['skate_upper_faces']),) or regions.dtype.kind not in 'iu' or np.any(~np.isin(regions,[0,1,2,3])):raise ValueError('Invalid skate upper regions')
    out['skate_upper_region_ids']=regions
    edge=np.asarray(saved['skate_edge_world_mid'])
    if edge.ndim!=5 or edge.shape[:3]!=(n,2,2) or edge.shape[3]<2 or edge.shape[-1]!=3 or not np.isfinite(edge).all():raise ValueError('Invalid exact skate edges')
    out['skate_edge']=edge*ratio
    for part in ('witness','reference','origin'):
        key='skate_'+part+'_world_mid'
        out['skate_'+part]=_array(saved[key],(n,2,3),key)*ratio
    out['skate_R']=_rotations(saved['skate_R_world_mid'],(n,2,3,3),'skate T_WB rotation')
    out['skate_clearance_m']=_array(saved['skate_clearance_m_mid'],(n,2),'skate clearance')*ratio
    gap=np.asarray(saved['skate_support_gap_m_mid'])
    if gap.shape!=(n,) or np.isinf(gap).any():raise ValueError('Invalid skate support candidate height')
    out['skate_support_gap_m']=gap*ratio
    mode=np.asarray(saved['skate_contact_mode_mid'])
    if mode.shape!=(n,2) or mode.dtype.kind!='U' or np.any(~np.isin(mode,['unknown','airborne','glide','pick'])):raise ValueError('Invalid skate contact mode')
    out['skate_contact_mode']=mode
    confidence=_array(saved['skate_contact_confidence_mid'],(n,2),'skate contact confidence')
    if np.any((confidence<0)|(confidence>1)):raise ValueError('Invalid skate contact confidence')
    out['skate_contact_confidence']=confidence
    if 'skate_collar_boundary' in saved:
        ids=np.asarray(saved['skate_collar_boundary'])
        if ids.ndim!=1 or len(ids)<3 or ids.dtype.kind not in 'iu' or np.any(ids<0) or np.any(ids>=out['skate_upper'].shape[2]):raise ValueError('Invalid skate collar boundary')
        out['skate_collar_boundary']=ids
    return out


def footwear_state(saved,n,ratio):
    """Validate/cache saved footwear, without evaluating or deforming it.

    All world points and distance metrics share the candidate's length unit.
    Fixed topology, rotations, angles and deformation coefficients do not scale.
    No shoe surface or diagnostics are invented for historical results.
    """
    out={}
    if 'skate_mesh_local_m' in saved:
        mesh=np.asarray(saved['skate_mesh_local_m'])
        if mesh.ndim!=3 or mesh.shape[0]!=2 or mesh.shape[-1]!=3 or not np.isfinite(mesh).all():
            raise ValueError('Invalid ankle-local skate surface')
        faces=_faces(saved['skate_mesh_faces'],mesh.shape[1],'skate_mesh_faces')
        parts=np.asarray(saved['skate_mesh_parts']);regions=np.asarray(saved['skate_mesh_regions'])
        if parts.dtype.kind!='U' or faces.ndim!=2 or parts.shape!=regions.shape or len(parts)!=len(faces):
            raise ValueError('Invalid skate assembly topology')
        out.update(skate_mesh_local_m=mesh*ratio,skate_mesh_faces=faces,skate_mesh_parts=parts,skate_mesh_regions=regions,
                   skate_ankle_origin=_array(saved['skate_ankle_origin'],(n,2,3),'skate_ankle_origin')*ratio,
                   skate_ankle_rotation=_rotations(saved['skate_ankle_rotation'],(n,2,3,3),'skate_ankle_rotation'))
        cavity_fields=('skate_cavity_local_m','skate_cavity_faces')
        if any(key in saved for key in cavity_fields):
            if not all(key in saved for key in cavity_fields):
                raise ValueError('Ankle-local skate cavity requires vertices and faces')
            cavity=np.asarray(saved['skate_cavity_local_m'])
            if cavity.ndim!=3 or cavity.shape[0]!=2 or cavity.shape[1]<3 or cavity.shape[2]!=3 or not np.isfinite(cavity).all():
                raise ValueError('Invalid ankle-local skate cavity vertices')
            out.update(skate_cavity_local_m=cavity*ratio,
                       skate_cavity_faces=_faces(saved['skate_cavity_faces'],cavity.shape[1],'skate_cavity_faces'))
        if 'skate_edge_local_m' in saved:
            edges=np.asarray(saved['skate_edge_local_m'])
            if edges.ndim!=4 or edges.shape[:2]!=(2,2) or edges.shape[2]<2 or edges.shape[3]!=3 or not np.isfinite(edges).all():
                raise ValueError('Invalid ankle-local skate running edges')
            out['skate_edge_local_m']=edges*ratio
        from calibration.program_tracking.body_tracking.programme_skate_assembly import upper_motion_fields
        upper_motion=upper_motion_fields(saved,n,length_ratio=ratio)
        out.update(upper_motion,skate_upper_binding=_text_scalar(saved.get('skate_upper_binding',
            'saved_coefficients' if upper_motion else 'rigid_registered_ankle'),'skate upper binding'))
    for key in ('footwear_binding_applied_mask','body_refinement_window_mask'):
        if key in saved:
            mask=np.asarray(saved[key])
            if mask.shape!=(n,) or mask.dtype.kind!='b':raise ValueError('Invalid '+key)
            out[key]=mask
    if 'template_version' in saved:
        out.update(skate_state(saved,n,ratio))
        return out
    for source,target in [('boot_surface_world_mid','boot_surface'),('footbed_world_mid','footbed'),('cavity_world_mid','cavity'),('anchors_world_mid','anchors')]:
        if source not in saved:continue
        values=np.asarray(saved[source])
        if values.ndim!=4 or values.shape[:2]!=(n,2) or values.shape[-1]!=3 or not np.isfinite(values).all():raise ValueError('Invalid '+source)
        out[target]=values*ratio
    for target,source in [('boot_faces','boot_surface_faces'),('cavity_faces','cavity_faces')]:
        points='boot_surface' if target=='boot_faces' else 'cavity'
        if points in out:
            out[target]=_faces(saved[source],out[points].shape[2],source)
    if 'boot_surface' in out:
        if out['boot_surface'].shape[2]!=14:raise ValueError('Current boot surface schema requires the original 14 vertex ordering')
        np.testing.assert_array_equal(saved['boot_surface_world_mid'],saved['gear_world_mid'][:,:,:14])
        if 'boot_surface_region_ids' in saved:
            ids=np.asarray(saved['boot_surface_region_ids']);faces=out['boot_faces']
            if ids.shape!=faces.shape[:-1] or ids.dtype.kind not in 'iu':raise ValueError('Invalid boot face region IDs')
            out['boot_region_ids']=ids
        if 'collar_boundary' in saved:
            ids=np.asarray(saved['collar_boundary'])
            if ids.ndim not in (1,2) or (ids.ndim==2 and ids.shape[0]!=2) or ids.dtype.kind not in 'iu' or np.any(ids<0) or np.any(ids>=14):raise ValueError('Invalid collar boundary')
            out['collar_boundary']=ids
    if 'axes_world_mid' in saved:
        values=np.asarray(saved['axes_world_mid'])
        if values.ndim!=5 or values.shape[:2]!=(n,2) or values.shape[-2:]!=(2,3) or not np.isfinite(values).all():raise ValueError('Invalid axes_world_mid')
        out['axes']=values*ratio
    for points,source in [('anchors','anchor_labels'),('axes','axis_labels')]:
        if points in out:
            labels=np.asarray(saved[source])
            if labels.shape!=(out[points].shape[2],) or labels.dtype.kind not in 'US':raise ValueError('Invalid '+source)
            out[source]=labels
    if 'effective_ankle_relative_rotation_mid' in saved:
        out['effective_ankle_relative_rotation']=_rotations(saved['effective_ankle_relative_rotation_mid'],(n,2,3,3),'effective shank-foot relative rotation')
    if 'upper_deformation_mid' in saved:
        values=np.asarray(saved['upper_deformation_mid'])
        if values.ndim!=3 or values.shape[:2]!=(n,2) or not np.isfinite(values).all():raise ValueError('Invalid upper deformation coefficients')
        out['upper_deformation']=values
    for key in ('cavity_penetration_mid','heel_drift_mid','forefoot_error_mid','blade_tilt_rad_mid'):
        if key in saved:out[key.removesuffix('_mid')]=_array(saved[key],(n,2),key)*(1. if key=='blade_tilt_rad_mid' else ratio)
    return out


class ExposureClock:
    """Map elapsed monotonic time to the original exposure index, including loops."""

    def __init__(self, pts, time_base):
        from fractions import Fraction
        tick = Fraction(*map(int, time_base))
        intervals = [int(b)-int(a) for a,b in zip(pts, pts[1:])]
        self.seconds = np.array([float((int(p)-int(pts[0]))*tick) for p in pts])
        # The last exposure has no following PTS. Hold it for the preceding interval.
        self.duration = self.seconds[-1] + float(intervals[-1]*tick)
        self.nominal_rate = float(1/(tick*intervals[0]) if len(set(intervals))==1 else
                                  Fraction(len(intervals),sum(intervals))/tick)
        self.reset(0,0.)

    def reset(self, frame, now):
        self.anchor = float(now)
        self.start = self.seconds[frame]
        self.frame = frame

    def index(self, now, speed):
        source = (self.start + (now-self.anchor)*speed) % self.duration
        self.frame = int(np.searchsorted(self.seconds, np.nextafter(source,np.inf), side='right')-1)
        return self.frame


class ResultCatalog:
    """A comparison shares one source clock and one frozen display scene.

    source_run/scene_root/camera_snapshot accept Data-relative or absolute paths;
    metric_binding accepts project-relative or absolute paths by default; set
    metric_binding_base to "data" for Data-relative paths. A variant's result
    is source-run-relative or absolute, with its own metres_per_scene_unit (the
    saved scalar wins unless an equal explicit value is declared in the config).
    Omitting the new scene/scale options preserves the historical binding.
    """
    def __init__(self,project=None,data_root=None,config=None,*,profile=None):
        if profile is not None and config is not None:
            raise ValueError("Choose an event profile or an explicit viewer config")
        self.profile = None
        if config is None:
            from rinkspace.event_profile import resolve_profile
            self.profile = resolve_profile(profile)
            if self.profile.viewer_config is None:
                raise ValueError("No viewer config for this event")
            if profile is not None and project and Path(project).resolve() != self.profile.project:
                raise ValueError("Viewer project differs from event profile")
            project = project or self.profile.project
            config = Path(project) / self.profile.viewer_config.relative_to(self.profile.project)
        self.project=Path(project or Path(__file__).resolve().parents[3]).resolve()
        self.assets=AssetStore(self.project,data_root=data_root)
        self.data_root=Path(self.assets.data)
        self.config_path=Path(config)
        self.config=json.loads(self.config_path.read_text(encoding='utf8'))
        if self.profile is not None:
            if (self.config.get("event", self.profile.event_id) != self.profile.event_id
                    or self.config.get("programme", self.config_path.parent.name) != self.config_path.parent.name):
                raise ValueError("Viewer config differs from its event or programme")
        metric_base=self.config.get('metric_binding_base','project')
        if metric_base not in ('project','data'):raise ValueError('Invalid metric_binding_base: '+str(metric_base))
        self.root=self.data_root/self.config['source_run']
        self.packet=load_npz(self.root/'input.npz')
        self.pts=self.packet['pts'].astype(np.int64)
        if len(self.pts)<2 or np.any(np.diff(self.pts)<=0):raise ValueError('Source exposures must be ordered and unique')
        tb=np.asarray(self.packet.get('time_base',[1,12800]))
        if tb.shape!=(2,) or tb.dtype.kind not in 'iu' or np.any(tb<=0):raise ValueError('Invalid native source time base')
        self.time_base=tuple(map(int,tb));self.seconds=self.pts*(self.time_base[0]/self.time_base[1])
        for name in ('source_video','support_observations','support_world_regions'):
            value=self.config.get(name)
            path=Path(value) if value else None
            setattr(self,name,((self.project/path).resolve() if not path.is_absolute() else path) if path else None)
        self.variants=self.config['variants']
        # The source pose packet and a comparison scene can use different units.
        # scene_root is relative to Data; metric_binding uses its declared base.
        self.scene_root=self.data_root/self.config.get('scene_root',self.config['source_run'])
        self.camera_path=self.data_root/self.config['camera_snapshot'] if 'camera_snapshot' in self.config else self.scene_root/'camera_snapshot.npz'
        self.camera=load_npz(self.camera_path)
        camera_scale=estimate_uniform_scale(2*self.camera['board'][:2])
        metric_root=self.data_root if metric_base=='data' else self.project
        self.metric_path=metric_root/self.config['metric_binding'] if self.config.get('metric_binding') else None
        self.metric=json.loads(self.metric_path.read_text(encoding='utf8')) if self.metric_path else {}
        self.scale=_positive_scalar(self.config.get('display_metres_per_scene_unit',self.metric.get('metres_per_scene_unit',camera_scale)),'display scale')
        np.testing.assert_allclose(self.scale,camera_scale,rtol=1e-12)
        if self.metric:np.testing.assert_allclose(self.scale,self.metric['metres_per_scene_unit'],rtol=1e-12)
        self.legacy_scale=_positive_scalar(self.packet['metres_per_scene_unit'],'source packet scale')
        self.unit_ratio=self.scale/self.legacy_scale
        self.model_path=self.assets.resolve(self.project/self.config['model_asset'],must_exist=True)
        self.cache_root=self.data_root/'cache/results3d'/self.config['shot']
        self.session_root=self.data_root/'workbench/results3d'
        session=self.config.get('session_id')
        if session is not None:
            if not isinstance(session,str) or not session or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in session):
                raise ValueError('Invalid viewer session_id')
            self.session_root/=session
        self.session_root.mkdir(parents=True,exist_ok=True)
        self._common_fingerprint=None

    def variant(self,name):return next(q for q in self.variants if q['id']==name)

    def result_path(self,variant):return self.root/variant['result']

    def frame_for_seconds(self,seconds):
        return int(np.argmin(abs(self.seconds-float(seconds))))

    def navigation_points(self, section="cuts"):
        """Read optional exact-source navigation from the bound programme."""
        value=self.config.get('source_navigation')
        if not value:return []
        path=self.assets.resolve(value,base=self.config_path.parent,must_exist=True)
        document=json.loads(path.read_text(encoding='utf8'))
        if document.get('schema')!='rinkspace.viewer-source-navigation.v1':
            raise ValueError('Unsupported source navigation schema')
        if tuple(document.get('time_base',()))!=self.time_base:
            raise ValueError('Navigation source time base differs from player')
        lookup={int(p):i for i,p in enumerate(self.pts)};rows=[]
        if section=='events':
            for row in document.get('events',[]):
                start,end=row.get('start_pts'),row.get('end_pts')
                if (any(type(p)is not int or p not in lookup for p in (start,end))
                    or start>end or not isinstance(row.get('label'),str)):
                    raise ValueError('Event navigation requires an ordered native PTS range')
                rows.append(dict(row,start_frame=lookup[start],end_frame=lookup[end]))
            return rows
        if section!='cuts':raise ValueError('Unknown navigation section: '+section)
        for row in document.get('cuts',[]):
            stamps=[row.get('previous_pts'),row.get('pts')]
            if any(isinstance(p,bool) or not isinstance(p,int) or p not in lookup for p in stamps):
                raise ValueError('Navigation requires exact saved source exposures')
            previous,frame=(lookup[p] for p in stamps)
            if frame!=previous+1 or not isinstance(row.get('label'),str):
                raise ValueError('Navigation cut must join adjacent source exposures')
            rows.append(dict(row,previous_frame=previous,frame=frame))
        return rows

    def common_fingerprint(self):
        if self._common_fingerprint is None:
            paths=[self.root/'input.npz',self.root/'compact_smplx.npz',self.model_path,Path(__file__),Path(__file__).with_name('prepare.py'),self.project/'calibration/program_tracking/body_tracking/rebuild_body_geometry.py',self.project/'calibration/program_tracking/body_tracking/footwear_geometry.py']
            if hasattr(self,'scene_root'):paths.extend([self.scene_root/'review_scene.npz',self.scene_root/'review_scene.json',self.camera_path])
            if getattr(self,'metric_path',None):paths.append(self.metric_path)
            self._common_fingerprint=dict(files={str(p):digest(p) for p in paths},display_metres_per_scene_unit=self.scale,time_semantics='common source mid-exposure',schema=MESH_CACHE_SCHEMA)
        return self._common_fingerprint

    def source_identity(self):
        """Read the existing warning table and bind its exact bytes to the cache.

        This preserves warning values; it does not qualify or infer source data.
        Historical tables without an explicit PTS field retain that format.
        """
        from io import BytesIO
        # Generic action clips bind their warning array to the same explicit
        # input PTS. Preserve the supplied warning flags without certifying identity.
        if getattr(self,'config',{}).get('source_identity_field'):
            key=self.config['source_identity_field']
            if key not in self.packet:raise ValueError('Configured source identity field is absent')
            flags=np.asarray(self.packet[key])
            if flags.shape!=self.pts.shape or flags.dtype.kind!='b':
                raise ValueError('Source identity warnings must be boolean and match the clip exposures')
            return flags.copy(),digest(self.root/'input.npz')
        from rinkspace.event_profile import resolve_profile
        event = resolve_profile(getattr(self, "profile", None))
        if event.viewer_identity is None:
            raise ValueError("Configure a source_identity_field or viewer_identity for this event")
        if (self.config.get("event", event.event_id) != event.event_id
                or self.config.get("programme", event.viewer_identity.parent.name) != event.viewer_identity.parent.name):
            raise ValueError("Viewer identity belongs to a different event or programme")
        path = self.project / event.viewer_identity.relative_to(event.project)
        raw=path.read_bytes()
        with np.load(BytesIO(raw),allow_pickle=False) as z:
            if 'pts' in z:np.testing.assert_array_equal(z['pts'],self.pts)
            flags=z['source_identity_suspect'].copy()
        if flags.shape!=self.pts.shape:
            raise ValueError('Source identity warnings must match the displayed exposures')
        return flags,hashlib.sha256(raw).hexdigest()

    def cache_path(self,variant):
        v=self.variant(variant) if isinstance(variant,str) else variant
        _,warning_identity=self.source_identity()
        identity=dict(common=self.common_fingerprint(),result=digest(self.result_path(v)),kind=v['kind'],source_identity_sha256=warning_identity)
        # Versioned templates, attachment transforms, provenance and every
        # saved render/contact array are content-bound by the result SHA. The
        # viewer never evaluates an external template or binding dependency.
        with np.load(self.result_path(v),allow_pickle=False) as saved:
            _,identity['hand_pose']=hand_state(saved,len(self.pts),v)
            from calibration.program_tracking.body_tracking.face_state import saved_face, SCHEMA
            if saved_face(saved,len(self.pts)) is not None:identity['face_pose']=SCHEMA
            motion_diagnostics_state(saved,len(self.pts),1.,v.get('required_saved_diagnostics',()))
            if 'template_version' in saved:
                identity['skate_versions']={key:str(_text_scalar(saved[key],key)) for key in ('template_version','binding_version')}
        if 'metres_per_scene_unit' in v:identity['candidate_metres_per_scene_unit']=v['metres_per_scene_unit']
        if 'shell_topology' in v:identity['shell_topology']=v['shell_topology']
        if 'base' in v:identity['base']=digest(self.root/v['base'])
        registered = getattr(self, 'registered_mesh', None)
        if registered is not None and v['id'] == self.config['default_variant']:
            saved = published_mesh_identity(registered, self, v, identity, Path(__file__))
            if saved is not None:
                return registered, saved
        key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:20]
        return self.cache_root/(v['id']+'_'+key),identity

    def parameters(self,variant):
        v=self.variant(variant) if isinstance(variant,str) else variant
        z=load_npz(self.result_path(v));n=len(self.pts)
        pts=z['pts'] if 'pts' in z else z['source_pts']
        np.testing.assert_array_equal(pts,self.pts)
        if 'source_pts' in z:np.testing.assert_array_equal(z['source_pts'],self.pts)
        p=_array(z.get('P_world_mid',z.get('P_world_m')),(n,3),'root positions')
        q=_rotations(z.get('Q_world_mid',z.get('Q_world')),(n,3,3),'world root Q')
        candidate_scale=_positive_scalar(v.get('metres_per_scene_unit',z.get('metres_per_scene_unit',self.legacy_scale)),'candidate scale')
        if 'metres_per_scene_unit' in v and 'metres_per_scene_unit' in z:
            np.testing.assert_allclose(candidate_scale,z['metres_per_scene_unit'],rtol=1e-12)
        hands,hand_identity=hand_state(z,n,v)
        common=dict(P=p,Q=q,saved=z,variant=v,metres_per_scene_unit=candidate_scale,unit_ratio=self.scale/candidate_scale,length_ratio=1.,hand_local_R=hands,hand_pose_identity=hand_identity)
        common['motion_diagnostics']=motion_diagnostics_state(z,n,common['unit_ratio'],v.get('required_saved_diagnostics',()))
        if v['kind']=='fullbody':
            from calibration.program_tracking.body_tracking.face_state import saved_face
            common['face_local_R']=saved_face(z,n)
            local=_rotations(z['local_R_mid'],(n,21,3,3),'effective local rotations')
            solver_scale=_positive_scalar(z['solver_metres_per_scene_unit'],'solver scale')
            length_ratio=_positive_scalar(z['body_length_ratio'],'body length ratio')
            np.testing.assert_allclose(length_ratio,candidate_scale/solver_scale,rtol=1e-12)
            # The compact model comes from the old source packet. Its lengths
            # must be reexpressed once, before applying the candidate root Q/P.
            np.testing.assert_allclose(solver_scale,self.legacy_scale,rtol=1e-12)
            for key,shape in [('native22_world_mid',(n,22,3)),('COCO_world_mid',(n,17,3)),('boot_world_mid',(n,2,14,3)),('blade_world_mid',(n,2,34,3)),('gear_world_mid',(n,2,48,3)),('G_world_mid',(n,3))]:_array(z[key],shape,key)
            mask=np.asarray(z['window_mask'])
            if mask.shape!=(n,) or mask.dtype.kind!='b':raise ValueError('Invalid optimization window mask')
            lower=np.asarray(z['source_lower_body_inferred'])
            if lower.shape!=(n,) or lower.dtype.kind!='b':raise ValueError('Invalid lower-body source flags')
            np.testing.assert_array_equal(z['gear_world_mid'][:,:,:14],z['boot_world_mid'])
            np.testing.assert_array_equal(z['gear_world_mid'][:,:,14:],z['blade_world_mid'])
            common.update(delta=None,leg=None,geometry=None,local_R=local,length_ratio=length_ratio)
            common['footwear']=footwear_state(z,n,common['unit_ratio'])
            return common
        if v['kind']=='joint':
            base=load_npz(self.root/v['base'])
            np.testing.assert_array_equal(base['pts'],self.pts,err_msg='Base pose/source clock mismatch')
            delta=base['delta_local_rad']
            basis=BSpline.design_matrix(self.packet['fit_time_seconds'],z['correction_knots'],3,extrapolate=True)
            leg=basis@z['leg_controls'];geometry=z['shared_geometry']
        else:delta=z['delta_local_rad'];leg=np.zeros((len(self.pts),14));geometry=None
        common.update(delta=delta,leg=leg,geometry=geometry,local_R=None)
        return common

    def scene_geometry(self):
        root=getattr(self,'scene_root',self.root)
        packet=load_npz(root/'review_scene.npz');info=json.loads((root/'review_scene.json').read_text(encoding='utf8'));xyz=packet['xyz']*self.scale
        bottom=next(c for c in info['cuts'] if c['id']=='board/continuous/bottom')
        top=next(c for c in info['cuts'] if c['id']=='board/continuous/top')
        return dict(xyz=xyz,cuts=info['cuts'],bottom=xyz[bottom['begin']:bottom['end']],top=xyz[top['begin']:top['end']])


class _MeshMapping(mmap.mmap):
    """The last NumPy view owns the mapping. Windows can unlink it after close()."""
    lease = None

    def __del__(self):
        self.close()
        if self.lease is not None:
            self.lease.__exit__(None, None, None)
            self.retry_release(self.cache_path)


def _mapped_vertices(path):
    # Read .npy metadata with NumPy's own version/format validation. The payload
    # stays on disk. All slices, including plain ndarray views, share the owner.
    layout = np.load(path, mmap_mode='r', allow_pickle=False)
    with path.open('rb') as stream:
        mapping = _MeshMapping(stream.fileno(), 0, access=mmap.ACCESS_READ)
    vertices = np.ndarray.__new__(np.memmap, layout.shape, layout.dtype, buffer=mapping,
                                  offset=layout.offset, order='F' if layout.flags.f_contiguous else 'C')
    vertices._mmap = mapping
    vertices.offset, vertices.filename, vertices.mode = layout.offset, layout.filename, layout.mode
    return vertices, mapping


class CachedSequence:
    @classmethod
    def from_variant(cls, catalog, variant):
        """Rebuild a retired preview from its saved result and pin it before reading."""
        from .prepare import prepared_variant
        with prepared_variant(catalog,variant) as path:
            return cls(path)

    def __init__(self,path):
        from rinkspace.review.body_storage import retry_released_mesh
        self.path=Path(path)
        lease=cache_use(self.path.parent,entry=self.path.name)
        lease.__enter__()
        try:
            self.meta=json.loads((self.path/'metadata.json').read_text(encoding='utf8'))
            self.vertices,mapping=_mapped_vertices(self.path/'vertices.npy')
            self.faces=np.load(self.path/'faces.npy')
            self.state=load_npz(self.path/'state.npz')
            if len(self.vertices)!=len(self.state['pts']):raise ValueError('Mesh/source clock mismatch')
        except BaseException:
            lease.__exit__(None,None,None)
            raise
        mapping.cache_path = self.path
        mapping.retry_release = retry_released_mesh
        mapping.lease = lease


def shell_triangles(points,topology='open_collar'):
    """Display faces only; explicit legacy hull remains available for comparison.

    Call once in a rigid reference frame. Dynamic upper geometry must provide
    its own fixed faces, never infer a new hull or ear clipping per exposure.
    """
    if topology=='open_collar':
        return open_shell_triangles(points)
    if topology!='closed_hull':raise ValueError('Unknown boot topology: '+str(topology))
    from scipy.spatial import ConvexHull
    p=np.asarray(points,float);h=ConvexHull(p);faces=h.simplices.copy()
    for i,face in enumerate(faces):
        normal=np.cross(p[face[1]]-p[face[0]],p[face[2]]-p[face[0]])
        if normal@h.equations[i,:3]<0:faces[i,[1,2]]=faces[i,[2,1]]
    return faces.astype(np.int32)


def ribbon_triangles(stations):
    return np.asarray([f for i in range(stations-1) for f in [(i,i+1,stations+i),(i+1,stations+i+1,stations+i)]],np.int32)


def simplify_curve(points,tolerance=.0006):
    """Display-only 3D RDP, retaining endpoints and all bends above 0.6 mm."""
    p=np.asarray(points,float)
    if len(p)<=2:return p
    vector=p[-1]-p[0];den=float(vector@vector)
    alpha=np.clip((p-p[0])@vector/max(den,1e-30),0,1)
    distance=np.linalg.norm(p-(p[0]+alpha[:,None]*vector),axis=1);k=int(np.argmax(distance))
    if distance[k]<=tolerance:return p[[0,-1]]
    return np.r_[simplify_curve(p[:k+1],tolerance)[:-1],simplify_curve(p[k:],tolerance)]
