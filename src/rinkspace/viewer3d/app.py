"""Native AITViewer player for saved RinkSpace results; never runs a fit."""
from __future__ import annotations
import argparse, json, os, time
from pathlib import Path
import numpy as np
import imgui
from aitviewer.configuration import CONFIG as C
from aitviewer.viewer import Viewer
from aitviewer.scene.node import Node
from aitviewer.renderables.meshes import Meshes
from aitviewer.renderables.lines import Lines
from aitviewer.renderables.skeletons import Skeletons
from aitviewer.renderables.spheres import Spheres
from .data import ExposureClock, ResultCatalog, CachedSequence, digest, shell_triangles, ribbon_triangles, simplify_curve, programme_body_presentation, uses_legacy_presentation
from .framing import body_view_near, fit_comparison_camera, comparison_panel_sizes
from .imgui_buffers import install_dynamic_buffers
from .pacing import FramePacer, wait_for_input
from .source import (SourceVideo, SupportObservations, region_outline, source_value, observation_used,
                     load_world_regions, read_body_overlay, body_overlay_primitives)
from .blade_review import BladeReview, overlay_primitives, diagnostic_lines, skate_axis_primitives


def registered_programme_presentation(catalog, variant, parameter_sha256):
    """Apply shared presentation defaults while keeping each result's source bindings."""
    if variant.get('parameter_sha256') != parameter_sha256:
        raise ValueError('Viewer variant does not match the registered programme trajectory')
    result = catalog.result_path(variant)
    with np.load(result, allow_pickle=False) as saved:
        bound = [str(saved[key]) for key in ('parameter_sha256', 'transfer_parameter_sha256') if key in saved]
        stature = saved.get('stature_barefoot_m')
        body_scale_status = str(saved['body_scale_status']) if 'body_scale_status' in saved else None
    result_sha256 = variant.get('result_sha256')
    if ((bound and any(value != parameter_sha256 for value in bound))
            or (result_sha256 and digest(result) != result_sha256)
            or not (bound or result_sha256)):
        raise ValueError('Saved viewer data cannot be matched to the registered programme trajectory')
    config = catalog.config
    if uses_legacy_presentation(catalog):
        return
    config.update(programme_body_presentation())
    if stature is not None and stature.shape == () and stature.dtype.kind in 'fiu' and np.isfinite(stature) and stature > 0:
        config['stature_barefoot_m'] = float(stature)
    if body_scale_status == 'uncalibrated':
        config['body_scale_status'] = body_scale_status


class FrameObserver(Node):
    def __init__(self, player):
        super().__init__(name='Source clock', n_frames=len(player.catalog.pts), is_selectable=False)
        self.player = player
    def on_frame_update(self):
        self.player.frame_changed(self.current_frame_id)


def replay_caption(catalog, variant):
    folder = catalog.config_path.parent
    if folder.name == 'player':
        folder = folder.parent
    label = variant.get('version_label') or catalog.config.get('version_label') or folder.name
    digest = variant.get('parameter_sha256')
    return f'{label} · {digest[:12]}' if digest else label


class ResultsPlayer(Viewer):
    def __init__(self, catalog, variant=None, restore=True, size=(1600, 900)):
        self.catalog = catalog
        self.footwork_overlay = None
        self.trajectory_reference = catalog.config.get('trajectory_reference', 'pelvis')
        if self.trajectory_reference not in ('pelvis', 'com'):
            raise ValueError('Invalid trajectory_reference; expected pelvis or com')
        self.exposure_clock = ExposureClock(catalog.pts, catalog.time_base)
        nominal_rate = self.exposure_clock.nominal_rate
        C.update_conf(dict(window_type='pyglet', device='cpu', z_up=True, scene_fps=nominal_rate, playback_fps=nominal_rate,
            run_animations=False, auto_set_floor=False, auto_set_camera_target=False,
            server_enabled=False, backface_culling=False, shadows_enabled=False,
            background_color=[.12, .15, .19, 1.], font_size=16,
            export_dir=str(catalog.session_root)))
        # A fresh comparison frames both meshes on its first render. Bake and
        # read those sequences before creating the native window / event queue.
        self._comparison_sequences = {}
        compared = catalog.config.get('comparison_variants', [])
        if not restore and compared and catalog.config.get('initial_view', 'free') in (
                'free', 'top', 'side', 'end', 'grasp', 'support_top', 'support_side'):
            for name in dict.fromkeys(compared):
                print('Loading 3D comparison: ' + name, flush=True)
                self._display_sequence(catalog.variant(name))
        initial = catalog.variant(variant or catalog.config['default_variant'])
        super().__init__(title='RinkSpace 三维结果播放器 · '+catalog.config.get('shot','')+' · '+replay_caption(catalog,initial), size=size)
        install_dynamic_buffers(self.imgui)
        # pyimgui retains filename bytes on this IO wrapper.
        self._imgui_io = imgui.get_io()
        self._imgui_io.ini_file_name = str(catalog.session_root / 'imgui.ini')
        self.scene.floor.enabled = False
        self.scene.origin.enabled = False
        self.scene.camera_target.enabled = False
        self.scene.trackball.enabled = False
        self.scene.ambient_strength = 1.1
        self._zh_ranges = imgui.get_io().fonts.get_glyph_ranges_chinese_full()
        self.zh_font = imgui.get_io().fonts.add_font_from_file_ttf(
            'C:/Windows/Fonts/msyh.ttc', 18 * self.window.pixel_ratio, glyph_ranges=self._zh_ranges)
        self.imgui.refresh_font_texture()
        # Viewer renders 3D before GUI callbacks. Read its source frame before
        # controls can seek/switch the state intended for the next render.
        self.gui_controls = {'source': self.gui_source, 'rinkspace': self.gui_rinkspace, 'exit': self.gui_exit,
                             'go_to_frame': self.gui_go_to_frame}
        panel_sizes=comparison_panel_sizes(self.window_size[0],bool(catalog.source_video))
        self.control_panel_width=panel_sizes['control_width']
        self.source_panel_width=panel_sizes['source_width']
        self.follow = True
        self.speed = 1.
        self.surface_alpha = .72
        self.boot_alpha = float(catalog.config.get('initial_boot_opacity', .62))
        if not 0. <= self.boot_alpha <= 1.:
            raise ValueError('Initial boot opacity must be between zero and one')
        self.wear_inspection = False
        self.boot_section = 0
        self.ice_alpha = .48
        self.visible = dict(surface=True, skeleton=True, shoes=True, trajectory=True, pelvis=True,
                            rink_lines=True, boards=True, ice=True, wear=False,
                            footbed=False, cavity=False, axes=False, blade_axes=False, collar=False,
                            contact=True, skate_reference=False, com=True, blade_material=True,
                            com_projection=False, pelvis_trajectory=False)
        for key,value in catalog.config.get('initial_visible',{}).items():
            if key in self.visible:self.visible[key]=bool(value)
        self.layers = {}
        self.variant_nodes = []
        self.last_tracking_position = None
        self.observer = None
        self._last_saved = 0.
        self._last_status = None
        self.error = ''
        self.view_label = '自由视角'
        self.view_mode = 'free'
        self.source_reader = None
        self.source_texture = None
        self.source_texture_pts = None
        self.source_error = ''
        self.source_navigation = catalog.navigation_points()
        self.source_navigation_index = 0
        self.action_navigation = catalog.navigation_points('events')
        self.action_navigation_index = 0
        self.source_regions = (SupportObservations(catalog.support_observations,catalog.time_base,shot=catalog.config.get('source_shot'))
                               if catalog.support_observations else None)
        review_asset=catalog.config.get('blade_review_asset')
        self.blade_review=(BladeReview(catalog.assets.resolve(review_asset,must_exist=True),
                                      assets=catalog.assets,time_base=catalog.time_base) if review_asset else None)
        self.show_blade_review=True
        has_source_structures=bool(self.blade_review and self.blade_review.rows.get('source_structures'))
        self.show_model_reference=not has_source_structures
        self.show_model_runner=bool(catalog.config.get('source_review_model_runner_default',False))
        self.show_source_model_trajectory=bool(catalog.config.get('source_review_model_trajectory_default',False))
        self.show_model_body=bool(catalog.config.get('source_review_model_body_default',False))
        self.show_body_observations=bool(catalog.config.get('source_body_observations_default',False))
        self.show_legacy_source=not has_source_structures and not catalog.config.get('clock_domain')
        self.show_source_ice_grid=False
        self.world_region_nodes = []
        self._build_rink()
        old = self._read_session() if restore else {}
        self.wear_inspection=bool(old.get('wear_inspection',False)) if restore else bool(catalog.config.get('initial_wear_inspection',False))
        self.boot_section=int(old.get('boot_section',0)) if restore else 0
        self.visible['wear']=self.wear_inspection
        self.set_wear_inspection(self.wear_inspection,old.get('inspection_layers',[]) if restore else [])
        selected = variant or old.get('variant', catalog.config['default_variant'])
        if not variant and selected not in {v['id'] for v in catalog.variants}:
            selected=catalog.config['default_variant']
        self.load_variant(selected)
        self.observer = FrameObserver(self)
        self.scene.add(self.observer)
        saved_stamp='motion_ns' if catalog.config.get('clock_domain')=='motion' else 'source_pts'
        initial_pts = old.get(saved_stamp, catalog.config['initial_source_pts'])
        self.scene.current_frame_id = int(np.argmin(abs(catalog.pts - initial_pts)))
        self.last_tracking_position = (self.tracking_points[self.frame].copy()
                                       if self.tracking_points is not None else None)
        if restore and old.get('camera'):self.set_view('free',fit_comparison=False)
        else:self.set_view(catalog.config.get('initial_view','free') if not restore else 'free')
        if old.get('camera'):
            try:
                c = old['camera'];cam = self.scene.camera
                for attr in ('position', 'target', 'up'):setattr(cam, attr, np.asarray(c[attr]))
                cam.is_ortho = bool(c['is_ortho']);cam.ortho_size = float(c['ortho_size'])
                self.follow = bool(old.get('follow', True));self.view_label = '上次视角'
            except (ValueError, KeyError, TypeError):pass
        self.save_session()

    @property
    def frame(self):return int(self.scene.current_frame_id)

    def _read_session(self):
        try:return json.loads((self.catalog.session_root/'player_state.json').read_text(encoding='utf8'))
        except (FileNotFoundError, ValueError):return {}

    def _build_rink(self):
        geo = self.catalog.scene_geometry();bottom, top = geo['bottom'], geo['top']
        boundary = bottom[:-1] if np.allclose(bottom[0], bottom[-1]) else bottom
        center = np.array([boundary[:,0].mean(), boundary[:,1].mean(), 0.])
        vertices = np.vstack([center, boundary]);n = len(boundary)
        faces = np.asarray([(0, i+1, (i+1)%n+1) for i in range(n)], np.int32)
        if np.cross(vertices[faces[0,1]]-center, vertices[faces[0,2]]-center)[2]<0:faces=faces[:,::-1].copy()
        self.ice = Meshes(vertices, faces, name='Frozen rink ice Z=0', color=(.76,.85,.91,self.ice_alpha), pickable=False, cast_shadow=False)
        self.layers['ice']=[self.ice]
        assert len(bottom)==len(top)
        boards = Meshes(np.vstack([bottom,top]), ribbon_triangles(len(bottom)),
            name='Frozen board geometry', color=(.8,.83,.87,.36), pickable=False, cast_shadow=False)
        self.layers['boards']=[boards]
        groups = {'ice': [], 'board': [], 'artwork': []}
        for cut in geo['cuts']:
            p = simplify_curve(geo['xyz'][cut['begin']:cut['end']])
            if len(p)<2:continue
            group = 'artwork' if cut['kind']=='installed_artwork_polyline' else ('ice' if cut['kind'].startswith('ice_') else 'board')
            groups[group].append(np.stack([p[:-1],p[1:]],axis=1).reshape(-1,3))
        line_nodes=[]
        for group,color,radius in [('ice',(.22,.57,.88,1),.009),('board',(.4,.7,.87,1),.008),('artwork',(.6,.77,.56,1),.006)]:
            if groups[group]:line_nodes.append(Lines(np.concatenate(groups[group]),mode='lines',r_base=radius,color=color,name='Frozen '+group+' lines',is_selectable=False))
        self.layers['rink_lines']=line_nodes
        self.scene.add(self.ice,boards,*line_nodes)
        if self.catalog.support_world_regions:
            for row in load_world_regions(self.catalog.support_world_regions):
                points=np.asarray(row['world_polyline_m'],float)
                if not np.array_equal(points[0],points[-1]):points=np.r_[points,points[:1]]
                color=(1.,.64,.12,1.) if row['role']=='fit' else (.75,.4,1.,1.)
                node=Lines(points,r_base=.0015,color=color,
                    name='Source nominal-plane conditional range '+str(row.get('id','')),is_selectable=False)
                self.world_region_nodes.append((row,node));self.scene.add(node,enabled=False)

    def _display_sequence(self, definition):
        path,_ = self.catalog.cache_path(definition)
        name = definition['id']
        cached = getattr(self, '_comparison_sequences', {}).get(name)
        if cached is not None and cached.path == path:
            return cached
        sequence = CachedSequence.from_variant(self.catalog,definition)
        np.testing.assert_array_equal(sequence.state['pts'], self.catalog.pts)
        if name in self.catalog.config.get('comparison_variants', []):
            self._comparison_sequences[name] = sequence
        return sequence

    @staticmethod
    def _skate_face_colors(parts, side_color):
        """Use one material palette for both saved skate topology formats."""
        colors = np.tile((*side_color[:3], 1.), (len(parts), 1))
        for part in np.unique(parts):
            if 'pick' in part:
                colors[parts == part] = (.95, .83, .38, 1.)
            elif 'runner' in part or 'blade' in part:
                colors[parts == part] = (.78, .84, .91, 1.)
            elif any(word in part for word in ('plate', 'pillar', 'pedestal')):
                colors[parts == part] = (.56, .63, .71, 1.)
        return colors

    @staticmethod
    def _ankle_local_points(points, state, foot, *, basis=None):
        local=np.asarray(points,dtype=np.float32)
        rotation=state['skate_ankle_rotation'][:,foot].astype(np.float32,copy=False)
        origin=state['skate_ankle_origin'][:,foot,None].astype(np.float32,copy=False)
        flat=local.reshape(-1,3)
        if basis is not None:
            from calibration.program_tracking.body_tracking.programme_skate_assembly import deform_ankle_local
            flat=deform_ankle_local(flat,basis,state['skate_upper_coefficients'][:,foot]).astype(np.float32,copy=False)
        world=origin+flat@rotation.transpose(0,2,1)
        return world.reshape(len(origin),*local.shape)

    def load_variant(self, name):
        definition = self.catalog.variant(name)
        body_overlay = (read_body_overlay(self.catalog.result_path(definition), self.catalog.pts)
                        if self.catalog.config.get('source_body_observations_default') else None)
        sequence = self._display_sequence(definition)
        frame = self.frame
        s = sequence.state
        use_com = self.trajectory_reference == 'com'
        tracking_points = s.get('com_world_mid') if use_com else s['P']
        last_tracking_position = (tracking_points[frame].copy()
                                  if tracking_points is not None else None)
        # Repeated video frames and delayed cuts are not a derivative basis.
        com_velocity = None
        if use_com and tracking_points is not None:
            packet = getattr(self.catalog, 'packet', {})
            if 'motion_ns' in packet:
                com_velocity = np.asarray(packet['motion_velocity'])
                if com_velocity.shape != tracking_points.shape or not np.isfinite(com_velocity).all():
                    raise ValueError('Invalid saved motion velocity')
            else:
                com_velocity = np.gradient(tracking_points, self.catalog.seconds, axis=0,
                                           edge_order=2 if len(tracking_points)>2 else 1)
        connections = np.asarray([(int(p),j) for j,p in enumerate(s['parents']) if j and p>=0],np.int32)
        versioned_skate='template_version' in s
        assembled_skate='skate_mesh_local_m' in s
        dynamic=versioned_skate or 'boot_surface' in s
        topology=definition.get('shell_topology','saved' if dynamic else 'open_collar')
        if dynamic and topology!='saved':raise ValueError('A saved dynamic boot surface requires its fixed saved topology')
        if not dynamic and topology not in ('open_collar','closed_hull'):raise ValueError('Historical boot requires open_collar or closed_hull topology')
        boot_surface=s['skate_upper'] if versioned_skate else s.get('boot_surface',s['gear'][:,:,:14])
        shells={}
        for foot in range(2):
            if (assembled_skate and not versioned_skate) or s['gear'].shape[2]!=48:continue
            if versioned_skate:faces=s['skate_upper_faces']
            elif dynamic:faces=s['boot_faces'][foot] if s['boot_faces'].ndim==3 else s['boot_faces']
            elif topology=='closed_hull':faces=shell_triangles(boot_surface[0,foot],topology='closed_hull')
            else:faces=shell_triangles(boot_surface[0,foot])
            section=getattr(self,'boot_section',0)
            if section:
                if versioned_skate:
                    region=0 if section==1 else 1
                    if section==3:
                        camera_vector=np.asarray(self.scene.camera.position)-boot_surface[frame,foot].mean(axis=0)
                        region=int(float(s['skate_R'][frame,foot,:,1]@camera_vector)>=0)
                    faces=faces[s['skate_upper_region_ids']!=region]
                elif section==3:
                    # Remove the actual side facing this observing camera. Use
                    # side centroids in the current frame, never alter vertices.
                    points=boot_surface[frame,foot];center=points.mean(axis=0)
                    axis=points[7:].mean(axis=0)-points[:7].mean(axis=0)
                    camera_vector=np.asarray(self.scene.camera.position)-center
                    remove_first=float(axis@camera_vector)<0
                else:remove_first=section==1
                if not versioned_skate:
                    side=(faces<7).all(axis=1) if remove_first else (faces>=7).all(axis=1)
                    faces=faces[~side]
            shells[foot]=faces
        layers = self.layers.copy()
        nodes = []

        def keep(node):
            nodes.append(node)
            return node

        try:
            body=keep(Meshes(sequence.vertices,sequence.faces,name='Saved full SMPL-X surface',
                color=(.58,.69,.84,self.surface_alpha),pickable=False,cast_shadow=False))
            skeleton=keep(Skeletons(s['joints'],connections,radius=.009,color=(.55,1.,.28,1),name='Native skeleton'))
            layers['surface']=[body];layers['skeleton']=[skeleton]
            equipment=[]
            for foot,color in enumerate([(.98,.43,.14,1),(.12,.85,1.,1)]):
                gear=s['gear'][:,foot]
                if versioned_skate:
                    alpha=getattr(self,'boot_alpha',.40 if getattr(self,'wear_inspection',False) else .62)
                    equipment.append(keep(Meshes(boot_surface[:,foot],shells[foot],color=(*color[:3],alpha),
                        name='Boot candidate '+str(foot+1),pickable=False,cast_shadow=False)))
                    parts=s['skate_lower_face_parts']
                    equipment.append(keep(Meshes(s['skate_lower'][:,foot],s['skate_lower_faces'],face_colors=self._skate_face_colors(parts,color),
                        flat_shading=True,name='Saved connected skate solids '+str(foot+1),pickable=False,cast_shadow=False)))
                    for edge in range(2):
                        equipment.append(keep(Lines(s['skate_edge'][:,foot,edge],r_base=.0012,
                            color=(1.,.95,.25,1.) if edge==0 else (.85,.65,1.,1.),
                            name='Exact blade edge local '+str(edge)+' foot '+str(foot+1),is_selectable=False)))
                elif assembled_skate:
                    parts=s['skate_mesh_parts'];faces=s['skate_mesh_faces'];regions=s['skate_mesh_regions']
                    upper=parts=='upper'; keep_upper=upper.copy()
                    section=getattr(self,'boot_section',0)
                    if section:
                        side=section-1
                        if section==3:
                            toward=np.asarray(self.scene.camera.position)-s['skate_ankle_origin'][frame,foot]
                            side=int(s['skate_ankle_rotation'][frame,foot,:,0]@toward>=0)
                        keep_upper &= regions!=side
                    # Keep sole and hardware visible when the upper is transparent or sectioned.
                    alpha=getattr(self,'boot_alpha',.40 if getattr(self,'wear_inspection',False) else .62)
                    for is_upper,select in ((True,keep_upper),(False,~upper)):
                        triangles=faces[select]
                        ids,remapped=np.unique(triangles,return_inverse=True)
                        basis=None
                        if is_upper and 'skate_upper_basis_local_m' in s:
                            upper_ids=np.unique(faces[upper])
                            basis=s['skate_upper_basis_local_m'][foot][:,np.searchsorted(upper_ids,ids)]
                        points=self._ankle_local_points(s['skate_mesh_local_m'][foot,ids],s,foot,basis=basis)
                        name='Boot candidate ' if is_upper else 'Saved connected skate solids '
                        material=(dict(color=(*color[:3],alpha)) if is_upper
                                  else dict(face_colors=self._skate_face_colors(parts[select],color),flat_shading=True))
                        equipment.append(keep(Meshes(points,remapped.reshape(triangles.shape),
                            name=name+str(foot+1),pickable=False,cast_shadow=False,**material)))
                    if 'skate_edge_local_m' in s:
                        edges=self._ankle_local_points(s['skate_edge_local_m'][foot],s,foot)
                        for edge,color in enumerate(((1.,.95,.25,1.),(.85,.65,1.,1.))):
                            equipment.append(keep(Lines(edges[:,edge],r_base=.0012,color=color,
                                name='Exact blade edge local '+str(edge)+' foot '+str(foot+1),is_selectable=False)))
                elif gear.shape[1]==48:
                    alpha=getattr(self,'boot_alpha',.40 if getattr(self,'wear_inspection',False) else .62)
                    shell=keep(Meshes(boot_surface[:,foot],shells[foot],color=(*color[:3],alpha),
                        name='Boot candidate '+str(foot+1),pickable=False,cast_shadow=False))
                    strip=keep(Meshes(gear[:,14:],ribbon_triangles(17),color=color,
                        name='Blade lower edge strip '+str(foot+1),pickable=False,cast_shadow=False))
                    equipment.extend([shell,strip])
                    for offset in (14,31):equipment.append(keep(Lines(gear[:,offset:offset+17],r_base=.003,color=color,name='Blade edge '+str(foot+1),is_selectable=False)))
                else:equipment.append(keep(Lines(gear,r_base=.004,color=color,name='Old blade proxy '+str(foot+1),is_selectable=False)))
            layers['shoes']=equipment
            footbed_nodes=[];cavity_nodes=[];axis_nodes=[];blade_axis_nodes=[];collar_nodes=[]
            contact_nodes=[];reference_nodes=[];com_nodes=[];material_nodes=[]
            if 'com_world_mid' in s:
                cross=np.eye(3)[:,None,:]*np.array([-1.,1.])[None,:,None]
                points=s['com_world_mid'][:,None,:]+cross.reshape(1,6,3)*.035
                com_nodes.append(keep(Lines(points,mode='lines',r_base=.0035,
                    color=(.45,1.,.22,1.),name='Saved approximate mass-model COM cross; not measured COM',is_selectable=False)))
            if 'blade_material_world_mid' in s:
                for index,(label,color) in enumerate((('rear',(.3,.45,1.,1.)),('middle',(1.,.86,.15,1.)),('front',(.94,.98,1.,1.)))):
                    material_nodes.append(keep(Spheres(s['blade_material_world_mid'][:,:,index],radius=.005,
                        color=color,name='Saved fixed blade material station '+label,is_selectable=False)))
                for foot in range(2):
                    material_nodes.append(keep(Lines(s['blade_material_world_mid'][:,foot][:,[0,2]],r_base=.0015,
                        color=(.3,.45,1.,1.),name='Saved fixed blade rear-to-front axis '+str(foot),is_selectable=False)))
            if versioned_skate:
                for foot in range(2):
                    diamond=np.array([[0,0,1],[1,0,0],[0,1,0],[-1,0,0],[0,-1,0],[0,0,-1]],float)
                    edges=np.array([(pole,side) for pole in (0,5) for side in range(1,5)]+[(1,2),(2,3),(3,4),(4,1)])
                    marker=s['skate_witness'][:,foot,None,:]+diamond[edges].reshape(1,-1,3)*.008
                    contact_nodes.append(keep(Lines(marker,mode='lines',r_base=.0015,
                        color=(1.,.2,.6,1.),name='Nonpenetration witness '+str(foot+1),is_selectable=False)))
                    reference_nodes.append(keep(Lines(s['skate_reference'][:,foot],r_base=.002,
                        color=(.35,1.,.55,1.) if foot==0 else (.4,.65,1.,1.),
                        name='Fixed blade material reference trajectory '+str(foot+1),is_selectable=False)))
                    reference_nodes.append(keep(Spheres(s['skate_reference'][:,foot,None],radius=.003,
                        color=(.35,1.,.55,1.),name='Fixed blade material reference '+str(foot+1),is_selectable=False)))
                    if 'skate_collar_boundary' in s:
                        ids=s['skate_collar_boundary'];loop=np.r_[ids,ids[:1]]
                        collar_nodes.append(keep(Lines(boot_surface[:,foot,loop],r_base=.002,
                            color=(1.,.95,.2,1.),name='Saved open collar boundary '+str(foot+1),is_selectable=False)))
            elif not assembled_skate and topology!='closed_hull' and s['gear'].shape[2]==48:
                loop=np.array([4,5,12,11,4])
                for foot in range(2):
                    collar_nodes.append(keep(Lines(boot_surface[:,foot,loop],r_base=.004,
                        color=(1.,.95,.2,1) if foot==0 else (1.,.3,.85,1),
                        name='Open collar boundary '+str(foot+1),is_selectable=False)))
            footbed_key='skate_footbed' if versioned_skate else 'footbed'
            if footbed_key in s:
                for foot in range(2):
                    points=s[footbed_key][:,foot];loop=np.concatenate([points,points[:,:1]],axis=1)
                    footbed_nodes.append(keep(Lines(loop,r_base=.0025,color=(1.,.9,.25,1),name='Footbed proxy '+str(foot+1),is_selectable=False)))
            local_cavity=assembled_skate and 'skate_cavity_local_m' in s and not versioned_skate
            cavity_key='skate_cavity_local_m' if local_cavity else 'skate_cavity' if versioned_skate else 'cavity'
            if cavity_key in s:
                cavity_faces=s['skate_cavity_faces'] if local_cavity or versioned_skate else s['cavity_faces']
                for foot in range(2):
                    faces=cavity_faces[foot] if cavity_faces.ndim==3 else cavity_faces
                    edges=np.unique(np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1),axis=0)
                    if local_cavity:
                        bases=s.get('skate_cavity_basis_local_m')
                        world=self._ankle_local_points(s[cavity_key][foot],s,foot,basis=bases[foot] if bases is not None else None)
                    else:world=s[cavity_key][:,foot]
                    points=world[:,edges].reshape(len(self.catalog.pts),-1,3)
                    cavity_nodes.append(keep(Lines(points,mode='lines',r_base=.0015,color=(.75,.55,1.,.7),name='Cavity prior '+str(foot+1),is_selectable=False)))
            if 'anchors' in s:
                for index,label in enumerate(s['anchor_labels']):
                    color=[(1.,.3,.4,1),(.35,1.,.4,1),(1.,.8,.2,1),(.2,.85,1.,1)][index%4]
                    footbed_nodes.append(keep(Spheres(s['anchors'][:,:,index],radius=.007,color=color,name='Anchor '+str(label),is_selectable=False)))
            if 'axes' in s:
                for index,label in enumerate(s['axis_labels']):
                    points=s['axes'][:,:,index].reshape(len(self.catalog.pts),-1,3)
                    color=[(.95,.25,.25,1),(.3,.95,.3,1),(.3,.6,1.,1)][index%3]
                    axis_nodes.append(keep(Lines(points,mode='lines',r_base=.0025,color=color,name='Axis '+str(label),is_selectable=False)))
            if versioned_skate and 'skate_R' in s and 'skate_origin' in s:
                review=getattr(self,'blade_review',None)
                ice_normal=(review.model_array(definition['id'],'ice_normal_world',self.catalog.pts)
                            if review is not None else None)
                for arrow in skate_axis_primitives(s,unit_ratio=sequence.meta['uniform_unit_reexpression_ratio'],ice_normal_world=ice_normal):
                    blade_axis_nodes.append(keep(Lines(arrow['points'],mode='lines',r_base=.0015,
                        color=arrow['color'],name=arrow['name'],is_selectable=False)))
            layers.update(wear=[],footbed=footbed_nodes,cavity=cavity_nodes,axes=axis_nodes,collar=collar_nodes,
                          blade_axes=blade_axis_nodes,contact=contact_nodes,skate_reference=reference_nodes,com=com_nodes,blade_material=material_nodes)
            ground_path = keep(Lines(s['G'], r_base=.018, color=(1.,.75,.12,1),
                                     name='Whole saved clip pelvis vertical projection', is_selectable=False))
            layers['trajectory'] = [] if use_com else [ground_path]
            layers['pelvis_trajectory'] = [ground_path] if use_com else []
            layers['com_projection'] = []
            if use_com and tracking_points is not None:
                layers['trajectory'] = [keep(Lines(tracking_points, r_base=.018, color=(.45,1.,.22,1.),
                    name='Saved mass-model COM 3D trajectory', is_selectable=False))]
                projected = tracking_points.copy()
                projected[:, 2] = 0.
                layers['com_projection'] = [keep(Lines(projected, r_base=.012, color=(.1,.88,.78,1.),
                    name='Saved mass-model COM vertical projection onto reference ice', is_selectable=False))]
            vertical=keep(Lines(np.stack([s['P'],s['G']],axis=1),r_base=.007,color=(1.,.27,.67,1),name='P to G world vertical',is_selectable=False))
            pelvis=keep(Spheres(s['P'][:,None],radius=.032,color=(1.,.27,.67,1),name='P pelvis',is_selectable=False))
            ground=keep(Spheres(s['G'][:,None],radius=.04,color=(1.,.78,.12,1),name='G pelvis projection',is_selectable=False))
            layers['pelvis']=[vertical,pelvis,ground]
            for key in ('surface','skeleton','shoes','trajectory','pelvis','wear','footbed','cavity','axes','blade_axes','collar','contact','skate_reference','com','blade_material','com_projection','pelvis_trajectory'):
                for node in layers[key]:
                    node.current_frame_id=frame
                    node.enabled=self.visible.get(key,False)
            # Node.add resets enabled by default; pass each prepared layer value.
            # Keep every old node alive until all additions have succeeded.
            for node in nodes:self.scene.add(node,enabled=node.enabled)
        except Exception as error:
            # AITViewer 1.14.2 Node.remove calls release(), including children.
            # Constructors/frame preparation allocate no OpenGL resources.
            for node in reversed(nodes):
                try:
                    if node in self.scene.nodes:self.scene.remove(node)
                    else:node.release()
                except Exception as cleanup_error:
                    error.add_note('Uncommitted viewer node cleanup failed: '+str(cleanup_error))
            raise

        old_nodes = self.variant_nodes
        previous_variant=getattr(self,'variant',{}).get('id')
        self.sequence=sequence;self.variant=definition;self.body_overlay=body_overlay
        self.layers=layers;self.variant_nodes=nodes
        self.tracking_points = tracking_points
        self.last_tracking_position = last_tracking_position
        self.com_velocity = com_velocity
        if old_nodes:
            self.scene.remove(*old_nodes)
            # Clear the global normals LRU only after a successful switch.
            Meshes.compute_vertex_and_face_normals.cache_clear()
        self.error=''
        if getattr(self,'view_mode','')=='grasp':
            compared=self.catalog.config.get('comparison_variants',[])
            # Shared comparison bounds already include these candidates.
            # Refitting from float32 camera coordinates would drift on switches.
            if previous_variant not in compared or definition['id'] not in compared:
                self.fit_grasp_view()
        if getattr(self,'view_mode','') in ('support_top','support_side'):
            self.last_view_center=self.support_view_center()
        elif self.trajectory_reference=='com' and getattr(self,'view_mode','') in ('feet','feet_oblique','feet_side','feet_end'):
            self.last_view_center=self.feet_view_center()

    def apply_visibility(self):
        for key,nodes in self.layers.items():
            for node in nodes:node.enabled=self.visible.get(key,False)

    def set_wear_inspection(self,enabled,diagnostic_layers=()):
        """A clean physical comparison; optional proxies are separate layers."""
        self.wear_inspection=bool(enabled)
        if enabled:
            if not hasattr(self,'_pre_wear_visibility'):
                self._pre_wear_visibility=self.visible.copy()
                self._pre_wear_boot_alpha=getattr(self,'boot_alpha',.62);self.boot_alpha=.40
            self.visible.update(surface=True,shoes=True,skeleton=False,trajectory=False,pelvis=False,
                                com_projection=False,pelvis_trajectory=False,
                                rink_lines=False,boards=False,ice=False,wear=True,collar=True,
                                footbed='footbed' in diagnostic_layers,cavity='cavity' in diagnostic_layers,axes='axes' in diagnostic_layers)
            if 'blade_axes' in self.visible:self.visible['blade_axes']='blade_axes' in diagnostic_layers
        else:
            if hasattr(self,'_pre_wear_visibility'):
                self.visible.update(self._pre_wear_visibility);del self._pre_wear_visibility
                self.boot_alpha=self._pre_wear_boot_alpha;del self._pre_wear_boot_alpha
            self.visible.update(wear=False,collar=False,footbed=False,cavity=False,axes=False)
            if 'blade_axes' in self.visible:self.visible['blade_axes']=False
        self.apply_visibility()
        for node in self.layers.get('shoes',[]):
            if node.name.startswith('Boot candidate'):node.color=(*node.color[:3],self.boot_alpha)

    def frame_changed(self, frame):
        p = self.tracking_points[frame] if self.tracking_points is not None else None
        if getattr(self,'view_mode','')=='grasp':
            if self.follow:self.fit_grasp_view(frame)
        elif getattr(self,'view_mode','') in ('support_top','support_side'):
            center=self.support_view_center()
            if self.follow and getattr(self,'last_view_center',None) is not None:
                displacement=center-self.last_view_center
                cam=self.scene.camera
                cam.position=cam.position+displacement;cam.target=cam.target+displacement
            self.last_view_center=center
        elif self.trajectory_reference=='com' and getattr(self,'view_mode','') in ('feet','feet_oblique','feet_side','feet_end'):
            center=self.feet_view_center(frame)
            if self.follow and getattr(self,'last_view_center',None) is not None:
                displacement=center-self.last_view_center
                cam=self.scene.camera
                cam.position=cam.position+displacement;cam.target=cam.target+displacement
            self.last_view_center=center
        elif self.follow and p is not None and self.last_tracking_position is not None:
            displacement = p - self.last_tracking_position
            cam=self.scene.camera
            cam.position=cam.position+displacement;cam.target=cam.target+displacement
        self.last_tracking_position = p.copy() if p is not None else None
        if getattr(self,'_drawing_body_view',False):
            self.update_body_view_depth(frame)
        for row,node in getattr(self,'world_region_nodes',[]):
            node.enabled=row['pts']==int(self.catalog.pts[frame])

    def feet_view_center(self,frame=None):
        """Follow the actual pair of shoes in the dedicated close-up views."""
        s=self.sequence.state
        index=self.frame if frame is None else frame
        return s.get('skate_lower',s['gear'])[index].reshape(-1,3).mean(axis=0).copy()

    def support_view_center(self):
        """Only select the saved physical foot; never choose by minimum height."""
        foot=int(self.catalog.config.get('support_foot',1))
        if foot not in (0,1):raise ValueError('Invalid fixed support_foot')
        if self.catalog.config.get('comparison_variants'):
            points=np.concatenate([q.state['gear'][self.frame,foot].reshape(-1,3) for q in self.comparison_sequences().values()])
            return (points.min(axis=0)+points.max(axis=0))*.5
        s=self.sequence.state
        return s.get('skate_lower',s['gear'])[self.frame,foot].mean(axis=0).copy()

    def fit_grasp_view(self,frame=None):
        """Use one world-space view for all saved candidates at this source PTS."""
        frame=self.frame if frame is None else int(frame)
        sequences=dict(self.comparison_sequences()) if self.catalog.config.get('comparison_variants') else {}
        sequences[self.variant['id']]=self.sequence
        self.comparison_framing=fit_comparison_camera(self,sequences,frame,
            grasp_hand=self.catalog.config.get('grasp_hand','left'),free_foot=self.catalog.config.get('free_foot',0),
            left_inset=min(getattr(self,'control_panel_width',425)+28,self.window_size[0]-1),
            right_inset=min(getattr(self,'source_panel_width',630)+20,max(0,self.window_size[0]-getattr(self,'control_panel_width',425)-29)) if getattr(self.catalog,'source_video',None) else 0.)
        return self.comparison_framing

    def seek(self, frame):
        self.toggle_animation(False)
        self.scene.current_frame_id=int(np.clip(frame,0,len(self.catalog.pts)-1))
        self.save_session()

    def comparison_sequences(self):
        """Reuse saved display sequences without creating render nodes or fitting."""
        names=self.catalog.config.get('comparison_variants',[])
        cache=getattr(self,'_comparison_sequences',{})
        self._comparison_sequences=cache
        sequences={}
        for name in names:
            if name==self.variant['id']:
                sequence=self.sequence
            else:
                sequence=self._display_sequence(self.catalog.variant(name))
            np.testing.assert_array_equal(sequence.state['pts'],self.catalog.pts)
            cache[name]=sequence;sequences[name]=sequence
        return sequences

    def set_view(self, view, *, fit_comparison=True):
        cam=self.scene.camera
        up_y=float(self.catalog.config.get('rink_up_y',1))
        p = (self.tracking_points[self.frame].copy()
             if self.tracking_points is not None else cam.target.copy())
        if self.trajectory_reference == 'pelvis':
            p[2] = .8
        cam.up=np.array([0.,0.,1.]);cam.is_ortho=False
        if view in ('support_top','support_side'):
            p=self.support_view_center();self.last_view_center=p.copy()
            cam.position=p+([0.,0.,1.4] if view=='support_top' else [0.,-1.4,.08]);cam.target=p
            if view=='support_top':cam.up=np.array([0.,up_y,0.])
            cam.is_ortho=True;cam.ortho_size=.32
            if getattr(self.catalog,'source_video',None):
                width,height=self.window_size
                left=min(getattr(self,'control_panel_width',425)+28,width-1);right=min(getattr(self,'source_panel_width',630)+20,width-left-1)
                back=cam.position-cam.target;back/=np.linalg.norm(back)
                horizontal=np.cross(cam.up,back);horizontal/=np.linalg.norm(horizontal)
                shift=horizontal*((left-right)/height*cam.ortho_size)
                cam.position-=shift;cam.target-=shift
        elif view=='grasp':
            cam.position=p+[.65,-1.1,.45];cam.target=p;cam.is_ortho=True;cam.ortho_size=.35
        elif view=='top':
            cam.position=p+[0,0,10];cam.target=p;cam.up=np.array([0.,up_y,0.]);cam.is_ortho=True;cam.ortho_size=2.2
        elif view=='side':
            cam.position=p+[0,-8*up_y,0];cam.target=p;cam.is_ortho=True;cam.ortho_size=1.5
        elif view=='end':
            cam.position=p+[8,0,0];cam.target=p;cam.is_ortho=True;cam.ortho_size=1.5
        elif view=='rink':
            cam.position=np.array([42.*up_y,-48.*up_y,40.]);cam.target=np.zeros(3);self.follow=False
        elif view in ('feet','feet_oblique','feet_side','feet_end'):
            state=self.sequence.state
            p=self.feet_view_center()
            if self.trajectory_reference=='com':self.last_view_center=p.copy()
            if view=='feet_oblique':offset=[.40,-.65,.95]
            elif view in ('feet_side','feet_end'):
                if 'skate_R' in state:axis=state['skate_R'][self.frame,0,:,1 if view=='feet_side' else 0].copy()
                else:
                    points=state.get('boot_surface',state['gear'][:,:,:14])[self.frame]
                    axis=np.mean(points[:,7:]-points[:,:7],axis=(0,1))
                    if np.linalg.norm(axis)<1e-8:axis=np.mean(points[0,7:]-points[0,:7],axis=0)
                    if np.linalg.norm(axis)<1e-8:axis=np.array([0.,1.,0.])
                    axis/=np.linalg.norm(axis)
                    if view=='feet_end':axis=np.cross(axis,[0.,0.,1.])
                offset=axis*.95+np.array([0.,0.,.16])
            else:offset=[.55,-.75,.4]
            cam.position=p+offset;cam.target=p;cam.is_ortho=True;cam.ortho_size=.34
        else:cam.position=p+[2.*up_y,-2.7*up_y,1.3];cam.target=p
        self.comparison_framing=None
        if fit_comparison and view in ('free','top','side','end') and self.catalog.config.get('comparison_variants'):
            self.comparison_framing=fit_comparison_camera(self,self.comparison_sequences(),self.frame,
                left_inset=min(getattr(self,'control_panel_width',425)+28,self.window_size[0]-1),
                right_inset=min(getattr(self,'source_panel_width',630)+20,max(0,self.window_size[0]-getattr(self,'control_panel_width',425)-29)) if getattr(self.catalog,'source_video',None) else 0.)
        if fit_comparison and view in ('support_top','support_side') and self.catalog.config.get('comparison_variants'):
            self.comparison_framing=fit_comparison_camera(self,self.comparison_sequences(),self.frame,
                support_foot=int(self.catalog.config.get('support_foot',1)),
                left_inset=min(self.control_panel_width+28,self.window_size[0]-1),
                right_inset=min(self.source_panel_width+20,max(0,self.window_size[0]-self.control_panel_width-29)) if getattr(self.catalog,'source_video',None) else 0.)
        if fit_comparison and view=='grasp':self.fit_grasp_view()
        self.view_mode=view
        back=np.asarray(cam.position-cam.target,dtype=float)
        norm=float(np.linalg.norm(back))
        self._preset_axis=(back/norm) if (view!='free' and np.isfinite(norm) and norm>0) else None
        self.view_label={'top':'俯视','side':'侧视 XZ','end':'侧视 YZ','rink':'全冰场','free':'自由视角','feet':'足鞋近看','feet_oblique':'鞋口斜俯视','feet_side':'足鞋同侧剖切视角','feet_end':'足鞋正视','support_top':'支撑足俯视','support_side':'支撑足侧视','grasp':'抓握／自由鞋特写'}[view]
        self.save_session()

    def save_session(self):
        if not hasattr(self,'variant'):return
        cam=self.scene.camera;frame=self.frame
        state=dict(schema='rinkspace.viewer-session.v1',pid=os.getpid(),variant=self.variant['id'],
            local_frame=frame,source_pts=int(self.catalog.pts[frame]),source_seconds=float(self.catalog.seconds[frame]),
            playing=bool(self.run_animations),follow=self.follow,visible=self.visible,
            wear_inspection=self.wear_inspection,boot_section=self.boot_section,
            inspection_layers=[key for key in ('footbed','cavity','axes','blade_axes') if self.visible.get(key,False)],
            camera=dict(position=cam.position.tolist(),target=cam.target.tolist(),up=cam.up.tolist(),
                        is_ortho=bool(cam.is_ortho),ortho_size=float(cam.ortho_size)),
            geometry_cache=str(self.sequence.path),accuracy_accepted=False)
        if self.catalog.config.get('clock_domain'):
            packet=self.catalog.packet
            stamp=int(packet['source_pts'][frame])
            num,den=map(int,packet['source_time_base'])
            state.update(clock_domain=self.catalog.config['clock_domain'],
                         motion_ns=int(packet['motion_ns'][frame]),
                         source_pts=stamp if stamp>=0 else None,
                         source_seconds=stamp*num/den if stamp>=0 else None)
        path=self.catalog.session_root/'player_state.json';temporary=path.with_suffix('.tmp')
        temporary.write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding='utf8');temporary.replace(path)
        self._last_saved=time.monotonic()

    def toggle_animation(self, run):
        super().toggle_animation(run)
        self.exposure_clock.reset(self.frame,time.perf_counter())

    def set_speed(self, speed):
        self.speed = speed
        self.playback_fps = self.exposure_clock.nominal_rate*speed
        self.exposure_clock.reset(self.frame,time.perf_counter())

    def update_body_view_depth(self,frame):
        camera=self.scene.camera
        camera.near=body_view_near(self.sequence,frame,camera.position,camera.target,self._ordinary_view_near)

    def run(self, *args, log=True, benchmark=None):
        """Pace the native window only. Offline rendering still calls on_render directly."""
        # Follow AITViewer's startup/shutdown sequence, but wait before *any* GL work.
        self._init_scene()
        self.export_animation_range[-1] = self.scene.n_frames - 1
        native = self.window._window
        pacer = FramePacer()
        pacer.attach(native)
        self.timer.start()
        self._last_frame_rendered_at = self.timer.time

        def resume(now):
            # Hidden time must not skip the part of the programme under review.
            self.exposure_clock.reset(self.frame, now)

        try:
            while not self.window.is_closing:
                native.dispatch_events()
                if self.window.is_closing:
                    break
                if benchmark is not None:
                    benchmark.poll(self)
                    if self.window.is_closing:
                        break
                if self.server is not None:
                    self.server.process_messages()
                restored = pacer.hidden
                if not pacer.ready(self.window.visible, self.run_animations,
                                   wait_for_input, resume):
                    continue
                current, delta = self.timer.next_frame()
                self.window.clear()
                self.window.render(current, min(delta, pacer.active_interval) if restored else delta)
                self.window.swap_buffers()
        finally:
            _, duration = self.timer.stop()
            self.on_close()
            imgui.destroy_context(self.imgui_ctx)
            self.window.close()
            self.window.destroy()
        if log and duration > 0:
            print(f'Duration: {duration:.2f}s @ {self.window.frames / duration:.2f} FPS')

    def on_render(self,render_time,frame_time,**kwargs):
        if self.run_animations and not kwargs.get('export',False):
            now = time.perf_counter()
            if self.frame != self.exposure_clock.frame:
                self.exposure_clock.reset(self.frame,now)
            self.scene.current_frame_id = self.exposure_clock.index(now,self.speed)
            # AITViewer's fixed-fps step in this same callback must see zero elapsed.
            self._last_frame_rendered_at = render_time
        camera=self.scene.camera
        preset_axis=getattr(self,'_preset_axis',None)
        if getattr(self,'view_mode','free')!='free' and preset_axis is not None:
            back=np.asarray(camera.position-camera.target,dtype=float)
            norm=float(np.linalg.norm(back))
            if np.isfinite(norm) and norm>0 and np.linalg.norm(back/norm-preset_axis)>1.e-3:
                was_whole_ortho=(self.view_mode in ('side','end','top') and camera.is_ortho
                                 and not self.catalog.config.get('comparison_variants'))
                self.view_mode='free'
                self.view_label='自由视角'
                self._preset_axis=None
                if was_whole_ortho:
                    fov_rad=np.deg2rad(float(getattr(camera,'fov',45.)))
                    dist=max(.5,float(camera.ortho_size)/max(np.tan(fov_rad*.5),1.e-3))
                    camera.is_ortho=False
                    camera.position=np.asarray(camera.target,dtype=float)+(back/norm)*dist
        self._drawing_body_view=(self.catalog.config.get('clip_foreground_in_body_views',False)
                                 and getattr(self,'view_mode','') in ('side','end') and camera.is_ortho)
        adjust_ortho_near=bool(camera.is_ortho and not self._drawing_body_view)
        if self._drawing_body_view or adjust_ortho_near:
            self._ordinary_view_near=camera.near
            if self._drawing_body_view:
                self.update_body_view_depth(self.frame)
            else:
                camera.near=min(float(self._ordinary_view_near),-120.)
        try:
            super().on_render(render_time,frame_time,**kwargs)
        finally:
            if self._drawing_body_view or adjust_ortho_near:
                camera.near=self._ordinary_view_near
            self._drawing_body_view=False
        if getattr(self, '_announce_first_frame', False):
            self._announce_first_frame = False
            print('RinkSpace 3D ready.', flush=True)
        if time.monotonic()-self._last_saved>1:self.save_session()
        if getattr(self, "verification", None) and not kwargs.get("export", False):self.verification.tick(self,render_time)

    def close(self):
        if hasattr(self,'variant'):self.save_session()
        if self.source_reader is not None:self.source_reader.close()
        self.release_source_texture()
        # Keep the context alive until Viewer.run finishes its last buffer swap.
        self.window.is_closing = True

    def center_view_on_selection(self):
        if hasattr(self,'sequence'):self.set_view('free')

    def release_source_texture(self):
        if self.source_texture is not None:
            self.imgui.remove_texture(self.source_texture)
            self.source_texture.release()
            self.source_texture=None
            self.source_texture_pts=None

    def load_source_texture(self, pts):
        try:
            if self.source_reader is None:self.source_reader=SourceVideo(self.catalog.source_video,self.catalog.time_base)
            if self.source_texture_pts!=pts:
                image=self.source_reader.read(pts)
                height,width=image.shape[:2]
                if self.source_texture is None or self.source_texture.size!=(width,height):
                    self.release_source_texture()
                    self.source_texture=self.ctx.texture((width,height),3)
                    self.imgui.register_texture(self.source_texture)
                self.source_texture.write(image.tobytes())
                self.source_texture_pts=pts;self.source_image_size=(width,height)
            self.source_error=''
        except Exception as error:
            self.source_error=str(error)

    def gui_source(self):
        """The same selected integer PTS drives source pixels and saved 3D."""
        if not self.catalog.source_video:return
        imgui.set_next_window_position(self.window.size[0]-self.source_panel_width-20,14,condition=imgui.FIRST_USE_EVER)
        imgui.set_next_window_size(self.source_panel_width,min(730,self.window.size[1]-28),condition=imgui.FIRST_USE_EVER)
        with imgui.font(self.zh_font):
            expanded,_=imgui.begin('同帧原片 / 原图支撑区域')
            if expanded:
                pts=int(self.catalog.pts[self.frame]);state=self.sequence.state
                imgui.text('原片 PTS %d  |  time_base %d/%d'%(pts,*self.catalog.time_base))
                imgui.text_wrapped('当前保存版本：'+replay_caption(self.catalog,self.variant))
                if self.footwork_overlay is not None:
                    self.footwork_overlay.controls(imgui)
                if self.body_overlay is not None:
                    _,self.show_body_observations=imgui.checkbox('实际入拟合的人体点（青左／橙右）',self.show_body_observations)
                    if self.blade_review is None:
                        layered='blade_uv' in self.body_overlay
                        label='模型回投（紫色人体／粉色双刃）' if layered else '模型人体回投（紫）'
                        _,self.show_model_body=imgui.checkbox(label,self.show_model_body)
                        if layered:
                            for i in np.flatnonzero(self.body_overlay['other_frame']==self.frame):
                                imgui.text('叠化次层  %s   权重 %.2f'%(self.body_overlay['other_shot'][i],
                                                                    self.body_overlay['other_weight'][i]))
                if self.blade_review is not None:
                    _,self.show_blade_review=imgui.checkbox('原片源结构描线（非模型）',self.show_blade_review)
                    _,self.show_model_runner=imgui.checkbox('模型鞋刀回投（粉色钢刃／浅蓝鞋体）',self.show_model_runner)
                    _,self.show_model_body=imgui.checkbox('模型人体回投（紫色；模型预测）',self.show_model_body)
                    _,self.show_model_reference=imgui.checkbox('模型参考轴（蓝／橙；不是轮廓）',self.show_model_reference)
                    _,self.show_source_model_trajectory=imgui.checkbox('骨盆 G / COM 冰面投影（模型）',self.show_source_model_trajectory)
                    _,self.show_legacy_source=imgui.checkbox('旧源区域与短线段',self.show_legacy_source)
                    _,self.show_source_ice_grid=imgui.checkbox('冰面坐标辅助网格（相机回投）',self.show_source_ice_grid)
                    source_pts=sorted(self.blade_review.rows.get('source_structures',{}))
                    if source_pts:
                        if imgui.button('上一个源标注'):
                            previous=[p for p in source_pts if p<pts];self.seek(int(np.searchsorted(self.catalog.pts,previous[-1] if previous else source_pts[-1])))
                        imgui.same_line()
                        if imgui.button('下一个源标注'):
                            following=[p for p in source_pts if p>pts];self.seek(int(np.searchsorted(self.catalog.pts,following[0] if following else source_pts[0])))
                        pts=int(self.catalog.pts[self.frame])
                        current_sources=self.blade_review.rows['source_structures'].get(pts,[])
                        imgui.text('鞋刀源描线（含局部）：%d / %d曝光；当前帧：%s'%(len(source_pts),len(self.catalog.pts),'有' if current_sources else '尚未标注'))
                        imgui.text_wrapped('源描线：青鞋体，橙鞋底，紫刀架，绿钢刃；只画原片可见范围。标有“check”的线未用于拟合。')
                        fit_binding=self.blade_review.document.get('source_structure_fit_variants',{}).get(self.variant['id'])
                        if fit_binding:
                            imgui.text_wrapped(fit_binding['description_zh'])
                            count=sum(1 for row in fit_binding.get('feature_rows',[])if row['pts']==pts)
                            support_count=sum(1 for row in fit_binding.get('support_rows',[])if row['pts']==pts)
                            unassigned_count=sum(row.get('feature_rows_count',0)for row in fit_binding.get('unassigned_source_sets',[])if row['pts']==pts)
                            imgui.text('当前曝光直接入拟合：%d条结构 / %d条未分左右结构 / %d条支撑位置'%(count,unassigned_count,support_count))
                        else:imgui.text_wrapped('缺少此候选的完整描线参与记录；源图层用于同帧比较。')
                mask=state.get('support_image_in_optimization')
                used='unknown（未保存）' if mask is None else ('是' if np.any(mask) else '否')
                if self.show_legacy_source:imgui.text('保存状态中旧源区域的整体入优化标记：'+used)
                self.load_source_texture(pts)
                if self.source_error:
                    imgui.text_wrapped('当前原片帧不可用：'+self.source_error)
                elif self.source_texture_pts==pts:
                    review=self.blade_review.at(self.variant['id'],pts) if self.blade_review is not None else None
                    if review is not None:
                        rows=review['source_regions'] if self.show_legacy_source else []
                    else:rows=self.source_regions.at(pts) if self.source_regions else []
                    primitives=(overlay_primitives(review,include_model_reference=self.show_model_reference,
                        include_model_contours=self.show_model_runner,include_model_body=self.show_model_body,
                        include_source_structures=self.show_blade_review,
                        include_source_legacy=self.show_legacy_source,include_ice_grid=self.show_source_ice_grid,
                         include_trajectory=self.show_source_model_trajectory) if review is not None else [])
                    if self.body_overlay is not None:
                        body_items=body_overlay_primitives(self.body_overlay,self.frame,
                            show_model=review is None and self.show_model_body)
                        primitives.extend(p for p in body_items if self.show_body_observations
                                          or p['evidence_kind'] in ('model_body_projection','model_edge_projection'))
                    width,height=self.source_image_size
                    display_width=max(100.,imgui.get_content_region_available()[0])
                    self.gui_source_image(rows,(0.,0.,float(width),float(height)),display_width,primitives,full_image=True)
                    crops=[]
                    for source_row in ([] if review is None else review.get('source_structures',[])):
                        source_points=[np.asarray(f.get('points_uv',[]),float)for f in source_row['features'].values()if len(f.get('points_uv',[]))]
                        if source_points and any(not k.startswith('anatomical_landmark_region') for k in source_row['features']):
                            crops.append((source_row.get('foot'),source_row.get('source_track_id'),np.concatenate(source_points)))
                    if not crops:
                        bounds=[primitive['points'] for primitive in primitives if primitive['kind']!='text'
                                and primitive.get('evidence_kind') not in ('model_body_projection','model_plane_trajectory')]
                        if review is None:bounds=[region_outline(row)for row in rows]
                        if bounds:crops=[(None,None,np.concatenate(bounds))]
                    if self.body_overlay is not None:
                        body_points=[p['points'] for p in primitives if p.get('evidence_kind')=='actual_body_observation']
                        if body_points:
                            point=np.concatenate(body_points);lower=np.maximum(point.min(0)-35,0)
                            upper=np.minimum(point.max(0)+35,[width,height])
                            if np.all(upper>lower):
                                extent=upper-lower
                                self.gui_source_image(rows,(*lower,*upper),min(display_width,400.*extent[0]/extent[1]),primitives)
                    for source_foot,source_track,points in crops:
                        lower=np.maximum(points.min(0)-35,0);upper=np.minimum(points.max(0)+35,[width,height])
                        if np.all(upper>lower):
                            imgui.text('源鞋刀放大 | foot=%s%s'%(str(source_foot),''if source_track is None else' | '+source_track))
                            crop_width=min(display_width,420.*(upper[0]-lower[0])/max(upper[1]-lower[1],1.))
                            self.gui_source_image(rows,(*lower,*upper),crop_width,primitives)
                    if not crops and self.body_overlay is None and (self.show_blade_review or review is None):
                        imgui.text('本曝光没有完整源结构描线；不以模型线冒充源图结果。')
                    for row in rows:
                        used=observation_used(state,row,self.frame)
                        used_label='unknown' if used=='unknown' else ('是' if used else '否')
                        imgui.text_wrapped('%s | foot=%s | %s | %s | 本PTS/foot新增观测入优化=%s'%
                            (row.get('id',''),row.get('foot','unknown'),row['role'],row['kind'],used_label))
                    if review is not None:
                        for location in review.get('source_plane_locations',[]):
                            xy=location['xy_conditional_m'];radius=location.get('pixel_radius_max_offset_m')
                            imgui.text_wrapped('源交界代表位置：X %.3f m / Y %.3f m（当前场地尺度；拟合使用整段有限范围）'%(xy[0],xy[1]))
                            if radius is not None:imgui.text_wrapped('像素定位范围约 %.1f cm；未含相机/场地标定误差。'%(radius*100))
                            imgui.text_wrapped('已按连续动作识别为支撑脚；坐标按源交界位于冰面计算，未据此判定逐点接触和内外刃。')
                            fit_binding=self.blade_review.document.get('source_structure_fit_variants',{}).get(self.variant['id'],{})
                            measured=next((r for r in fit_binding.get('support_diagnostics',[])if r['pts']==pts and r['foot']==location['foot']),None)
                            if measured is not None:
                                outside=float(np.linalg.norm(measured['outside_source_range_xy_conditional_m']))
                                imgui.text_wrapped('模型钢刃见证点XY离源范围 %.1f cm；参考面高度 %.1f cm（几何诊断）'%(outside*100,measured['predicted_runner_height_conditional_m']*100))
                    if review is not None and self.show_legacy_source:
                        for row in review['source_boot_axes']:
                            imgui.text_wrapped('源鞋轴 foot=%d | %s | 不确定性：%s'%
                                (row['foot'],row.get('role','unknown'),row.get('source_uncertainty','unknown')))
                        for row in review['source_steel_segments']:
                            imgui.text_wrapped('原片可见钢子段 foot=%d（非刀前后端）| %s'%
                                (row['foot'],row.get('uncertainty','unknown')))
                if self.catalog.config.get('clock_domain'):
                    imgui.text_wrapped('青色和橙色为观测层关键点，遮挡位置可能误检。模型线按逐层相机回投。')
                else:
                    imgui.text_wrapped('区域来自原图；3D范围为同源名义平面条件诊断，不是第二份观测。')
            imgui.end()

    def gui_source_image(self,rows,crop,display_width,primitives=(),*,full_image=False):
        """Draw saved native pixels/projections; no geometry is inferred here."""
        left,top,right,bottom=crop;width,height=self.source_image_size
        scale=display_width/max(right-left,1.);display_height=(bottom-top)*scale
        x,y=imgui.get_cursor_screen_pos()
        imgui.image(self.source_texture.glo,display_width,display_height,
            uv0=(left/width,top/height),uv1=(right/width,bottom/height))
        draw=imgui.get_window_draw_list()
        draw.push_clip_rect(x,y,x+display_width,y+display_height,True)
        try:
            if self.blade_review is None:
                for row in rows:
                    outline=region_outline(row);points=(outline-[left,top])*scale+[x,y]
                    color=imgui.get_color_u32_rgba(*((1.,.64,.12,1.) if row['role']=='fit' else (.75,.4,1.,1.)))
                    for a,b in zip(points[:-1],points[1:]):draw.add_line(*map(float,a),*map(float,b),color,2.)
            for primitive in primitives:
                points=(primitive['points']-[left,top])*scale+[x,y]
                color=imgui.get_color_u32_rgba(*primitive['color'])
                if primitive['kind']=='line':
                    for a,b in zip(points[:-1],points[1:]):draw.add_line(*map(float,a),*map(float,b),color,primitive['width'])
                elif primitive['kind']=='point':draw.add_circle_filled(*map(float,points[0]),3.,color)
                else:draw.add_text(float(points[0,0]+4),float(points[0,1]+3),color,primitive['text'])
            if full_image and self.footwork_overlay is not None:
                self.footwork_overlay.draw(imgui,draw,self.source_texture_pts,self.variant,
                                           self.source_image_size,x,y,scale)
        finally:draw.pop_clip_rect()

    def gui_height_plot(self,label,series,band=None):
        """Plot saved millimetres against source time, leaving NaN gaps open."""
        imgui.text(label)
        finite=[np.asarray(values)[np.isfinite(values)] for values,_ in series]
        samples=np.concatenate([values for values in finite if len(values)]+[np.array([-6.,6.])])
        low,high=float(samples.min()),float(samples.max());pad=max(1.,(high-low)*.08)
        low-=pad;high+=pad
        imgui.text('%.1f 至 %.1f 条件毫米  |  原片 %.2f–%.2f 秒'%(low,high,self.catalog.seconds[0],self.catalog.seconds[-1]))
        x,y=imgui.get_cursor_screen_pos();width=max(100.,imgui.get_content_region_available()[0]);height=72.
        draw=imgui.get_window_draw_list()
        color=imgui.get_color_u32_rgba
        draw.add_rect_filled(x,y,x+width,y+height,color(.07,.09,.12,1.))
        def py(value):return y+height-(value-low)/(high-low)*height
        if band is not None:
            draw.add_rect_filled(x,py(band[1]),x+width,py(band[0]),color(.3,.65,.35,.20))
        draw.add_line(x,py(0.),x+width,py(0.),color(.65,.7,.75,.65))
        seconds=self.catalog.seconds
        px=x+(seconds-seconds[0])/(seconds[-1]-seconds[0])*width
        for values,rgba in series:
            values=np.asarray(values);valid=np.isfinite(values)
            for index in np.flatnonzero(valid[:-1]&valid[1:]):
                draw.add_line(float(px[index]),py(float(values[index])),float(px[index+1]),py(float(values[index+1])),color(*rgba),1.5)
            # Isolated supported exposures remain visible without inventing a
            # continuous support interval through neighbouring unknowns.
            isolated=valid & ~np.r_[False,valid[:-1]] & ~np.r_[valid[1:],False]
            for index in np.flatnonzero(isolated):
                draw.add_circle_filled(float(px[index]),py(float(values[index])),1.5,color(*rgba))
        cursor=float(px[self.frame]);draw.add_line(cursor,y,cursor,y+height,color(1.,1.,1.,.8))
        imgui.dummy(width,height)

    def gui_rinkspace(self):
        imgui.set_next_window_position(14,14,condition=imgui.FIRST_USE_EVER)
        imgui.set_next_window_size(self.control_panel_width,self.window.size[1]-28,condition=imgui.FIRST_USE_EVER)
        with imgui.font(self.zh_font):
            imgui.begin('RinkSpace 三维结果播放器')
            domain=self.catalog.config.get('clock_domain')
            clock_name='动作' if domain=='motion' else '原片'
            imgui.text_wrapped('%s | %s %.3f–%.3f 秒'%(self.catalog.config['shot'],clock_name,
                                                      self.catalog.seconds[0],self.catalog.seconds[-1]))
            imgui.text_wrapped('轨迹版本：'+replay_caption(self.catalog,self.variant))
            imgui.text_wrapped('冰场：'+self.catalog.config.get('scene_label','本轮人体实验配套的冻结场景'))
            imgui.text_colored('当前人体结果：候选，尚未验收',1.,.78,.32)
            imgui.separator()
            labels=[q['label'] for q in self.catalog.variants]
            index=next(i for i,v in enumerate(self.catalog.variants) if v['id']==self.variant['id'])
            imgui.set_next_item_width(-1)
            changed,index=imgui.combo('##result',index,labels)
            if changed:
                try:self.load_variant(self.catalog.variants[index]['id']);self.save_session()
                except Exception as error:self.error=str(error)
            if self.error:imgui.text_wrapped('加载失败：'+self.error)
            f=self.frame;seconds=self.catalog.seconds[f]
            imgui.text('当前 candidate id：'+self.variant['id'])
            window=self.sequence.state.get('window_mask')
            binding=self.sequence.state.get('footwear_binding_applied_mask')
            refined=self.sequence.state.get('body_refinement_window_mask')
            if domain:
                imgui.text_wrapped(self.catalog.config['body_scope_label'])
            elif binding is not None:
                imgui.text_wrapped(self.catalog.config.get('footwear_scope_label','装备配准作用范围按保存的 mask 显示。'))
                imgui.text_colored('本帧装备：共享穿合绑定已作用' if bool(binding[f]) else '本帧装备：沿用保存的参考几何',1.,.78,.32)
                if refined is not None:
                    reference=self.variant.get('body_reference_label','fullbody1102')
                    intervals=self.variant.get('body_refinement_intervals_seconds',self.catalog.config.get('body_refinement_intervals_seconds',[]))
                    native_intervals=self.variant.get('body_refinement_intervals_pts')
                    if native_intervals is not None:
                        pts=int(self.catalog.pts[f])
                        affected=any(first<=pts<=last for first,last in native_intervals)
                        imgui.text('本帧人体：保存的控制更新影响此曝光' if affected else '本帧人体：沿用 '+reference)
                        imgui.text('控制变化原片区间：%d 段（详见 A/B/C 报告）'%len(native_intervals))
                    else:
                        imgui.text('本帧人体：本轮窗口优化候选' if bool(refined[f]) else '本帧人体：沿用 '+reference)
                        if intervals:
                            imgui.text_wrapped('人体新增优化仅原片 '+ '、'.join('%g–%g 秒'%tuple(interval) for interval in intervals)+'；其他人体沿用 '+reference+'。')
                imgui.text_wrapped(self.catalog.config.get('body_scope_label','整节目人体尚未完成；鞋内配合与接触仍未验收。'))
            elif window is not None:
                if bool(window[f]):imgui.text_colored('本帧：本轮窗口内优化候选，未核验',1.,.78,.32)
                else:imgui.text_colored('本帧：段外保存参考，未参与本轮优化',1.,.7,.35)
                imgui.text_wrapped(self.catalog.config.get('body_scope_label','保存时间轴用于对照；本轮只优化标记窗口，整节目人体尚未完成。'))
            else:imgui.text('本帧：历史保存候选，未参与本轮全身优化')
            if domain:
                packet=self.catalog.packet
                actual=packet['motion_ns'][f]*1e-9
                scope = self.catalog.config.get('motion_window')
                if scope:
                    imgui.text('节目时间 %.3f 秒'%((int(packet['motion_ns'][f])-scope['origin_ns'])*1e-9))
                if scope and packet['motion_ns'][f] < scope['first_fitted_ns']:
                    imgui.text_colored('开场推断与衔接段，仅用于回放',1.,.78,.32)
                elif packet['source_frame'][f] < 0:
                    imgui.text_colored('动作 %.3f 秒   切镜间求解样本，无原片曝光'%actual,1.,.78,.32)
                else:
                    num,den=packet['source_time_base']
                    pts=int(packet['source_pts'][f])
                    source=pts*num/den
                    imgui.text('原片 %02d:%06.3f  F%d  PTS %d'%(int(source//60),source%60,
                                                             packet['source_frame'][f],pts))
                    imgui.text('动作 %.3f 秒   %s   延迟 %d ms'%(actual,packet['source_shot'][f],packet['delay_ms'][f]))
            else:
                imgui.text('原片时间：%06.3f 秒  |  PTS %d'%(seconds,self.catalog.pts[f]))
            imgui.text('当前片段帧：%d / %d'%(f+1,len(self.catalog.pts)))
            if self.trajectory_reference == 'com':
                if self.tracking_points is None:
                    imgui.text_wrapped('本候选缺少保存的质量近似 COM，主轨迹和速率不可用。')
                else:
                    position = self.tracking_points[f]
                    velocity = self.com_velocity[f]
                    imgui.text('估算 COM XYZ：%.3f / %.3f / %.3f 条件米' % tuple(position))
                    imgui.text('COM 速率：%.3f 条件米/秒' % np.linalg.norm(velocity))
                    velocity_source='按动作时钟求导' if domain else '按源时钟差分'
                    imgui.text('水平 %.3f | 竖直 %+.3f（%s）' %
                               (np.linalg.norm(velocity[:2]), velocity[2],velocity_source))
            if self.source_navigation:
                labels=[row['label'] for row in self.source_navigation]
                changed,selected=imgui.combo('摄影切镜',self.source_navigation_index,labels)
                if changed:
                    self.source_navigation_index=selected
                    self.seek(self.source_navigation[selected]['frame'])
                cut=self.source_navigation[self.source_navigation_index]
                if imgui.button('切前一曝光'):self.seek(cut['previous_frame'])
                imgui.same_line()
                if imgui.button('切后一曝光'):self.seek(cut['frame'])
                imgui.text('精确 PTS %d → %d'%(cut['previous_pts'],cut['pts']))
            if self.action_navigation:
                labels=[row['label'] for row in self.action_navigation]
                changed,selected=imgui.combo('完整动作',self.action_navigation_index,labels)
                if changed:
                    self.action_navigation_index=selected
                    self.seek(self.action_navigation[selected]['start_frame'])
                episode=self.action_navigation[self.action_navigation_index]
                if imgui.button('动作起点'):self.seek(episode['start_frame'])
                imgui.same_line()
                if imgui.button('动作终点'):self.seek(episode['end_frame'])
                worst=episode.get('worst_pts')
                if type(worst)is int:
                    j=int(np.searchsorted(self.catalog.pts,worst))
                    if episode['start_frame']<=j<=episode['end_frame'] and self.catalog.pts[j]==worst:
                        imgui.same_line()
                        if imgui.button('最差曝光'):self.seek(j)
                imgui.text('%s区间 %.2f–%.2f 秒'%(clock_name,self.catalog.seconds[episode['start_frame']],self.catalog.seconds[episode['end_frame']]))
                if episode.get('reason_zh'):imgui.text_wrapped(episode['reason_zh'])
            s=self.sequence.state
            if self.blade_review is not None:
                for line in diagnostic_lines(self.blade_review.at(self.variant['id'],int(self.catalog.pts[f]))):
                    imgui.text_wrapped(line)
                imgui.text_wrapped('方向速率只显示保存的模型20ms变化，不作原片准确性验收阈值；刀轴角差只在可辨源证据处显示；模板端点对应仍为条件假设。')
            for foot in range(2):
                phase=source_value(s,'source_action_phase',f,foot)
                mode=source_value(s,'source_support_mode',f,foot)
                confidence=source_value(s,'source_support_confidence',f,foot)
                confidence_label='unknown' if confidence=='unknown' else '%.2f'%confidence
                used=source_value(s,'support_image_in_optimization',f,foot)
                used_label='unknown' if used=='unknown' else str(bool(used))
                imgui.text_wrapped('足 %d | source_action_phase=%s | source_support_mode=%s | source_support_confidence=%s | support_image_in_optimization=%s'%
                    (foot,phase,mode,confidence_label,used_label))
            if imgui.button('上一帧  ,'):self.seek(f-1)
            imgui.same_line()
            if imgui.button('暂停  空格' if self.run_animations else '播放  空格'):self.toggle_animation(not self.run_animations)
            imgui.same_line()
            if imgui.button('下一帧  .'):self.seek(f+1)
            imgui.set_next_item_width(-1)
            changed,value=imgui.slider_int('##frame',f+1,1,len(self.catalog.pts),format='%d')
            if changed:self.seek(value-1)
            imgui.set_next_item_width(150)
            changed,value=imgui.input_int('跳到片段帧',f+1)
            if changed:self.seek(value-1)
            imgui.set_next_item_width(150)
            changed,index=imgui.combo('播放速度',[.25,.5,1.,2.].index(self.speed),['0.25 倍','0.5 倍','1 倍','2 倍'])
            if changed:self.set_speed([.25,.5,1.,2.][index])
            if self.trajectory_reference=='com' and self.view_mode in ('feet','feet_oblique','feet_side','feet_end'):
                _, self.follow = imgui.checkbox('播放时跟随双鞋（保留观察角度）', self.follow)
            elif self.trajectory_reference == 'com' and self.view_mode not in ('grasp', 'support_top', 'support_side'):
                if self.tracking_points is None:
                    imgui.text('本候选的 COM 跟随不可用。')
                else:
                    _, self.follow = imgui.checkbox('播放时跟随 COM（保留观察角度）', self.follow)
            else:
                _, self.follow = imgui.checkbox('播放时跟随运动员（保留观察角度）', self.follow)
            imgui.text('取消跟随后，当前观察位置固定；拖动仍可自由旋转／平移。')
            imgui.separator()
            for i,(label,key) in enumerate([('自由 / 回到人体  X','free'),('侧视 XZ','side'),('侧视 YZ','end'),('俯视','top'),('全冰场','rink')]):
                if i in (1,3,4):imgui.same_line()
                if imgui.button(label):self.set_view(key)
            if imgui.button('支撑足 %d 俯视'%self.catalog.config.get('support_foot',1)):self.set_view('support_top')
            imgui.same_line()
            if imgui.button('支撑足侧视'):self.set_view('support_side')
            if imgui.button('抓握／自由鞋特写'):self.set_view('grasp')
            imgui.text('左键拖动：旋转  |  右键拖动：平移')
            imgui.text('滚轮：缩放；暂停后也可自由观察')
            imgui.separator()
            layers = [('人体表面','surface'),('人体骨架','skeleton'),('鞋和冰刀','shoes')]
            if self.trajectory_reference == 'com':
                if self.tracking_points is not None:
                    layers.extend([('整段 COM 三维轨迹（绿）','trajectory'),
                                   ('COM 向参考冰面竖直投影轨迹（青绿）','com_projection')])
                layers.append(('整段骨盆投影 G 轨迹（黄，对照）','pelvis_trajectory'))
            else:
                layers.append(('整段骨盆投影轨迹','trajectory'))
            layers.extend([('骨盆 P、地面投影 G 与竖线','pelvis'),('冰场线和广告','rink_lines'),('围挡','boards'),('冰面','ice')])
            for label,key in layers:
                changed,self.visible[key]=imgui.checkbox(label,self.visible[key])
                if changed:self.apply_visibility()
            imgui.set_next_item_width(175)
            changed,self.surface_alpha=imgui.slider_float('人体透明度',self.surface_alpha,.08,1.,format='%.2f')
            if changed:self.layers['surface'][0].color=(.58,.69,.84,self.surface_alpha)
            imgui.set_next_item_width(175)
            changed,self.ice_alpha=imgui.slider_float('冰面透明度',self.ice_alpha,.02,1.,format='%.2f')
            if changed:self.ice.color=(.76,.85,.91,self.ice_alpha)
            imgui.separator()
            s=self.sequence.state;gear=s['gear'][f]
            changed,inspection=imgui.checkbox('穿戴检查：人体、半透明鞋与鞋口',self.wear_inspection)
            if changed:self.set_wear_inspection(inspection)
            if imgui.button('足鞋近看'):self.set_view('feet')
            imgui.same_line()
            if imgui.button('鞋口斜俯视'):self.set_view('feet_oblique')
            imgui.same_line()
            if imgui.button('同侧视角'):self.set_view('feet_side')
            imgui.same_line()
            if imgui.button('足鞋正视'):self.set_view('feet_end')
            imgui.set_next_item_width(175)
            changed,self.boot_alpha=imgui.slider_float('鞋帮透明度',self.boot_alpha,.08,1.,format='%.2f')
            if changed:
                for node in self.layers['shoes']:
                    if node.name.startswith('Boot candidate'):node.color=(*node.color[:3],self.boot_alpha)
            for label,key in [('足床与锚点','footbed'),('内腔线框','cavity'),('小腿/下鞋/刀具坐标轴','axes'),('模型鞋刀 F/L/U 与冰面法向（非源接触）','blade_axes'),('标色鞋口边界','collar')]:
                changed,self.visible[key]=imgui.checkbox(label,self.visible[key])
                if changed:self.apply_visibility()
            if self.visible['blade_axes']:
                if 'skate_R' in s and 'skate_origin' in s:
                    for foot in range(2):imgui.text_wrapped('足 %d | F 红（前向）/ L 绿（横向）/ U 蓝（向上）；保存模型轴，非源接触。'%foot)
                    saved_normal=any(node.name.startswith('Model skate iceN ') for node in self.layers.get('blade_axes',[]))
                    imgui.text_wrapped('iceN 黄：保存的冰面法向。' if saved_normal else 'iceN 未保存或精确 PTS 不齐；不补造法向箭线。')
                else:imgui.text_wrapped('本候选未保存版本鞋刀旋转与原点，F/L/U 未知。')
            imgui.set_next_item_width(175)
            changed,section=imgui.combo('鞋壳剖面',self.boot_section,['不隐藏','隐藏侧面 0','隐藏侧面 1','隐藏朝向相机侧面'])
            if changed:
                previous=self.boot_section;self.boot_section=section
                try:self.load_variant(self.variant['id'])
                except Exception as error:self.boot_section=previous;self.error=str(error)
            topology=self.variant.get('shell_topology','saved' if 'template_version' in s or 'boot_surface' in s else 'open_collar')
            if 'skate_mesh_local_m' in s and 'template_version' not in s:
                topology='saved_assembly'
            imgui.text('鞋面拓扑：'+{'closed_hull':'历史封闭凸包','open_collar':'22 面开放鞋口',
                'saved':'保存的固定拓扑 / 动态上帮','saved_assembly':'保存的刚性上帮与完整鞋刀装配'}.get(topology,topology))
            if self.wear_inspection:
                if not any(key in s for key in ('cavity','skate_cavity','skate_cavity_local_m')):
                    imgui.text_wrapped('本结果缺少保存的内腔网格。')
                if 'anchor_labels' in s:imgui.text_wrapped('锚点（红/绿/黄/青）：'+' / '.join(str(x) for x in s['anchor_labels']))
                if 'axis_labels' in s:imgui.text_wrapped('小腿 / 下鞋 / 刀具轴：XYZ 依次为红 / 绿 / 蓝')
                for key,label in [('cavity_penetration','内腔越界'),('heel_drift','足跟偏移'),('forefoot_error','前掌错位')]:
                    if key in s:imgui.text('%s 0/1：%.2f / %.2f 条件毫米'%(label,*(s[key][f]*1000)))
                if 'effective_ankle_relative_rotation' in s:
                    trace=np.trace(s['effective_ankle_relative_rotation'][f],axis1=-2,axis2=-1)
                    angles=np.degrees(np.arccos(np.clip((trace-1)/2,-1,1)))
                    imgui.text('有效小腿—足段转角：%.1f / %.1f 度'%tuple(angles))
                if 'blade_tilt_rad' in s:imgui.text('世界刀具倾角：%.1f / %.1f 度'%tuple(np.degrees(s['blade_tilt_rad'][f])))
                if 'upper_deformation' in s:
                    for foot in range(2):imgui.text('上帮 %d 系数：%s'%(foot,' / '.join('%.4g'%x for x in s['upper_deformation'][f,foot])))
                imgui.text_wrapped('内腔/间隙为工程先验；有效转角不等同解剖背屈/内翻，形变系数不代表材料刚度。')
            imgui.text('粉色 P：骨盆；黄色 G：骨盆竖直投影')
            imgui.text('橙 / 青：两只鞋刀，左右身份尚未确认')
            if 'com_world_mid' in s:
                changed,self.visible['com']=imgui.checkbox('质量近似 COM ×（绿，非真实质心）',self.visible['com'])
                if changed:self.apply_visibility()
                imgui.text_wrapped('COM 只读取保存的条件米制质量近似；显示程序不从骨盆或表面重新推算。')
            else:imgui.text('本候选未保存质量近似 COM，无法显示。')
            if 'blade_material_world_mid' in s:
                changed,self.visible['blade_material']=imgui.checkbox('刀材料点／轴（后蓝／中黄／前白）',self.visible['blade_material'])
                if changed:self.apply_visibility()
                imgui.text_wrapped('每只刀三个固定材料点，按后／中／前区分；它们不是接冰点。')
            else:imgui.text('本候选未保存三刀材料点，无法显示。')
            if 'template_version' in s:
                imgui.text_wrapped('鞋刀模板：'+str(s['template_version'])+'；绑定：'+str(s['binding_version']))
                imgui.text('鞋刀：保存的完整下鞋实体、上鞋与精确双刃')
                for label,key in [('witness 接触候选 ◇（洋红，非真接冰）','contact'),('刀上固定参考点与整段轨迹','skate_reference')]:
                    changed,self.visible[key]=imgui.checkbox(label,self.visible[key])
                    if changed:self.apply_visibility()
                for foot in range(2):
                    mode=str(s['skate_contact_mode'][f,foot]);confidence=s['skate_contact_confidence'][f,foot]
                    label={'unknown':'未知','airborne':'腾空','glide':'滑行候选','pick':'刀齿候选'}[mode]
                    imgui.text('足 %d 接触：%s；保存置信度 %.2f'%(foot,label,confidence))
                imgui.text('模型冰面余量 0/1：%.4g / %.4g 条件米（含工程容差）'%tuple(s['skate_clearance_m'][f]))
                gap=s['skate_support_gap_m'][f]
                imgui.text('支持候选相对模型冰面的高度：'+('未知' if not np.isfinite(gap) else '%.4g 条件米'%gap))
                imgui.text_wrapped('场地、相机、人体与鞋刀的联合误差尚未标定；这些数值不能判定毫米级或厘米级的真实悬空、穿冰或接触。')
                self.gui_height_plot('模型冰面余量（橙 / 青）；零线仅为工程参考',
                    [(s['skate_clearance_m'][:,0]*1000,(.98,.43,.14,1.)),(s['skate_clearance_m'][:,1]*1000,(.12,.85,1.,1.))])
                band=np.array([-2.,3.])*self.sequence.meta['uniform_unit_reexpression_ratio']
                self.gui_height_plot('支持候选的模型高度；空白为未知',
                    [(s['skate_support_gap_m']*1000,(.55,1.,.65,1.))],band=band)
                imgui.text_wrapped('曲线使用条件毫米换算显示；绿带 %.2f 至 %.2f 是旧版工程参考，并非测量误差范围或接冰验收标准。接触结论需源图和连续运动证据。witness 会沿刀弧移动，其导数不是刀具速度。'%tuple(band))
                imgui.text_wrapped('刃线按局部 y 两侧显示，未推定内/外刃；真实入冰量和压力未知。')
            else:
                imgui.text('接冰状态：未知（显示程序不强制贴冰）')
                if 'skate_mesh_local_m' in s:
                    imgui.text('鞋刀：保存的鞋帮、鞋底、刀架、钢刃与刀齿')
                    if 'skate_upper_motion_source' in s:
                        imgui.text_wrapped('上帮和内腔来源：'+str(s['skate_upper_motion_source']))
                    else:imgui.text_wrapped('上帮和内腔随保存的踝变换刚性运动。')
                elif gear.shape[1]==5:imgui.text_colored('此旧版只有刀刃代理，没有拟合鞋壳',1.,.7,.35)
                else:imgui.text('鞋刀：保存的刚性鞋壳与刀刃下缘')
            if bool(s['source_lower_body_inferred'][f]):imgui.text_colored('本帧下肢观测不足，含推断',1.,.45,.35)
            if bool(s['source_identity_suspect'][f]):imgui.text_colored('本帧存在左右身份疑点',1.,.45,.35)
            imgui.text('统一世界坐标：Z 向上；单位：米')
            imgui.text('显示尺度：%.9g 米 / 场景单位'%self.catalog.scale)
            if uses_legacy_presentation(self.catalog) or 'template_version' in s:
                imgui.text_wrapped('体型沿用原实验的近似身高假设。三维显示用于查错，不代表鞋刀或接冰已准确。')
            else:
                stature=self.catalog.config.get('stature_barefoot_m')
                if stature is not None:imgui.text('保存的赤足网格身高：%.3f 米'%stature)
                elif self.catalog.config.get('body_scale_status') == 'uncalibrated':imgui.text('人体尺度尚未校准。')
            imgui.end()




class FootworkSourcePlayer(Viewer):
    """The native source panel without any mesh preparation or session writes."""

    # Share the existing paced playback loop, decoded texture and source
    # coordinates. Do not construct a ResultsPlayer or open a CachedSequence.
    run = ResultsPlayer.run
    release_source_texture = ResultsPlayer.release_source_texture
    load_source_texture = ResultsPlayer.load_source_texture
    gui_source_image = ResultsPlayer.gui_source_image

    def __init__(self, catalog, variant, overlay):
        self.catalog, self.variant, self.footwork_overlay = catalog, variant, overlay
        self.exposure_clock = ExposureClock(catalog.pts, catalog.time_base)
        self.frame, self.speed = 0, 1.
        self.source_reader = self.source_texture = self.source_texture_pts = self.blade_review = None
        C.update_conf(dict(window_type='pyglet', device='cpu', z_up=True, server_enabled=False,
                           scene_fps=self.exposure_clock.nominal_rate, run_animations=False,
                           auto_set_floor=False, auto_set_camera_target=False, shadows_enabled=False,
                           export_dir=str(catalog.session_root)))
        super().__init__(title='RinkSpace · 原片步法复核', size=(1120, 740))
        install_dynamic_buffers(self.imgui)
        self._imgui_io = imgui.get_io()
        self._imgui_io.ini_file_name = None
        self._zh_ranges = self._imgui_io.fonts.get_glyph_ranges_chinese_full()
        self.zh_font = self._imgui_io.fonts.add_font_from_file_ttf(
            'C:/Windows/Fonts/msyh.ttc', 18 * self.window.pixel_ratio, glyph_ranges=self._zh_ranges)
        self.imgui.refresh_font_texture()
        self.scene.floor.enabled = self.scene.origin.enabled = self.scene.camera_target.enabled = False
        self.gui_controls = {'source': self.gui_source, 'exit': self.gui_exit}

    def close(self):
        if self.source_reader is not None:
            self.source_reader.close()
            self.source_reader = None
        self.release_source_texture()
        self.window.is_closing = True

    def toggle_animation(self, run):
        super().toggle_animation(run)
        self.exposure_clock.reset(self.frame, time.perf_counter())

    def seek_source(self, index):
        self.frame = max(0, min(index, len(self.catalog.pts)-1))
        self.toggle_animation(False)

    def gui_source(self):
        if self.run_animations:
            self.frame = self.exposure_clock.index(time.perf_counter(), self.speed)
        width, height = self.window_size
        imgui.set_next_window_position(0, 0)
        imgui.set_next_window_size(width, height)
        with imgui.font(self.zh_font):
            imgui.begin('原片', flags=imgui.WINDOW_NO_TITLE_BAR | imgui.WINDOW_NO_RESIZE | imgui.WINDOW_NO_MOVE)
            if imgui.button('暂停' if self.run_animations else '播放'):
                self.toggle_animation(not self.run_animations)
            for label, offset in [('上一帧', -1), ('下一帧', 1)]:
                imgui.same_line()
                if imgui.button(label):
                    self.seek_source(self.frame + offset)
            imgui.same_line()
            changed, half = imgui.checkbox('半速', self.speed == .5)
            if changed:
                self.speed = .5 if half else 1.
                self.exposure_clock.reset(self.frame, time.perf_counter())
            imgui.same_line()
            self.footwork_overlay.controls(imgui)
            changed, index = imgui.slider_int('原片曝光', self.frame, 0, len(self.catalog.pts)-1)
            if changed:
                self.seek_source(index)
            pts = int(self.catalog.pts[self.frame])
            imgui.text(f'PTS {pts}')
            self.load_source_texture(pts)
            if self.source_error:
                imgui.text_wrapped(self.source_error)
            elif self.source_texture_pts == pts:
                w, h = self.source_image_size
                dx, dy = imgui.get_content_region_available()
                self.gui_source_image([], (0, 0, w, h), max(1., min(dx, dy*w/h)), full_image=True)
            imgui.end()


def main():
    parser=argparse.ArgumentParser(description='RinkSpace saved result player')
    parser.add_argument('--project');parser.add_argument('--data-root');parser.add_argument('--config')
    parser.add_argument('--event-profile', help='Event profile with a configured programme viewer')
    parser.add_argument('--variant');parser.add_argument('--fresh',action='store_true')
    parser.add_argument('--registered-parameter-sha256', help='Open the checksum-bound programme replay with shared presentation defaults')
    parser.add_argument('--registered-mesh', type=Path, help='Exact reviewed mesh named by the selected programme registration')
    parser.add_argument('--footwork-track', type=Path, help='Native PTS footwork subtitle track')
    parser.add_argument('--footwork-lang', choices=('zh','en'), default='zh')
    parser.add_argument('--footwork-source-only', action='store_true',
                        help='Play original exposures with subtitles without constructing a 3D mesh')
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument('--check', action='store_true', help='Verify the saved replay, navigation and footwear without opening a window')
    checks.add_argument('--self-check',action='store_true',help='Verify this application against its own rendered frames; exits after checks')
    checks.add_argument('--benchmark', action='store_true', help='Measure playback, idle pause, minimize and restore in a temporary viewer session')
    args=parser.parse_args()
    catalog=ResultCatalog(args.project,args.data_root,args.config,profile=args.event_profile)
    catalog.registered_mesh = args.registered_mesh
    variant = catalog.variant(args.variant or catalog.config['default_variant'])
    if args.registered_parameter_sha256:
        registered_programme_presentation(catalog, variant, args.registered_parameter_sha256)
    overlay = None
    if args.footwork_track:
        from .footwork_overlay import FootworkOverlay
        overlay = FootworkOverlay.load(args.footwork_track, catalog, variant, args.footwork_lang)
    if args.footwork_source_only:
        if overlay is None or args.self_check or args.benchmark:
            parser.error('--footwork-source-only needs --footwork-track and supports --check for headless validation')
        if args.check:
            print(json.dumps(overlay.check(catalog, variant, imgui)))
        else:
            FootworkSourcePlayer(catalog, variant, overlay).run()
        return
    if args.check:
        check_replay(catalog, variant)
        return
    selected = variant['id'] if args.registered_parameter_sha256 else args.variant
    benchmark = None
    if args.benchmark:
        from .benchmark import PlaybackBenchmark
        # Keep the user's last frame, camera and ImGui layout intact.
        catalog.session_root /= 'benchmark'
        catalog.session_root.mkdir(exist_ok=True)
        benchmark = PlaybackBenchmark(catalog.session_root)
    player=ResultsPlayer(catalog,selected,restore=not (args.fresh or args.benchmark))
    player.footwork_overlay = overlay
    player._announce_first_frame = True
    if args.self_check:
        from .verify import PlayerVerification
        player.verification=PlayerVerification(catalog)
    player.run(benchmark=benchmark)


def check_replay(catalog, variant):
    # Use the same strict native timestamp checks as ResultsPlayer.__init__.
    cuts = catalog.navigation_points()
    events = catalog.navigation_points('events')
    sequence = CachedSequence.from_variant(catalog, variant)
    state = sequence.state
    np.testing.assert_array_equal(state['pts'], catalog.pts)
    components = {}
    if 'template_version' in state:
        components = dict(upper_faces=len(state['skate_upper_faces']),
                          lower_faces=len(state['skate_lower_faces']),
                          lower_parts=np.unique(state['skate_lower_face_parts']).tolist(),
                          cavity_faces=int(state['skate_cavity_faces'].shape[-2]),
                          samples_per_edge=int(state['skate_edge'].shape[-2]))
        route = 'saved_dynamic_upper'
    elif 'skate_mesh_local_m' in state:
        labels = state['skate_mesh_parts']
        components = dict(upper_faces=int(np.count_nonzero(labels == 'upper')),
                          lower_faces=int(np.count_nonzero(labels != 'upper')),
                          lower_parts=np.unique(labels[labels != 'upper']).tolist(),
                          cavity_faces=int(state.get('skate_cavity_faces', np.empty((0,3))).shape[-2]),
                          samples_per_edge=int(state.get('skate_edge_local_m', np.empty((0,3))).shape[-2]),
                          upper_binding=str(state.get('skate_upper_binding','rigid_registered_ankle')))
        route = 'saved_rigid_assembly'
    else:
        route = 'proxy'
    required = {'outsole', 'heel_block', 'front_mount_plate', 'rear_mount_plate',
                'front_post', 'rear_post', 'steel_runner', 'toe_pick_head'}
    missing = sorted(required.difference(components.get('lower_parts', ())))
    complete = bool(components.get('upper_faces', 0)) and not missing
    has_detail = components.get('cavity_faces', 0) > 0 and components.get('samples_per_edge', 0) > 1
    if catalog.config.get('clock_domain'):
        from .layered import check_layered
        if not (complete and has_detail):
            raise ValueError('Incomplete saved skates in layered playback')
        components.update(check_layered(catalog, variant, sequence))
    print(json.dumps(dict(variant=variant['id'], parameter_sha256=variant.get('parameter_sha256'),
        frames=len(catalog.pts), first_pts=int(catalog.pts[0]), last_pts=int(catalog.pts[-1]),
        navigation_cuts=len(cuts), navigation_events=len(events),
        trajectory_reference=catalog.config.get('trajectory_reference','pelvis'),
        footwear=route, complete_skates=complete, has_cavity_and_dual_edges=has_detail,
        missing_lower_parts=missing, **components), ensure_ascii=False), flush=True)


if __name__=='__main__':main()
