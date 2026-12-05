"""Draw the full-programme native body and skate overlay in source pixels."""

from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


class MaterialRaster:
    """Rasterize nearest body, left/right boot and left/right steel surfaces."""

    def __init__(self, body_faces, body_vertices, skate_faces, skate_parts, skate_vertices,
                 image_size=(1920, 1080), *, separate_materials=False, body_regions=None):
        from importlib.util import find_spec
        if find_spec('moderngl') is None:
            from pathlib import Path
            import sys
            from rinkspace.storage import configured_data_root
            data=configured_data_root(Path(__file__).resolve().parents[3])
            sys.path.append(str(data/'runtime_tools/results3d/Lib/site-packages'))
        import moderngl

        self.width, self.height = image_size
        self.ctx = moderngl.create_standalone_context()
        ctx = self.ctx
        self.fbo = ctx.framebuffer(ctx.texture(image_size, 1), ctx.depth_renderbuffer(image_size))
        self.program = ctx.program(vertex_shader='''#version 330
            in vec3 vertex;
            uniform vec2 depth_bounds;
            uniform vec2 half_raster;
            void main() {
                float z = vertex.z;
                vec2 ndc = (vertex.xy + 0.5) / half_raster - 1.;
                float zclip = 2.0 * depth_bounds.y * (z - depth_bounds.x)
                    / (depth_bounds.y - depth_bounds.x) - z;
                gl_Position = vec4(ndc.x * z, -ndc.y * z, zclip, z);
            }''', fragment_shader='''#version 330
            uniform float material;
            out float value;
            void main() { value = material / 255.; }''')
        self.program['half_raster'].value = (self.width / 2., self.height / 2.)
        self.body_vertices = body_vertices
        self.skate_vertices = skate_vertices
        self.points = np.empty((body_vertices + 2 * skate_vertices, 3), dtype=np.float32)
        self.buffer = ctx.buffer(reserve=self.points.nbytes)
        skate_faces = np.asarray(skate_faces, dtype=np.int32)
        steel = np.isin(skate_parts, ('steel_runner', 'toe_pick_head'))
        body_faces = np.asarray(body_faces,dtype=np.int32)
        face_sets = [(1,body_faces)]
        self.display_codes = np.arange(256,dtype=np.uint8)
        self.part_codes = [{},{}]
        names = np.unique(skate_parts)
        if separate_materials and 2+2*len(names)>256:
            raise ValueError('Too many distinct shoe materials for the source raster')
        self.body_codes={'body':1}
        if body_regions is not None:
            labels=np.asarray(body_regions)
            if labels.shape!=(len(body_faces),):raise ValueError('Every body triangle needs a surface name')
            face_sets=[(1,body_faces[labels=='body'])]
            first_body_code=2+2*len(names) if separate_materials else 6
            for code,name in enumerate(sorted(set(labels)-{'body'}),start=first_body_code):
                if code>=256:raise ValueError('Too many named body regions for the source raster')
                self.body_codes[str(name)]=code
                self.display_codes[code]=1
                face_sets.append((code,body_faces[labels==name]))
        for foot in range(2):
            offset = body_vertices + foot * skate_vertices
            faces = skate_faces[foot] if skate_faces.ndim==3 else skate_faces
            if separate_materials:
                for i,name in enumerate(names):
                    code = 2+foot*len(names)+i
                    self.part_codes[foot][str(name)] = code
                    self.display_codes[code] = 4+foot if name in ('steel_runner','toe_pick_head') else 2+foot
                    face_sets.append((code,faces[skate_parts==name]+offset))
            else:
                face_sets.extend(((2 + foot, faces[~steel] + offset),
                                  (4 + foot, faces[steel] + offset)))
        self.draw_ranges = []
        first = 0
        for code, faces in face_sets:
            count = faces.size
            if count:
                self.draw_ranges.append((code, first, count))
            first += count
        indices = np.concatenate([faces.ravel() for _, faces in face_sets])
        self.vao = ctx.vertex_array(self.program, [(self.buffer, '3f', 'vertex')],
                                    ctx.buffer(indices.tobytes()))
        ctx.enable(moderngl.DEPTH_TEST)

    def render(self, body_uvz, skate_uvz, *, materials=None, bounds=None):
        self.points[:self.body_vertices] = body_uvz
        self.points[self.body_vertices:] = skate_uvz.reshape(2 * self.skate_vertices, 3)
        depth = self.points[:, 2]
        positive = depth[depth > 0]
        if not positive.size or not np.isfinite(self.points).all():
            raise ValueError('Native mesh projection needs finite coordinates and positive depth')
        near, far = float(positive.min()), float(positive.max())
        margin = max(.001, .02 * (far - near), 1e-5 * far)
        with self.ctx:
            self.program['depth_bounds'].value = (max(near * .5, near - margin), far + margin)
            self.buffer.write(self.points.tobytes())
            self.fbo.use()
            self.fbo.clear(depth=1.)
            for code, first, count in self.draw_ranges:
                if materials is not None and code not in materials:
                    continue
                self.program['material'].value = code
                self.vao.render(vertices=count, first=first)
            if bounds is None:
                x,y,b,h=0,0,self.width,self.height
            else:
                x,y,b,h=map(int,bounds)
                if not (0<=x<b<=self.width and 0<=y<h<=self.height):
                    raise ValueError('Material readback bounds lie outside the image')
            pixels = self.fbo.read(viewport=(x,self.height-h,b-x,h-y),components=1,alignment=1)
        return np.frombuffer(pixels, np.uint8).reshape(h-y,b-x)[::-1]


@lru_cache(maxsize=1)
def source_clock_prefix():
    tile = Image.new('RGB', (52, 32), (18, 24, 29))
    font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 22)
    ImageDraw.Draw(tile).text((1, 1), '原片', font=font, fill='white')
    return np.asarray(tile)


def draw_source_clock(image, source_pts, time_base):
    num, den = map(int, time_base)
    millis = (int(source_pts) * num * 1000 + den // 2) // den
    minutes, rest = divmod(millis, 60000)
    seconds, ms = divmod(rest, 1000)
    label = f'{minutes:02}:{seconds:02}.{ms:03}'
    x, y = 28, image.shape[0] - 58
    cv2.rectangle(image, (x, y), (x + 210, y + 36), (18, 24, 29), -1)
    image[y + 2:y + 34, x + 6:x + 58] = source_clock_prefix()
    cv2.putText(image, label, (x + 65, y + 26), cv2.FONT_HERSHEY_SIMPLEX,
                .80, (255, 255, 255), 2, cv2.LINE_AA)
    return image


def draw_native_overlay(raw_rgb, mask, body_uv, skate_uv, runner_uv, parents, source_pts, time_base):
    """Draw the original review palette using native projection and depth visibility."""
    image = raw_rgb.copy()
    for code, color in ((1, (38, 164, 139)), (2, (236, 146, 45)), (3, (49, 138, 245)),
                        (4, (214, 76, 130)), (5, (239, 38, 112))):
        layer = np.asarray(mask == code, dtype=np.uint8)
        paths, _ = cv2.findContours(layer, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        if paths:
            cv2.drawContours(image, paths, -1, color, 1, cv2.LINE_AA)

    body = np.rint(body_uv).astype(int)
    ends = np.rint(skate_uv).astype(int)
    runners = np.rint(runner_uv).astype(int)
    dark = (21, 28, 33)
    green = (48, 233, 186)
    for j in range(1, len(body)):
        a, b = tuple(body[parents[j]]), tuple(body[j])
        cv2.line(image, a, b, dark, 2, cv2.LINE_AA)
        cv2.line(image, a, b, green, 1, cv2.LINE_AA)
    for j, point in enumerate(body):
        radius = 3 if j < 22 else 2
        cv2.circle(image, tuple(point), radius, dark, -1, cv2.LINE_AA)
        cv2.circle(image, tuple(point), radius - 1, green, -1, cv2.LINE_AA)

    hidden = []
    pad = np.ones((3, 3), dtype=np.uint8)
    for foot, color in enumerate(((255, 172, 31), (80, 176, 255))):
        vertices = np.vstack((ends[foot], runners[foot]))
        x, y = np.maximum(vertices.min(0) - 6, [0, 0])
        right, bottom = np.minimum(vertices.max(0) + 7, [image.shape[1], image.shape[0]])
        if right <= x or bottom <= y:
            continue
        zone = mask[y:bottom, x:right]
        target = image[y:bottom, x:right]
        own_steel = zone == 4 + foot
        own = (zone == 2 + foot) | own_steel
        # A steel line and its nodes cannot cover nearer material from the body or other foot.
        steel_visible = cv2.dilate(own_steel.astype('u1'), pad).astype(bool) & ((zone == 0) | own_steel)
        material_visible = cv2.dilate(own.astype('u1'), pad).astype(bool) & ((zone == 0) | own)
        line = target.copy()
        cv2.polylines(line, [runners[foot] - [x, y]], False, dark, 3, cv2.LINE_AA)
        cv2.polylines(line, [runners[foot] - [x, y]], False, color, 1, cv2.LINE_AA)
        target[steel_visible] = line[steel_visible]
        for j, point in enumerate(ends[foot] - [x, y]):
            u, v = point
            visible = material_visible if j < 3 else steel_visible
            if not (0 <= v < visible.shape[0] and 0 <= u < visible.shape[1]):
                continue
            if not visible[v, u]:
                hidden.append((tuple(ends[foot, j]), color))
                continue
            dots = target.copy()
            cv2.circle(dots, tuple(point), 4, dark, -1, cv2.LINE_AA)
            cv2.circle(dots, tuple(point), 2, color, -1, cv2.LINE_AA)
            target[material_visible] = dots[material_visible]
    for point, color in hidden:
        for start, stop in ((20, 135), (200, 315)):
            cv2.ellipse(image, point, (4, 4), 0, start, stop, dark, 2, cv2.LINE_AA)
            cv2.ellipse(image, point, (4, 4), 0, start, stop, color, 1, cv2.LINE_AA)
    return draw_source_clock(image, source_pts, time_base)
