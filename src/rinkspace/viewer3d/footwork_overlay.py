"""Source-panel overlay. Lookup is stateless so reverse seeks clear immediately."""
from __future__ import annotations

from itertools import product
import json
from pathlib import Path

from rinkspace.analytics.footwork_terms import BASIC_STEPS, NAMES, subtitle_layer
from rinkspace.footwork_review.source import digest, file_hash
from rinkspace.footwork_review.track import lines


class FootworkOverlay:
    def __init__(self, track, catalog, variant, language="zh"):
        self.enabled = True
        self.language = language
        self.show_basic = False
        self.size = tuple(track["size"])
        self.parameter = track["parameter_sha256"]
        if (not self.parameter or variant.get("parameter_sha256") != self.parameter
                or type(track["version"]) is not int or track["version"] not in (1, 2)
                or tuple(track["time_base"]) != catalog.time_base
                or catalog.config.get("clock_domain") == "motion" or not catalog.source_video
                or catalog.config.get("camera_sha256", track["camera_sha256"]) != track["camera_sha256"]):
            raise ValueError("Footwork track requires the matching source-clock programme and variant")
        cues = track["cues"]
        first, last = track["source_pts_range"]
        native = [int(p) for p in catalog.pts if first <= p <= last]
        if (not native or native[0] != first or native[-1] != last or digest(native) != track["clock_hash"]
                or language not in ("zh", "en")):
            raise ValueError("Subtitle source clock or language mismatch")
        ticks = set(native)
        for i, cue in enumerate(cues):
            a, b = cue["start_pts"], cue["end_pts"]
            if ((cue["zh"], cue["en"]) != NAMES.get(cue["identity"]) or type(a) is not int
                    or type(b) is not int or a >= b or a not in ticks or (b not in ticks and b != last+1)
                    or (i and a < cues[i-1]["end_pts"])):
                raise ValueError("Invalid footwork label or time interval")
            layer = subtitle_layer(cue["identity"])
            if cue.get("layer", layer if track["version"] == 1 else None) != layer:
                raise ValueError("Invalid subtitle layer")
        self.all_count = len(cues)
        self.default_count = sum(c["identity"] not in BASIC_STEPS for c in cues)
        self.samples = {}
        w, h = self.size
        for row in track["rows"]:
            p, k = row["pts"], row["cue"]
            l, t, r, b = row["rect"]
            if (type(p) is not int or p not in ticks or p in self.samples or type(k) is not int or not 0 <= k < len(cues)
                    or not cues[k]["start_pts"] <= p < cues[k]["end_pts"]
                    or not (0 <= l < r <= w and 0 <= t < b <= h)):
                raise ValueError("Footwork sample outside its cue, clock or frame")
            self.samples[p] = (cues[k], row["rect"])

    @classmethod
    def load(cls, path, catalog, variant, language):
        track = json.loads(Path(path).read_bytes())
        overlay = cls(track, catalog, variant, language)
        if file_hash(catalog.source_video) != track["source_sha256"]:
            raise ValueError("Footwork track belongs to another source video")
        return overlay

    def controls(self, ui):
        _, self.enabled = ui.checkbox("随人步法字幕", self.enabled)
        if self.enabled:
            ui.same_line()
            _, english = ui.checkbox("English", self.language == "en")
            self.language = "en" if english else "zh"
            ui.same_line()
            title = "Show basic steps" if english else "显示基础换足/压步"
            _, self.show_basic = ui.checkbox(title, self.show_basic)

    def draw(self, ui, draw, pts, variant, size, x, y, scale):
        if (not self.enabled or self.parameter != variant.get("parameter_sha256")
                or size != self.size or pts not in self.samples):
            return
        cue, rect = self.samples[pts]
        if not self.show_basic and subtitle_layer(cue["identity"]) == "basic":
            return
        label = "\n".join(lines(cue[self.language]))
        tw, th = ui.calc_text_size(label)
        l, t, r, b = [v * scale for v in rect]
        # Keep text and its backing inside the pre-checked safe rectangle.
        if tw + 8 > r-l or th + 4 > b-t:
            return
        left, top = x+(l+r-tw)*.5, y+(t+b-th)*.5
        draw.add_rect_filled(left-4, top-2, left+tw+4, top+th+2,
                             ui.get_color_u32_rgba(.025, .045, .075, .87), 3.)
        draw.add_text(left, top, ui.get_color_u32_rgba(1., 1., 1., 1.), label)
        return label

    def check(self, catalog, variant, ui):
        """Measure both scripts with the player's actual font, without a GL window or a mesh."""
        import av
        with av.open(str(catalog.source_video)) as source:
            stream = source.streams.video[0]
            if self.size != (stream.width, stream.height):
                raise ValueError("Track size differs from source")

        context = ui.create_context()
        old = self.language, self.show_basic, self.enabled
        self.enabled = True
        try:
            io = ui.get_io()
            io.ini_file_name = None
            io.display_size = (1280., 720.)
            glyphs = io.fonts.get_glyph_ranges_chinese_full()
            font = io.fonts.add_font_from_file_ttf('C:/Windows/Fonts/msyh.ttc', 18, glyph_ranges=glyphs)
            io.fonts.get_tex_data_as_alpha8()
            for self.language, self.show_basic in product(("zh", "en"), (False, True)):
                for width in (480, 630):
                    for first in range(0, len(catalog.pts), 128):
                        ui.new_frame()
                        ui.set_next_window_position(0, 0)
                        ui.set_next_window_size(1200, 700)
                        with ui.font(font):
                            ui.begin("Subtitle check")
                            draw = ui.get_window_draw_list()
                            for value in catalog.pts[first:first+128]:
                                p = int(value)
                                label = self.draw(ui, draw, p, variant, self.size, 0, 0, width/self.size[0])
                                expected = None
                                if p in self.samples and (self.show_basic or
                                        self.samples[p][0]["identity"] not in BASIC_STEPS):
                                    expected = "\n".join(lines(self.samples[p][0][self.language]))
                                if label != expected:
                                    raise ValueError(f"Subtitle layout failure at {p}")
                            ui.end()
                        ui.render()
        finally:
            self.language, self.show_basic, self.enabled = old
            ui.destroy_context(context)
        return dict(samples=len(self.samples), clock=len(catalog.pts), languages=["zh", "en"], widths=[480, 630],
                    default_cues=self.default_count, all_cues=self.all_count, show_basic=[False, True])
