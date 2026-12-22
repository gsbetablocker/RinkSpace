"""Opt-in native playback measurement. Only operates on this player's window."""
from __future__ import annotations

import ctypes
import json
import os
import time


class PlaybackBenchmark:
    def __init__(self, folder):
        self.folder = folder
        self.stage = 'start'
        self.results = {}
        self.pid = os.getpid()
        (folder / 'pid.txt').write_text(str(self.pid), encoding='ascii')

    def _transition(self, name, now):
        self.stage = name
        self.since = now

    def _begin(self, player, name, now):
        self._transition(name, now)
        self.first = player.frame
        self.frames = player.window.frames
        self.start_ns = time.time_ns()
        self.cpu = time.process_time()

    def _end(self, player, now):
        seconds = now - self.since
        cpu = time.process_time() - self.cpu
        draws = player.window.frames - self.frames
        self.results[self.stage] = dict(
            start_ns=self.start_ns, end_ns=time.time_ns(), seconds=seconds,
            first=self.first, last=player.frame, draws=draws, fps=draws / seconds,
            process_cpu_s=cpu, cpu_percent=100 * cpu / seconds / (os.cpu_count() or 1),
            visible=player.window.visible, playing=player.run_animations,
        )
        print(self.stage, json.dumps(self.results[self.stage]), flush=True)

    def poll(self, player):
        now = time.perf_counter()
        native = player.window._window
        if self.stage == 'start':
            self._transition('warmup', now)
            return
        elapsed = now - self.since
        if elapsed > 15:
            raise RuntimeError(f'Viewer benchmark stuck at {self.stage}')
        if self.stage == 'warmup' and elapsed >= 1.2:
            player.set_speed(1.0)
            player.toggle_animation(True)
            self._transition('starting', now)
        elif self.stage == 'starting' and elapsed >= 1:
            self._begin(player, 'play', now)
        elif self.stage == 'play' and elapsed >= 6:
            self._end(player, now)
            player.toggle_animation(False)
            self._transition('settling', now)
        elif self.stage == 'settling' and elapsed >= 1.2:
            self._begin(player, 'pause', now)
        elif self.stage == 'pause' and elapsed >= 6:
            self._end(player, now)
            player.toggle_animation(True)
            self._transition('restarting', now)
        elif self.stage == 'restarting' and elapsed >= 0.7:
            native.minimize()
            self._transition('hiding', now)
        elif self.stage == 'hiding' and not player.window.visible and elapsed >= 1:
            if os.name == 'nt' and not ctypes.windll.user32.IsIconic(ctypes.c_void_p(native._hwnd)):
                raise RuntimeError('Native window did not minimize')
            self._begin(player, 'minimized', now)
        elif self.stage == 'minimized' and elapsed >= 6:
            self._end(player, now)
            if os.name == 'nt':
                ctypes.windll.user32.ShowWindow(ctypes.c_void_p(native._hwnd), 4)  # SW_SHOWNOACTIVATE
            else:
                native.set_visible(True)
            self._transition('restoring', now)
        elif self.stage == 'restoring' and player.window.visible:
            self._begin(player, 'restored', now)
        elif self.stage == 'restored' and elapsed >= 1.5:
            self._end(player, now)
            report = dict(pid=self.pid, logical_cpus=os.cpu_count(), clock=player.catalog.config.get('clock_domain'),
                          parameter=player.variant.get('parameter_sha256'), window=list(player.window_size),
                          cache=str(player.sequence.path), stages=self.results)
            (self.folder / 'timings.json').write_text(json.dumps(report, indent=2), encoding='utf8')
            player.close()
