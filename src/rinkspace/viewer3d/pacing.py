"""Schedule interactive redraws independently of the recorded exposure clock."""
from __future__ import annotations

import math
import sys
import time


def wait_for_input(timeout):
    """Wake for input without dispatching it outside the window's event pump."""
    if sys.platform == 'win32':
        import ctypes
        # Pyglet's manual loop must dispatch WM_PAINT itself, including on restore.
        # The platform event loop's step() would dequeue messages without the
        # manual dispatch guard and can keep requeuing paint events indefinitely.
        qs_allinput, mwmo_inputavailable = 0x04FF, 0x0004
        result = ctypes.windll.user32.MsgWaitForMultipleObjectsEx(
            0, None, math.ceil(timeout * 1000), qs_allinput, mwmo_inputavailable)
        if result != -1:
            return
    time.sleep(min(timeout, 1 / 60))


class FramePacer:
    active_interval = 1.0 / 60
    idle_interval = 1.0 / 5
    input_grace = 0.35

    def __init__(self, clock=time.perf_counter):
        self.clock = clock
        self.last_draw = float('-inf')
        self.active_until = float('-inf')
        self.hidden = False

    def activity(self, *args):
        # A pyglet event handler must not consume the original input event.
        self.active_until = self.clock() + self.input_grace

    def attach(self, native):
        events = ('on_mouse_motion', 'on_mouse_drag', 'on_mouse_press', 'on_mouse_release',
                  'on_mouse_scroll', 'on_key_press', 'on_key_release', 'on_text',
                  'on_resize', 'on_show', 'on_file_drop')
        native.push_handlers(**{event: self.activity for event in events})

    def ready(self, visible, playing, wait_events, resume, sleep=time.sleep):
        """Wait at most once per poll. The caller pumps input before checking again."""
        if not visible:
            self.hidden = True
            wait_events(0.25)
            return False
        now = self.clock()
        if self.hidden:
            self.hidden = False
            resume(now)
            self.active_until = now + self.input_grace
        active = playing or now < self.active_until
        interval = self.active_interval if active else self.idle_interval
        remaining = self.last_draw + interval - now
        if remaining > 0:
            # Interrupt long idle waits for input. Short waits use the sleep
            # timer so a flood of input cannot turn the frame cap into a spin.
            if not active and remaining > 0.002:
                wait_events(remaining)
            else:
                sleep(remaining)
            return False
        # A slow draw never accrues a backlog of extra draws.
        self.last_draw = now
        return True
