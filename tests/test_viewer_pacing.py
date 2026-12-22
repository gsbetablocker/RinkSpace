"""Test pacing without a GL context, desktop input, or wall-clock sleeps."""
from types import SimpleNamespace

import pytest

from rinkspace.viewer3d.pacing import FramePacer


class Loop:
    def __init__(self):
        self.t = 0.
        self.waits = []
        self.resumes = []
        self.pacer = FramePacer(lambda: self.t)

    def wait(self, seconds):
        self.waits.append(seconds)

    def draw(self, playing=False, visible=True):
        return self.pacer.ready(visible, playing, self.wait, self.resumes.append, self.wait)


@pytest.mark.parametrize('playing, interval', [(False, 0.2), (True, 1/60)])
def test_redraw_budget_includes_render_time_and_drops_backlog(playing, interval):
    loop = Loop()
    assert loop.draw(playing)
    loop.t += 0.004
    assert not loop.draw(playing)
    assert loop.waits == pytest.approx([interval - 0.004])
    loop.t = interval
    assert loop.draw(playing)
    loop.t += 1
    assert loop.draw(playing)
    assert not loop.draw(playing)
    assert loop.waits[-1] == pytest.approx(interval)


def test_input_interrupts_idle_without_swallowing_events_or_uncapping_drag():
    loop = Loop()
    callbacks = {}
    loop.pacer.attach(SimpleNamespace(push_handlers=callbacks.update))
    assert loop.draw()
    loop.t = 0.025
    assert not loop.draw()
    assert callbacks['on_mouse_press'](10, 20, 1, 0) is None
    assert loop.draw()
    loop.t += 0.001
    callbacks['on_mouse_drag'](11, 20, 1, 0, 1, 0)
    assert not loop.draw()
    loop.t = 0.35
    assert loop.draw()
    loop.t = 0.41
    assert not loop.draw()
    callbacks['on_key_press'](0, 0)
    assert loop.draw()


def test_hidden_window_never_draws_even_when_playing_and_resumes_only_once():
    loop = Loop()
    assert loop.draw(True)
    for i in range(1, 11):
        loop.t = i
        loop.pacer.activity()
        assert not loop.draw(True, False)
    assert loop.waits == [0.25] * 10
    assert not loop.resumes
    assert loop.draw(True)
    loop.t += 0.02
    assert loop.draw(True)
    assert loop.resumes == [10.]
