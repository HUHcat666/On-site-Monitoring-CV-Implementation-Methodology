import threading
import time

import pytest

from sitecv.stream import Camera, Grabber, InferenceLoop, LatestFrameSlot, Module, admit, estimate_load


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class FakeSource:
    """A camera stream: `frames` frames (None = endless), each grab() moves the clock by dt."""

    def __init__(self, clock, dt, frames=None, retrieve_ok=True):
        self.clock, self.dt, self.frames, self.retrieve_ok = clock, dt, frames, retrieve_ok
        self.grabs = self.retrieves = 0
        self.released = False

    def grab(self):
        if self.frames is not None and self.grabs >= self.frames:
            return False
        self.grabs += 1
        if self.clock is not None:
            self.clock.t += self.dt
        return True

    def retrieve(self):
        self.retrieves += 1
        return self.retrieve_ok, f"frame-{self.grabs}"

    def release(self):
        self.released = True


# ---------------------------------------------------------------- slot

def test_slot_keeps_only_the_newest_frame():
    slot = LatestFrameSlot()
    assert slot.take() is None
    for name in "abc":
        slot.put(name, 0.0)
    assert slot.peek().frame == "c"
    item = slot.take()
    assert (item.seq, item.frame) == (3, "c")
    assert slot.take() is None
    assert (slot.put_count, slot.overwritten) == (3, 2)


def test_slot_under_concurrent_producer():
    slot = LatestFrameSlot()
    done = threading.Event()

    def produce():
        for i in range(2000):
            slot.put(i, float(i))
        done.set()

    seen = []
    worker = threading.Thread(target=produce)
    worker.start()
    while not done.is_set() or slot.peek() is not None:
        item = slot.take()
        if item is not None:
            seen.append(item.seq)
    worker.join()
    assert seen == sorted(set(seen)) and seen[-1] == 2000
    assert slot.put_count == 2000


# ---------------------------------------------------------------- grabber

def test_grabber_keeps_target_fps_and_decodes_only_kept_frames():
    clock, slot = Clock(), LatestFrameSlot()
    source = FakeSource(clock, dt=0.125)  # an 8 fps stream
    g = Grabber("cam", lambda: source, slot, fps=2.0, clock=clock, sleep=lambda s: None, max_reads=40)
    g.run()  # synchronous for the test
    assert (g.reads, g.kept) == (40, 10)
    assert source.retrieves == 10  # skipped frames were never decoded
    assert slot.put_count == 10 and source.released


def test_grabber_reopens_a_dropped_stream():
    clock, slot, opened, pauses = Clock(), LatestFrameSlot(), [], []

    def open_source():
        opened.append(FakeSource(clock, dt=1.0, frames=5))
        return opened[-1]

    g = Grabber("cam", open_source, slot, fps=1.0, reopen_after_s=2.0, clock=clock, sleep=pauses.append, max_reads=12)
    g.run()
    assert len(opened) == 2 and g.reopens == 1 and pauses == [2.0]
    assert all(s.released for s in opened)
    assert g.kept == 10


def test_grabber_reopens_when_decoding_fails():
    clock = Clock()
    g = Grabber("cam", lambda: FakeSource(clock, dt=1.0, retrieve_ok=False), LatestFrameSlot(), fps=1.0,
                clock=clock, sleep=lambda s: None, max_reads=3)
    g.run()
    assert g.kept == 0 and g.reopens == 2


def test_grabber_thread_stops_on_request():
    slot = LatestFrameSlot()

    class Endless(FakeSource):
        def grab(self):
            time.sleep(0.001)
            return True

    g = Grabber("cam", lambda: Endless(None, 0), slot, fps=1000.0)
    g.start()
    time.sleep(0.05)
    g.stop()
    g.join(timeout=2)
    assert not g.is_alive() and g.kept > 0


# ---------------------------------------------------------------- inference loop

def _module(name, clock, cost, calls, primary=True):
    def infer(frame):
        clock.t += cost[name]
        calls.append((name, frame))
        return f"{name}:{frame}"
    return Module(name, infer, primary)


def test_loop_takes_newest_frame_and_skips_idle_cameras():
    clock, calls, results = Clock(), [], []
    cost = {"ppe": 0.01}
    a = Camera("a", LatestFrameSlot(), [_module("ppe", clock, cost, calls)])
    b = Camera("b", LatestFrameSlot(), [_module("ppe", clock, cost, calls)])
    loop = InferenceLoop([a, b], lambda cam, mod, item, res: results.append((cam, item.seq, res)), clock=clock)
    for i in range(3):
        a.slot.put(i, 0.0)
    assert loop.step() == 1
    assert results == [("a", 3, "ppe:2")]
    assert loop.step() == 0


def test_loop_degrades_secondary_modules_under_overload_and_recovers():
    clock, calls = Clock(), []
    cost = {"ppe": 0.4, "fire": 0.4}
    cam = Camera("a", LatestFrameSlot(), [_module("ppe", clock, cost, calls),
                                          _module("fire", clock, cost, calls, primary=False)])
    loop = InferenceLoop([cam], lambda *a: None, busy_threshold=0.75, busy_streak=3, window_s=1.0,
                         degrade_every=3, clock=clock)

    def run(steps):
        before = len(calls)
        for i in range(steps):
            cam.slot.put(i, clock.t)
            loop.step()
        return [name for name, _ in calls[before:]]

    assert run(6).count("fire") == 6 and loop.degraded  # three busy windows in a row
    names = run(6)
    assert names.count("ppe") == 6 and names.count("fire") == 2  # primary never slows down
    assert loop.skipped_secondary == 4
    cost.update(ppe=0.01, fire=0.01)
    clock.t += 2.0  # a quiet window
    run(1)
    assert not loop.degraded and loop.last_utilisation < 0.75


def test_loop_run_until_stopped():
    calls = []
    cam = Camera("a", LatestFrameSlot(), [Module("ppe", lambda f: calls.append(f))])
    loop = InferenceLoop([cam], lambda *a: None)
    stop = threading.Event()
    worker = threading.Thread(target=loop.run, args=(stop,))
    worker.start()
    cam.slot.put("x", 0.0)
    deadline = time.monotonic() + 2
    while not calls and time.monotonic() < deadline:
        time.sleep(0.005)
    stop.set()
    worker.join(timeout=2)
    assert calls == ["x"] and not worker.is_alive()


# ---------------------------------------------------------------- capacity planning

def test_estimate_load_matches_the_worked_example():
    assert estimate_load([(2, [13])] * 16) == pytest.approx(0.416)
    assert estimate_load([(2, [13, 7])]) == pytest.approx(0.04)


@pytest.mark.parametrize("current,added,verdict", [(0.40, 0.10, "ok"), (0.50, 0.15, "warn"),
                                                   (0.60, 0.0, "warn"), (0.50, 0.25, "reject")])
def test_admission_control(current, added, verdict):
    assert admit(current, added) == verdict
