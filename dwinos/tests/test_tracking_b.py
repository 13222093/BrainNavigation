"""tracking_b (the tracking team's program) through stylus.py: their simulation runs, gives
TRACKING samples about 600 mm from the camera, and nothing is written into their folder."""

import hashlib
import time

import pytest

import stylus

FOLDER = stylus.find_tracking_b()
needs = pytest.mark.skipif(FOLDER is None, reason="tracking_b not next to this folder")


def snapshot(folder):
    return {p.relative_to(folder): hashlib.md5(p.read_bytes()).hexdigest() for p in folder.rglob("*") if p.is_file()}


@needs
def test_their_simulation_through_dwinos_leaves_their_folder_untouched():
    pytest.importorskip("cv2")
    before = snapshot(FOLDER)
    st = stylus.Stylus()
    st.start("tracker_sim")
    try:
        deadline = time.time() + 20
        good = []
        while time.time() < deadline and len(good) < 30:
            smp = st.read()
            if smp.valid and smp.new:
                good.append(smp)
            time.sleep(1 / 60)
        assert len(good) >= 30, f"no tracked samples: {st.state} {st.message}"
        assert all(500 < smp.raw[2] < 700 for smp in good)
        assert st.has_pivot() and st.info()["mode"] == "simulasi"
    finally:
        st.stop()
    assert snapshot(FOLDER) == before


def test_mouse_source():
    st = stylus.Stylus()
    st.start("mouse")
    assert not st.read().valid
    st.set_mouse([1, 2, 3])
    smp = st.read()
    assert smp.valid and smp.new and list(smp.raw) == [1, 2, 3]
