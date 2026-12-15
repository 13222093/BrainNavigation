"""SP3: the loader sorts slices, uses the real spacing, applies the rescale and points the axes at L, P, S."""

import numpy as np
import pytest

import dicom_loader as dl
from conftest import write_fake_series


def load(folder):
    return dl.load_series(dl.find_series(folder)[0])


def test_shuffled_files_sorted_and_real_spacing_used(tmp_path):
    write_fake_series(tmp_path / "s", n_slices=6, dz=2.5, spacing=(0.8, 0.6))
    v = load(tmp_path / "s")
    assert v.array.shape == (6, 4, 6)
    assert np.allclose(v.spacing, [0.6, 0.8, 2.5])              # column, row, slice (SliceThickness 99 ignored)
    # value = (k*100 + r*10 + c) * slope 2 - 100
    assert v.array[3, 2, 1] == (300 + 20 + 1) * 2 - 100
    assert np.allclose(v.to_world([0, 0, 0]), [-50, -40, 10])


def test_descending_positions_still_ascending(tmp_path):
    write_fake_series(tmp_path / "s", n_slices=5, dz=-3.0)
    v = load(tmp_path / "s")
    z = [v.to_world([0, 0, k])[2] for k in range(5)]
    assert np.all(np.diff(z) > 0)                               # +k points Superior after to_lps


def test_largest_series_first(tmp_path):
    write_fake_series(tmp_path / "a", n_slices=3, series_uid="1.1")
    write_fake_series(tmp_path / "b", n_slices=7, series_uid="1.2")
    series = dl.find_series(tmp_path)
    assert [len(s.files) for s in series] == [7, 3]


def test_coronal_acquisition_reoriented(tmp_path):
    # rows run Left (+x), columns run Inferior (-z): a coronal scan, slices step Posterior
    write_fake_series(tmp_path / "c", n_slices=4, iop=(1, 0, 0, 0, 0, -1))
    v = load(tmp_path / "c")
    d = v.affine[:3, :3] / v.spacing
    assert np.allclose(d, np.eye(3), atol=1e-6)                 # i = Left, j = Posterior, k = Superior


def test_world_positions_survive_reorientation(tmp_path):
    write_fake_series(tmp_path / "c", n_slices=4, iop=(1, 0, 0, 0, 0, -1))
    v = load(tmp_path / "c")
    # the brightest voxel is slice k=3, row 3, column 5 of the original files: its world position is
    # origin + 5 columns along +x (0.6 mm) + 3 rows along -z (0.8 mm) + 3 slices along the normal (2.5 mm)
    k, j, i = np.unravel_index(np.argmax(v.array), v.array.shape)
    normal = np.cross([1, 0, 0], [0, 0, -1])
    expected = np.array([-50.0, -40, 10]) + 5 * 0.6 * np.array([1, 0, 0]) + 3 * 0.8 * np.array([0, 0, -1]) + 3 * 2.5 * normal
    assert v.array.max() == (3 * 100 + 3 * 10 + 5) * 2 - 100
    assert np.allclose(v.to_world([i, j, k]), expected)


def test_empty_folder_raises(tmp_path):
    with pytest.raises(ValueError):
        dl.find_series(tmp_path)


def test_window_and_level():
    v = dl.Volume(np.r_[np.zeros(500), np.full(500, 100.0)].reshape(10, 10, 10).astype(np.float32), np.eye(4), "MR")
    assert 0 < dl.otsu(v.array) < 100
    c, w = dl.default_window(v)
    assert w > 0
