"""Shared test helpers. Tests run from this folder: the program files are one level up."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def write_fake_series(folder: Path, n_slices=5, rows=4, cols=6, spacing=(0.8, 0.6), dz=2.5,
                      origin=(-50.0, -40.0, 10.0), iop=(1, 0, 0, 0, 1, 0), slope=2.0, intercept=-100.0,
                      series_uid="1.2.3.4", description="fake", shuffle=True, rng_seed=0):
    """Write a tiny single-frame DICOM series. Pixel value of slice k, row r, col c = k*100 + r*10 + c."""
    import pydicom
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    folder.mkdir(parents=True, exist_ok=True)
    iop = np.asarray(iop, float)
    normal = np.cross(iop[:3], iop[3:])
    order = np.arange(n_slices)
    if shuffle:
        np.random.default_rng(rng_seed).shuffle(order)
    paths = []
    for file_no, k in enumerate(order):
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        path = folder / f"file_{file_no:03d}.dcm"
        ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
        ds.SOPClassUID = meta.MediaStorageSOPClassUID
        ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
        ds.Modality = "CT"
        ds.SeriesInstanceUID = series_uid
        ds.SeriesDescription = description
        ds.InstanceNumber = int(k) + 1
        ds.Rows, ds.Columns = rows, cols
        ds.PixelSpacing = [spacing[0], spacing[1]]
        ds.SliceThickness = 99.0          # deliberately wrong: loader must not use it
        ds.ImageOrientationPatient = [float(v) for v in iop]
        ds.ImagePositionPatient = [float(v) for v in (np.asarray(origin) + normal * dz * k)]
        ds.RescaleSlope, ds.RescaleIntercept = slope, intercept
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 1
        r, c = np.mgrid[0:rows, 0:cols]
        ds.PixelData = (k * 100 + r * 10 + c).astype(np.int16).tobytes()
        if int(pydicom.__version__.split(".")[0]) < 3:
            ds.is_little_endian, ds.is_implicit_VR = True, False
            ds.save_as(str(path), write_like_original=False)
        else:
            ds.save_as(str(path), enforce_file_format=True)
        paths.append(path)
    (folder / "notes.txt").write_text("not a dicom file")
    return paths
