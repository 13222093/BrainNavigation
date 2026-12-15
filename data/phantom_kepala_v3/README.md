# Head phantom v3: smooth MRHead + 13 realistic skin fiducial markers

This folder has everything for this version in one place: the image, the print files, the point files, pictures and the scripts.

All coordinates are in the DICOM patient frame (LPS, mm): +x = patient left, +y = posterior, +z = superior.

## Folders

| Folder | Contents |
|---|---|
| `dicom/` | **The image for NeuroNav.** 130 MR slices: MRHead with the 13 markers drawn in. Same geometry as `mrhead/dicom/MRHead_series`. Series description: "MRHead + 13 skin fiducial markers". |
| `print/` | **The files to print.** `head_print_markers_upper.stl` is the cap (cut below the nose). `head_print_markers_full.stl` is the full head (cut below the chin). Both have a 6 mm square base, base on z = 0, face pointing at a base edge, no rotation needed. |
| `scan_coords/` | The same objects in scan coordinates, for overlaying on the DICOM in 3D Slicer or NeuroNav. `head_base_markers_*_LPS.stl` includes the base; `head_markers_*.stl` is without it. |
| `points/` | Point files for NeuroNav (`load_points_csv`). See below. |
| `images/` | `views_upper.png`, `views_full.png` (both heads from four sides), `closeups.png` (every marker), `dicom_marker_slices.png` (six markers in the image). |
| `scripts/` | `make_head_markers.py` and the three helper scripts it needs. Run: `python make_head_markers.py --nrrd <MRHead.nrrd> --dicom <MRHead_series folder> --out <folder>`. |

## Cap or full head

|  | Cap (upper) | Full head |
|---|---|---|
| Print size | 241.8 × 241.8 × 170.9 mm | 241.8 × 241.8 × 225.9 mm |
| Solid volume (before infill) | 4,222 cm³ | 5,544 cm³ |
| Overhang steeper than 55° | 5.5 cm² | 9.8 cm² |
| Where the overhangs are | Under the nose and lips; a tiny bridge inside each marker hole | The same, plus under the chin and jaw, and the bottom edge of the neck |
| Supports | Not needed | Probably small ones under the chin and jaw; ask AMG |
| Face landmarks | 6 (`face_landmarks.csv`) | 7, with the chin (`face_landmarks_full.csv`) |

The markers are identical on both, so every marker file works with either print.

## Markers

The markers are copies of the **IZI Medical Multi-Modality Fiducial Marker (MM3002)**:
- 15.0 mm outer diameter
- 3.5 mm thick
- 2.0 mm centre hole
- 4.3 mm central axis hole

Sources: IZI Medical product page https://izi-medical.squarespace.com/products/multi-modality-fiducial-markers; FDA GUDID record https://accessgudid.nlm.nih.gov/devices/00815212020704.

My assumption: the 2.0 mm hole goes through a 1.0 mm top layer, and the 4.3 mm hole is below it.

Each marker's point is the skin at its centre, which is the floor of the centre hole.

| Set | Markers | Point file |
|---|---|---|
| Scalp ring (clinical layout) | M1–M7: both sides of the forehead, both temples, both sides of the back, back midline | `markers_ring.csv` |
| Top set (easy to reach) | U1–U5 on the crown | `markers_top.csv` |
| All | M1–M7 + U1–U5 | `markers.csv` |
| Target | TG on the upper left frontal area. Never used for registration: touch it afterwards to measure the error. | included in every file above |

`markers_detail.csv` also gives the hole entrance (centre of the top face) and the marker normal. Load it with `column="hole_entrance"` if the stylus tip is wider than 2 mm and can't reach the floor.

## Differences from a real marker

- **Print support wedge.** On sloped sites, a 45° wedge fills under the lower edge of the marker so it prints without supports. In the DICOM the wedge has scalp intensity.
- **Marker brightness.** In the DICOM the marker is drawn at intensity 300 (MRHead's maximum is 279) and the holes are dark.
- **Hole size in the image.** The 1 mm top layer is smaller than a voxel, so in the image the hole looks like the 4.3 mm one. Its centre is the same.

## Predicted registration error (RMS)

| Target | Ring (7) | Top (5) | All (12) | Face (6) |
|---|---|---|---|---|
| TG | 0.7 mm | 0.8 mm | 0.5 mm | 5.7 mm |
| Brain centre | 0.6 mm | 1.3 mm | 0.5 mm | 4.6 mm |
| Temporal (L) | 0.8 mm | 1.7 mm | 0.7 mm | 4.8 mm |
| Occipital | 0.8 mm | 1.7 mm | 0.7 mm | 7.5 mm |

I assumed FLE = 1.5 mm for the markers and 2.5 mm for the face landmarks. This is the registration part of the error only; stylus calibration, tracking and print errors add to it.

## Before the demo

1. Open the holes with a 2 mm drill bit if the stylus tip doesn't reach the floor.
2. Clamp the head to the table. Without a reference marker on the head, it must not move after registration starts.
3. Put the camera high, looking down, so the stylus LEDs stay visible at every marker.
4. When clicking points by hand in the image, click the hole centre where the ring meets the skin.

## Credit

MRHead is from 3D Slicer's sample data and was donated "to be used without any restrictions". Cite 3D Slicer (Fedorov et al. 2012).
