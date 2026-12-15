# balok_uji: synthetic CT DICOM

Made from `../balok_uji.stl` (left unchanged) with `stl_to_dicom.py`.

## Coordinates
**DICOM patient coordinates = the STL's own coordinates, in mm, unchanged** (STL +x -> L, +y -> P, +z -> S/up).
Nothing is re-centred. A divot at (15, 15, 7.5) in the STL is at (15, 15, 7.5) in NeuroNav.
The block spans x 0-120, y 0-80, z 0-40. Its origin is the chamfered bottom corner.

## The DICOM (`dicom/`)
- 100 axial slices, 260 x 180 pixels, 0.5 mm isotropic voxels. 5 mm of air around the block.
- Plastic = +150 HU, air = -1000 HU. Surface voxels get in-between values according to how much of the voxel is inside the mesh (2x2x2 sub-samples).
  The inside test is exact: the mesh is cut at each sub-sample height and the cross-sections are rasterised.

## Divots (`divots.csv`, `map.png`)
Detected automatically from the STL: 9 cones (90 degrees, 2.5 mm deep), 3 on each level.
| Level (top face) | Divots |
|---|---|
| z = 10 (x 0-40) | D1 (15,15), D2 (15,65), D3 (35,40) |
| z = 25 (x 40-80) | D4 (55,15), D5 (55,65), D6 (70,40) |
| z = 40 (x 80-120) | D7 (90,15), D8 (90,65), D9 (105,40) |

`apex_*` is the cone tip (ground truth). `tip_center_*` is where the centre of a 0.5 mm-radius ball tip sits
(0.71 mm above the apex). Use the column that matches how your friend's software defines the stylus tip.

Suggested split: register on the four corners **D1, D2, D7, D8** (+ D6 if you want five), and use the rest as TRE targets.
Simulated with 1 mm fiducial error, that gives about 0.6 mm TRE RMS at the targets. With only 4-5 targets this block
can't reach the 10 points of spec #1 alone. Combine it with the block/stairs phantoms or repeat the measurement.
The block has no separate pivot cup. Any divot works for pivoting, but a deeper, narrower cup holds the tip better.

## Checks done
- Solid volume in the DICOM = 239.7 cm3 = STL volume (239.7 cm3).
- 99.99% agreement with an independent ray-casting inside test on 20,000 random points. The rest are within 0.07 mm of the surface.
- All 9 divots are present: plastic under each apex, air above it.
- Read back with SimpleITK/GDCM: size 260 x 180 x 100, spacing 0.5 mm, origin (-4.75, -4.75, -4.75) = centre of the first voxel, identity orientation.

## Re-use for other STLs
`python stl_to_dicom.py model.stl OUTDIR [--voxel 0.5] [--name NAME] [--tip-radius 0.5]`
Needs numpy, trimesh, shapely, pydicom. The STL must be watertight (closed).
