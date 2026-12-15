"""3D view, plain-VTK branch: the scan's surface (and optional volume rendering), the stylus tip
as a red sphere, the registration points, and the point selected in the registration table.

VTK builds a picture in a fixed chain, written out step by step below:
    data (vtkImageData / vtkPolyData) -> mapper (turns data into graphics) -> actor (position,
    colour) -> renderer (camera, light) -> render window (the widget on screen).

The volume array is in voxel axes; its 4x4 affine puts it in patient space. The image data
carries the voxel spacing; the rotation + origin part of the affine goes on each actor as its
"user matrix", so everything is drawn in patient (world) millimetres.

build_scene() makes the image and the surface ONCE per scan; both 3D views (Penampil and
Registrasi) then show the same objects.

Right-click on the surface: emits the world point (used to move the mouse stylus or to add
a registration point). A right-click on the background still zooms, as usual.
"""

from __future__ import annotations

import numpy as np
from PyQt5.QtCore import pyqtSignal
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
from vtkmodules.util.numpy_support import numpy_to_vtk
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkImageData, vtkPiecewiseFunction, vtkPolyData
from vtkmodules.vtkCommonMath import vtkMatrix4x4
from vtkmodules.vtkFiltersCore import vtkFlyingEdges3D, vtkPolyDataConnectivityFilter
from vtkmodules.vtkFiltersGeneral import vtkVertexGlyphFilter
from vtkmodules.vtkFiltersSources import vtkSphereSource
from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTrackballCamera
from vtkmodules.vtkInteractionWidgets import vtkOrientationMarkerWidget
from vtkmodules.vtkRenderingAnnotation import vtkAxesActor
from vtkmodules.vtkRenderingCore import (vtkActor, vtkCellPicker, vtkColorTransferFunction, vtkPolyDataMapper,
                                         vtkRenderer, vtkVolume, vtkVolumeProperty)
from vtkmodules.vtkRenderingVolumeOpenGL2 import vtkSmartVolumeMapper
import vtkmodules.vtkRenderingFreeType  # noqa: F401  (text of the axes labels)
import vtkmodules.vtkRenderingOpenGL2  # noqa: F401  (the OpenGL drawing back end)

from appconfig import (MEASURED_COLOR, POINT_COLOR, SELECTED_COLOR, STYLUS_COLOR, STYLUS_LOST_COLOR,
                       SURFACE_COLOR)

ENGINE = "VTK"


def build_scene(vol, level: float):
    """The scan as vtkImageData, and its surface at `level` (largest connected piece only)."""
    image = vtkImageData()
    image.SetDimensions(*vol.dims)
    image.SetSpacing(*vol.spacing)
    image.GetPointData().SetScalars(numpy_to_vtk(np.ascontiguousarray(vol.array.ravel(), np.float32), deep=True))
    surface = vtkFlyingEdges3D()                         # marching-cubes style isosurface, multi-threaded
    surface.SetInputData(image)
    surface.SetValue(0, level)
    surface.ComputeNormalsOn()                           # smooth shading
    largest = vtkPolyDataConnectivityFilter()            # keep the biggest piece (head / phantom)
    largest.SetInputConnection(surface.GetOutputPort())
    largest.SetExtractionModeToLargestRegion()
    largest.Update()
    return image, largest.GetOutput()


def matrix(m) -> vtkMatrix4x4:
    out = vtkMatrix4x4()
    for r in range(4):
        for c in range(4):
            out.SetElement(r, c, float(m[r][c]))
    return out


def points_actor(points, color, size) -> vtkActor:
    """Points drawn as round dots `size` pixels wide."""
    pts = vtkPoints()
    for p in points:
        pts.InsertNextPoint(*p)
    data = vtkPolyData()
    data.SetPoints(pts)
    dots = vtkVertexGlyphFilter()                        # one drawable vertex per point
    dots.SetInputData(data)
    mapper = vtkPolyDataMapper()
    mapper.SetInputConnection(dots.GetOutputPort())
    actor = vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(*color)
    actor.GetProperty().SetPointSize(size)
    actor.GetProperty().SetRenderPointsAsSpheres(True)
    actor.PickableOff()                                  # clicks go to the surface only
    return actor


class View3D(QVTKRenderWindowInteractor):
    picked = pyqtSignal(object)            # world point (3,) under a right-click on the surface

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.renderer = vtkRenderer()
        self.renderer.SetBackground(0.12, 0.12, 0.16)
        self.renderer.SetBackground2(0.16, 0.16, 0.22)
        self.renderer.GradientBackgroundOn()
        self.render_window = self.GetRenderWindow()
        self.render_window.AddRenderer(self.renderer)
        self.iren = self.render_window.GetInteractor()
        self.iren.SetInteractorStyle(vtkInteractorStyleTrackballCamera())   # left-drag turns, wheel zooms

        self.stylus_source = vtkSphereSource()           # the red stylus sphere, 2 mm radius
        self.stylus_source.SetRadius(2.0)
        self.stylus_source.SetPhiResolution(24)
        self.stylus_source.SetThetaResolution(24)
        mapper = vtkPolyDataMapper()
        mapper.SetInputConnection(self.stylus_source.GetOutputPort())
        self.stylus = vtkActor()
        self.stylus.SetMapper(mapper)
        self.stylus.GetProperty().SetColor(*STYLUS_COLOR)
        self.stylus.PickableOff()
        self.renderer.AddActor(self.stylus)

        self.surface = self.volume_actor = self.selected_actor = None
        self.markers = []
        self.show_volume = True
        self.last_drawn = None              # (position, ok) of the last render, to skip repeats
        self.picker = vtkCellPicker()
        self.picker.PickFromListOn()                         # only the surface can be picked
        self._tag = self.iren.AddObserver("RightButtonPressEvent", self._on_right_click, 1.0)
        self.Initialize()

        axes = vtkAxesActor()                                # small L/P/S axes in the corner
        axes.SetXAxisLabelText("L")
        axes.SetYAxisLabelText("P")
        axes.SetZAxisLabelText("S")
        self.axes = vtkOrientationMarkerWidget()
        self.axes.SetOrientationMarker(axes)
        self.axes.SetInteractor(self.iren)
        self.axes.SetViewport(0.0, 0.0, 0.16, 0.22)
        self.axes.SetEnabled(1)
        self.axes.InteractiveOff()

    def render(self) -> None:
        self.render_window.Render()

    def set_volume(self, vol, level: float, scene) -> None:
        """scene = build_scene(vol, level), shared by both views."""
        image, surface = scene
        self.clear_actors()
        user = np.eye(4)
        user[:3, :3] = vol.affine[:3, :3] / vol.spacing      # rotation only (spacing is on the image)
        user[:3, 3] = vol.affine[:3, 3]

        mapper = vtkPolyDataMapper()
        mapper.SetInputData(surface)
        mapper.ScalarVisibilityOff()                         # one colour, not coloured by voxel value
        self.surface = vtkActor()
        self.surface.SetMapper(mapper)
        self.surface.SetUserMatrix(matrix(user))
        p = self.surface.GetProperty()
        p.SetColor(*SURFACE_COLOR)
        p.SetOpacity(0.55)
        p.SetAmbient(0.15)
        p.SetDiffuse(0.8)
        p.SetSpecular(0.2)
        self.renderer.AddActor(self.surface)

        # faint, lit volume (same settings as 3.5): colour dark brown -> tan -> cream, opacity from 0 at
        # the surface level to 0.10 at the brightest voxels, so the surface, divots and stylus stay visible
        sample = vol.array.ravel()[:: max(1, vol.array.size // 500_000)]     # ~500k voxels is enough
        top = max(float(np.percentile(sample, 99.8)), level + 1e-3)           # ignore a few very bright voxels
        colors = vtkColorTransferFunction()
        colors.AddRGBPoint(level, 0.45, 0.18, 0.12)
        colors.AddRGBPoint((level + top) / 2, 0.85, 0.65, 0.45)
        colors.AddRGBPoint(top, 1.0, 0.97, 0.9)
        opacity = vtkPiecewiseFunction()
        for fraction, alpha in ((0.0, 0.0), (1 / 3, 0.03), (2 / 3, 0.06), (1.0, 0.10)):
            opacity.AddPoint(level + fraction * (top - level), alpha)
        prop = vtkVolumeProperty()
        prop.SetColor(colors)
        prop.SetScalarOpacity(opacity)
        prop.SetInterpolationTypeToLinear()
        prop.ShadeOn()
        prop.SetAmbient(0.2)
        prop.SetDiffuse(0.8)
        prop.SetSpecular(0.3)
        vmapper = vtkSmartVolumeMapper()                     # GPU ray casting when available
        vmapper.SetInputData(image)
        self.volume_actor = vtkVolume()
        self.volume_actor.SetMapper(vmapper)
        self.volume_actor.SetProperty(prop)
        self.volume_actor.SetUserMatrix(matrix(user))
        self.volume_actor.SetVisibility(self.show_volume)
        self.renderer.AddVolume(self.volume_actor)

        self.picker.InitializePickList()
        self.picker.AddPickList(self.surface)
        self.stylus.SetPosition(*vol.center())
        self.last_drawn = None
        c = vol.center()                    # look from the front (anterior = -y), superior up, as in 3.5
        cam = self.renderer.GetActiveCamera()
        cam.SetFocalPoint(*c)
        cam.SetPosition(c[0], c[1] - 500.0, c[2])
        cam.SetViewUp(0, 0, 1)
        self.renderer.ResetCamera()
        self.update()                       # Qt repaints it when visible; a hidden view is not drawn now

    def clear_actors(self) -> None:
        for a in (self.surface, *self.markers):
            if a is not None:
                self.renderer.RemoveActor(a)
        if self.volume_actor is not None:
            self.renderer.RemoveVolume(self.volume_actor)
        self.surface = self.volume_actor = None
        self.markers = []

    def set_volume_visible(self, on: bool) -> None:
        self.show_volume = on
        if self.volume_actor is not None:
            self.volume_actor.SetVisibility(on)
            self.render()

    def set_surface_visible(self, on: bool) -> None:
        if self.surface is not None:
            self.surface.SetVisibility(on)
            self.render()

    def set_stylus(self, world, ok: bool) -> bool:
        """Move the red sphere. Skips the render when nothing visible changed (< 0.05 mm)."""
        last = self.last_drawn
        if last is not None and last[1] == ok and np.linalg.norm(np.subtract(world, last[0])) < 0.05:
            return False
        self.stylus.SetPosition(*world)
        self.stylus.GetProperty().SetColor(*(STYLUS_COLOR if ok else STYLUS_LOST_COLOR))
        self.render()
        self.last_drawn = (np.array(world, float), ok)
        return True

    def set_points(self, image_points, measured_points) -> None:
        """Registration points (blue) and, after registration, where the stylus measured them (green)."""
        for a in self.markers:
            self.renderer.RemoveActor(a)
        self.markers = []
        for pts, color, size in ((image_points, POINT_COLOR, 14), (measured_points, MEASURED_COLOR, 9)):
            if len(pts):
                self.markers.append(points_actor(pts, color, size))
                self.renderer.AddActor(self.markers[-1])
        self.render()

    def set_selected(self, world) -> None:
        """Highlight the point selected in the registration table (yellow, bigger); None hides it."""
        if self.selected_actor is not None:
            self.renderer.RemoveActor(self.selected_actor)
            self.selected_actor = None
        if world is not None:
            self.selected_actor = points_actor([world], SELECTED_COLOR, 24)
            self.renderer.AddActor(self.selected_actor)
        self.render()

    def _on_right_click(self, _obj, _event) -> None:
        x, y = self.iren.GetEventPosition()
        if self.surface is None or not self.picker.Pick(x, y, 0, self.renderer) or self.picker.GetCellId() < 0:
            return                                           # missed the surface: normal zoom
        self.iren.GetCommand(self._tag).SetAbortFlag(1)      # hit: no zoom this time
        self.picked.emit(np.array(self.picker.GetPickPosition()))

    def close(self) -> bool:
        self.axes.SetEnabled(0)
        self.Finalize()                                      # release the OpenGL context
        return super().close()
