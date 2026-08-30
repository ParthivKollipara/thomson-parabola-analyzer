"""
gui.image_viewer
=================
The central scientific image viewer.

Built on pyqtgraph for free zoom/pan, an ImageItem for the (large, often
16-bit) detector image, and a custom ViewBox subclass (`InteractiveViewBox`)
that implements the *explicit interaction modes* required by the project
spec:

    PAN        -- default pyqtgraph drag-to-pan / wheel-to-zoom
    ZERO_ROI   -- left-drag draws a rectangle (stays visible, resizable,
                  draggable via corner handles); never pans while active
    POINT      -- click reports a single pixel coordinate
    LINE       -- click-drag measures a distance (px and physical units)
    ANGLE      -- three clicks (A, vertex B, C) measure the angle ABC

Modes never conflict: `InteractiveViewBox.mouseDragEvent` and
`mouseClickEvent` branch on `self.mode` and only fall through to the
default pyqtgraph pan/zoom behavior when `mode == "pan"`.

This module is purely presentational -- it draws whatever arrays/curves it
is given (`set_image`, `set_zero_marker`, `set_ridge_points`,
`set_fit_curve`, `set_species_curves`) and reports user interaction back
through Qt signals. It does not import anything from `core` other than
type hints in docstrings, so it stays swappable/testable independent of
the physics.
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

pg.setConfigOptions(imageAxisOrder="row-major", antialias=True)

MODE_PAN = "pan"
MODE_ZERO_ROI = "zero_roi"
MODE_CROP_ROI = "crop_roi"
MODE_POINT = "point"
MODE_LINE = "line"
MODE_ANGLE = "angle"

_ACCENT = "#3ad6d9"
_ZERO_ROI_COLOR = "#3ad6d9"
_CROP_ROI_COLOR = "#d8ab4c"
_MEASURE_COLOR = "#e0e6ee"


class InteractiveViewBox(pg.ViewBox):
    """ViewBox with explicit, mutually exclusive interaction modes."""

    roiChanged = QtCore.Signal(float, float, float, float, str)   # x1,y1,x2,y2, roi_kind
    roiFinished = QtCore.Signal(float, float, float, float, str)
    pointPicked = QtCore.Signal(float, float)
    lineMeasured = QtCore.Signal(float, float, float, float)      # x1,y1,x2,y2
    angleMeasured = QtCore.Signal(float, float, float, float, float, float, float)  # Ax,Ay,Bx,By,Cx,Cy,angle_deg
    mouseMovedView = QtCore.Signal(float, float)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mode = MODE_PAN
        self._active_roi = None
        self._roi_start = None
        self._line_item = None
        self._line_start = None
        self._angle_points = []
        self._angle_items = []
        self.setMouseEnabled(x=True, y=True)

    # -- mode management --------------------------------------------------
    def set_mode(self, mode: str):
        self.mode = mode
        self._clear_angle_progress()
        pan = mode == MODE_PAN
        self.setMouseEnabled(x=pan, y=pan)

    def _roi_color(self, kind):
        return _ZERO_ROI_COLOR if kind == MODE_ZERO_ROI else _CROP_ROI_COLOR

    def clear_active_roi(self):
        if self._active_roi is not None:
            try:
                self.removeItem(self._active_roi)
            except Exception:
                pass
            self._active_roi = None

    def _clear_angle_progress(self):
        for it in self._angle_items:
            try:
                self.removeItem(it)
            except Exception:
                pass
        self._angle_items = []
        self._angle_points = []

    # -- drag-based tools ---------------------------------------------------
    def mouseDragEvent(self, ev, axis=None):
        if self.mode in (MODE_ZERO_ROI, MODE_CROP_ROI):
            self._handle_roi_drag(ev)
            return
        if self.mode == MODE_LINE:
            self._handle_line_drag(ev)
            return
        # PAN / POINT / ANGLE fall back to default (POINT/ANGLE use clicks, not drags)
        super().mouseDragEvent(ev, axis=axis)

    def _handle_roi_drag(self, ev):
        ev.accept()
        start_item = ev.buttonDownPos()
        cur_item = ev.pos()
        start_view = self.mapToView(start_item)
        cur_view = self.mapToView(cur_item)

        if ev.isStart():
            self.clear_active_roi()
            self._roi_start = (start_view.x(), start_view.y())
            color = self._roi_color(self.mode)
            roi = pg.RectROI([start_view.x(), start_view.y()], [1, 1],
                              pen=pg.mkPen(color, width=2), movable=True)
            for h1, h2 in ([1, 1], [0, 0]), ([0, 1], [1, 0]), ([1, 0], [0, 1]), ([0, 0], [1, 1]):
                roi.addScaleHandle(h1, h2)
            roi.sigRegionChanged.connect(lambda: self._emit_roi_changed(roi, finished=False))
            self._active_roi = roi
            self.addItem(roi)

        x0, y0 = self._roi_start
        x1, y1 = cur_view.x(), cur_view.y()
        if self._active_roi is not None:
            self._active_roi.blockSignals(True)
            self._active_roi.setPos((min(x0, x1), min(y0, y1)))
            self._active_roi.setSize((max(abs(x1 - x0), 1e-3), max(abs(y1 - y0), 1e-3)))
            self._active_roi.blockSignals(False)
            self._emit_roi_changed(self._active_roi, finished=ev.isFinish())

    def _emit_roi_changed(self, roi, finished: bool):
        pos = roi.pos()
        size = roi.size()
        x1, y1 = float(pos.x()), float(pos.y())
        x2, y2 = float(pos.x() + size.x()), float(pos.y() + size.y())
        sig = self.roiFinished if finished else self.roiChanged
        sig.emit(x1, y1, x2, y2, self.mode)

    def set_roi_rect(self, x1, y1, x2, y2, kind=MODE_ZERO_ROI):
        """Programmatically place/replace the ROI rectangle (e.g. from spin boxes)."""
        self.clear_active_roi()
        color = self._roi_color(kind)
        roi = pg.RectROI([min(x1, x2), min(y1, y2)],
                          [max(abs(x2 - x1), 1e-3), max(abs(y2 - y1), 1e-3)],
                          pen=pg.mkPen(color, width=2), movable=True)
        for h1, h2 in ([1, 1], [0, 0]), ([0, 1], [1, 0]), ([1, 0], [0, 1]), ([0, 0], [1, 1]):
            roi.addScaleHandle(h1, h2)
        roi.sigRegionChanged.connect(lambda: self._emit_roi_changed(roi, finished=True))
        self._active_roi = roi
        self.addItem(roi)
        return roi

    def _handle_line_drag(self, ev):
        ev.accept()
        start_view = self.mapToView(ev.buttonDownPos())
        cur_view = self.mapToView(ev.pos())

        if ev.isStart():
            if self._line_item is not None:
                self.removeItem(self._line_item)
            self._line_start = (start_view.x(), start_view.y())
            self._line_item = pg.PlotCurveItem(pen=pg.mkPen(_MEASURE_COLOR, width=2))
            self.addItem(self._line_item)

        x0, y0 = self._line_start
        self._line_item.setData([x0, cur_view.x()], [y0, cur_view.y()])

        if ev.isFinish():
            self.lineMeasured.emit(x0, y0, cur_view.x(), cur_view.y())

    # -- click-based tools ----------------------------------------------
    def mouseClickEvent(self, ev):
        if self.mode == MODE_POINT and ev.button() == QtCore.Qt.LeftButton:
            ev.accept()
            p = self.mapToView(ev.pos())
            self.pointPicked.emit(p.x(), p.y())
            return
        if self.mode == MODE_ANGLE and ev.button() == QtCore.Qt.LeftButton:
            ev.accept()
            p = self.mapToView(ev.pos())
            self._angle_points.append((p.x(), p.y()))
            dot = pg.ScatterPlotItem([p.x()], [p.y()], size=8, brush=pg.mkBrush(_MEASURE_COLOR))
            self.addItem(dot)
            self._angle_items.append(dot)
            if len(self._angle_points) >= 2:
                a, b = self._angle_points[-2], self._angle_points[-1]
                seg = pg.PlotCurveItem([a[0], b[0]], [a[1], b[1]],
                                        pen=pg.mkPen(_MEASURE_COLOR, width=2))
                self.addItem(seg)
                self._angle_items.append(seg)
            if len(self._angle_points) == 3:
                A, B, C = self._angle_points
                v1 = np.array(A) - np.array(B)
                v2 = np.array(C) - np.array(B)
                denom = (np.linalg.norm(v1) * np.linalg.norm(v2)) or 1e-12
                cos_a = np.clip(np.dot(v1, v2) / denom, -1.0, 1.0)
                angle = float(np.degrees(np.arccos(cos_a)))
                self.angleMeasured.emit(A[0], A[1], B[0], B[1], C[0], C[1], angle)
                self._angle_points = []
            return
        super().mouseClickEvent(ev)

    def mouseMoveEvent(self, ev):
        super().mouseMoveEvent(ev)
        try:
            p = self.mapToView(ev.pos())
            self.mouseMovedView.emit(p.x(), p.y())
        except Exception:
            pass


class ImageViewer(QtWidgets.QWidget):
    """Composite widget: InteractiveViewBox + ImageItem + overlays + readouts."""

    zeroRoiChanged = QtCore.Signal(float, float, float, float)
    zeroRoiFinished = QtCore.Signal(float, float, float, float)
    cropRoiFinished = QtCore.Signal(float, float, float, float)
    pointPicked = QtCore.Signal(float, float)
    lineMeasured = QtCore.Signal(float, float, float, float)
    angleMeasured = QtCore.Signal(float, float, float, float, float, float, float)
    pixelHover = QtCore.Signal(float, float, float)  # x, y, intensity

    def __init__(self, parent=None):
        super().__init__(parent)
        self._signal_array = None  # the raw/science array under the cursor, for readouts

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.graphics = pg.GraphicsLayoutWidget()
        self.graphics.setBackground("#ffffff")
        self.viewbox = InteractiveViewBox(lockAspect=True, invertY=True)
        self.plot_item = self.graphics.addPlot(viewBox=self.viewbox)
        self.plot_item.hideAxis("left")
        self.plot_item.hideAxis("bottom")
        self.plot_item.setMenuEnabled(False)

        self.image_item = pg.ImageItem()
        self.viewbox.addItem(self.image_item)

        self.histogram = pg.HistogramLUTWidget()
        self.histogram.setImageItem(self.image_item)
        self.histogram.setFixedWidth(120)
        self.set_colormap("inferno")

        splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        splitter.addWidget(self.graphics)
        splitter.addWidget(self.histogram)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        layout.addWidget(splitter, 1)

        # Overlay items (created lazily / re-set on demand)
        self.zero_marker = pg.ScatterPlotItem(size=16, pen=pg.mkPen("#3ad6d9", width=2),
                                               brush=pg.mkBrush(None), symbol="+")
        self.zero_marker.setZValue(20)
        self.viewbox.addItem(self.zero_marker)

        self.ridge_scatter = pg.ScatterPlotItem(size=3, pen=None,
                                                 brush=pg.mkBrush(255, 255, 255, 160))
        self.ridge_scatter.setZValue(15)
        self.viewbox.addItem(self.ridge_scatter)

        self.fit_curve = pg.PlotCurveItem(pen=pg.mkPen("#e9c341", width=2.5))
        self.fit_curve.setZValue(18)
        self.viewbox.addItem(self.fit_curve)
        self.fit_curve_label = pg.TextItem("", color="#e9c341", anchor=(0, 1))
        self.fit_curve_label.setZValue(18)
        self.viewbox.addItem(self.fit_curve_label)
        self._fit_label_visible = False

        self._species_curve_items = []
        self._species_label_items = []
        self._grid_item = None
        self._scale_bar = None

        # Status bar under the image: coordinates + intensity + mode hint
        self.status_label = QtWidgets.QLabel("x=--  y=--  I=--")
        self.status_label.setStyleSheet("color:#5b6b82; padding:3px 6px;")
        layout.addWidget(self.status_label, 0)

        self.viewbox.mouseMovedView.connect(self._on_mouse_moved)
        self.viewbox.roiChanged.connect(self._on_roi_changed)
        self.viewbox.roiFinished.connect(self._on_roi_finished)
        self.viewbox.pointPicked.connect(self.pointPicked)
        self.viewbox.lineMeasured.connect(self.lineMeasured)
        self.viewbox.angleMeasured.connect(self.angleMeasured)

    # -- mode API ---------------------------------------------------------
    def set_mode(self, mode: str):
        self.viewbox.set_mode(mode)

    # -- image ---------------------------------------------------------
    def set_image(self, array: np.ndarray, levels=None, autorange=True):
        self._signal_array = array
        self.image_item.setImage(array, autoLevels=(levels is None))
        if levels is not None:
            self.image_item.setLevels(levels)
        if autorange:
            self.viewbox.autoRange()

    def set_colormap(self, name: str):
        try:
            cmap = pg.colormap.get(name)
        except Exception:
            cmap = pg.colormap.get("viridis")
        self.histogram.gradient.setColorMap(cmap)

    def set_levels(self, lo, hi):
        self.image_item.setLevels((lo, hi))

    def reset_view(self):
        self.viewbox.autoRange()

    def fit_to_window(self):
        self.viewbox.autoRange()

    # -- ROI -------------------------------------------------------------
    def set_zero_roi(self, x1, y1, x2, y2):
        self.viewbox.set_roi_rect(x1, y1, x2, y2, kind=MODE_ZERO_ROI)

    def clear_roi(self):
        self.viewbox.clear_active_roi()

    def _on_roi_changed(self, x1, y1, x2, y2, kind):
        if kind == MODE_ZERO_ROI:
            self.zeroRoiChanged.emit(x1, y1, x2, y2)

    def _on_roi_finished(self, x1, y1, x2, y2, kind):
        if kind == MODE_ZERO_ROI:
            self.zeroRoiFinished.emit(x1, y1, x2, y2)
        elif kind == MODE_CROP_ROI:
            self.cropRoiFinished.emit(x1, y1, x2, y2)

    # -- overlays ---------------------------------------------------------
    def set_zero_marker(self, x, y, visible=True):
        if visible and x is not None:
            self.zero_marker.setData([x], [y])
        else:
            self.zero_marker.setData([], [])

    def set_ridge_points(self, xs, ys, visible=True):
        if visible and xs is not None and len(xs) > 0:
            self.ridge_scatter.setData(xs, ys)
        else:
            self.ridge_scatter.setData([], [])

    def set_fit_curve(self, xs, ys, visible=True, color="#e9c341", line_width=2.5,
                       line_style="solid", label_text="", label_pos=None, label_visible=True):
        qt_style_map = {"solid": QtCore.Qt.SolidLine, "dashed": QtCore.Qt.DashLine,
                         "dotted": QtCore.Qt.DotLine}
        if visible and xs is not None and len(xs) > 0:
            order = np.argsort(xs)
            xs_sorted, ys_sorted = np.asarray(xs)[order], np.asarray(ys)[order]
            self.fit_curve.setPen(pg.mkPen(color, width=line_width,
                                            style=qt_style_map.get(line_style, QtCore.Qt.SolidLine)))
            self.fit_curve.setData(xs_sorted, ys_sorted)
            if label_visible and label_pos is not None:
                self.fit_curve_label.setText(label_text)
                self.fit_curve_label.setColor(color)
                self.fit_curve_label.setPos(float(label_pos[0]), float(label_pos[1]))
                self.fit_curve_label.setVisible(True)
            else:
                self.fit_curve_label.setVisible(False)
        else:
            self.fit_curve.setData([], [])
            self.fit_curve_label.setVisible(False)

    def set_species_curves(self, curves, visible=True):
        """curves: list of dicts with keys:
            x, y            -- curve arrays (already clipped to the desired
                                display range by the caller)
            color            -- pen color, e.g. "#e9c341"
            label             -- label text to draw (already resolved by caller)
            label_pos         -- (x, y) anchor for the label, or None to skip
                                  drawing a label for this curve
            line_width        -- pen width in px (explicit, user-configurable)
            line_style        -- "solid" | "dashed" | "dotted"
            highlight         -- optional bool; only used as a fallback when
                                  line_width/line_style are not given
        """
        for it in self._species_curve_items:
            self.viewbox.removeItem(it)
        for it in self._species_label_items:
            self.viewbox.removeItem(it)
        self._species_curve_items = []
        self._species_label_items = []
        if not visible:
            return

        qt_style_map = {"solid": QtCore.Qt.SolidLine, "dashed": QtCore.Qt.DashLine,
                         "dotted": QtCore.Qt.DotLine}

        for c in curves:
            xs, ys = c["x"], c["y"]
            if xs is None or len(xs) < 2:
                continue
            order = np.argsort(xs)
            xs, ys = np.asarray(xs)[order], np.asarray(ys)[order]

            width = c.get("line_width")
            if width is None:
                width = 2.6 if c.get("highlight") else 1.1
            style_name = c.get("line_style")
            if style_name is None:
                style_name = "solid" if c.get("highlight") else "dashed"
            qt_style = qt_style_map.get(style_name, QtCore.Qt.SolidLine)

            color = c.get("color", "#ffffff")
            pen = pg.mkPen(color, width=width, style=qt_style)
            curve = pg.PlotCurveItem(xs, ys, pen=pen)
            curve.setZValue(12)
            self.viewbox.addItem(curve)
            self._species_curve_items.append(curve)

            label_pos = c.get("label_pos")
            if label_pos is not None and c.get("label_visible", True):
                label = pg.TextItem(c.get("label", ""), color=color, anchor=(0, 1))
                label.setPos(float(label_pos[0]), float(label_pos[1]))
                self.viewbox.addItem(label)
                self._species_label_items.append(label)

    def show_grid(self, visible: bool):
        self.plot_item.showGrid(x=visible, y=visible, alpha=0.25)

    def apply_plot_theme(self, bg: str, fg: str):
        """Keep the image canvas consistent with the app-wide light/dark theme."""
        self.graphics.setBackground(bg)
        self.status_label.setStyleSheet(f"color:{fg}; padding:3px 6px;")

    def get_active_roi_bounds(self):
        """Return (x1, y1, x2, y2) in image-pixel coordinates for whichever
        ROI rectangle is currently drawn on the image, or None if none is
        active. This is the authoritative source for 'what rectangle did
        the user just draw' -- both the live drag preview and any
        after-the-fact handle-drag resize update the same RectROI, so this
        always reflects the ROI's current start/end corners."""
        roi = self.viewbox._active_roi
        if roi is None:
            return None
        pos = roi.pos()
        size = roi.size()
        x1, y1 = float(pos.x()), float(pos.y())
        x2, y2 = float(pos.x() + size.x()), float(pos.y() + size.y())
        return (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))

    def set_scale_bar(self, pixel_size_m, visible: bool):
        if self._scale_bar is not None:
            self.viewbox.removeItem(self._scale_bar)
            self._scale_bar = None
        if visible and pixel_size_m:
            self._scale_bar = pg.ScaleBar(size=1.0 / pixel_size_m * 1e-3, suffix="mm")
            self._scale_bar.setParentItem(self.viewbox)
            self._scale_bar.anchor((1, 1), (1, 1), offset=(-20, -20))

    # -- readouts ---------------------------------------------------------
    def _on_mouse_moved(self, x, y):
        intensity = float("nan")
        if self._signal_array is not None:
            xi, yi = int(round(x)), int(round(y))
            h, w = self._signal_array.shape[:2]
            if 0 <= yi < h and 0 <= xi < w:
                intensity = float(self._signal_array[yi, xi])
        self.status_label.setText(f"x={x:7.1f}  y={y:7.1f}  I={intensity:10.2f}")
        self.pixelHover.emit(x, y, intensity)
