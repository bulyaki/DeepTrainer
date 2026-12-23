from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetricsF,
    QKeyEvent,
    QLinearGradient,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
    QRadialGradient,
    QWheelEvent,
)
from PySide6.QtWidgets import QSizePolicy, QWidget

BG_HEX = "#101721"
BG_COLOR = QColor(BG_HEX)
BG_CENTER_COLOR = QColor("#162233")
GRID_COLOR = QColor("#1b2a3d")
GRID_AXIS_COLOR = QColor("#253a54")
PANEL_BG = QColor(12, 19, 29, 218)
PANEL_BORDER = QColor(42, 62, 86, 210)
TEXT_PRIMARY = QColor("#e6eef8")
TEXT_SECONDARY = QColor("#94a9c2")
TEXT_MUTED = QColor("#677d99")

TEAL_DARK = QColor("#0f5e68")
TEAL_MID = QColor("#14b8a6")
TEAL_BRIGHT = QColor("#2dd4bf")
AMBER_MID = QColor("#f59e0b")
ORANGE_BRIGHT = QColor("#fb923c")
ORANGE_HOT = QColor("#f97316")
MISSING_FILL = QColor("#334256")
MISSING_HATCH = QColor("#647a96")

EDGE_DATAFLOW = QColor("#2dd4bf")
EDGE_RESIDUAL = QColor("#fb923c")
EDGE_HIERARCHY = QColor("#7188a6")
EDGE_CONTROL = QColor("#38bdf8")
EDGE_MISSING = QColor("#f59e0b")

HIERARCHY_EDGE_KINDS = frozenset(
    {"hierarchy", "binding", "contains", "parent", "ownership", "member", "group"}
)
RESIDUAL_EDGE_KINDS = frozenset(
    {"residual", "skip", "shortcut", "attention", "cross_attention", "branch"}
)
CONTROL_EDGE_KINDS = frozenset({"control", "dependency", "order", "sync"})
MISSING_EDGE_KINDS = frozenset({"missing", "partial", "unresolved", "unknown", "inferred"})

VALID_METRICS = ("bytes", "parameters", "measurement")
METRIC_TITLES = {
    "bytes": "Storage (Bytes)",
    "parameters": "Parameters",
    "measurement": "Measurement",
}

DEFAULT_YAW = -34.0
DEFAULT_PITCH = 24.0
DEFAULT_ZOOM = 1.0
MIN_PITCH = -85.0
MAX_PITCH = 85.0
MIN_ZOOM = 0.2
MAX_ZOOM = 8.0

# 6 box faces defined as vertex indices into the 8-corner array + outward world normal
_BOX_FACES: tuple[tuple[tuple[int, int, int, int], tuple[float, float, float], str], ...] = (
    ((3, 2, 6, 7), (0.0, 1.0, 0.0), "top"),
    ((0, 4, 5, 1), (0.0, -1.0, 0.0), "bottom"),
    ((4, 5, 6, 7), (0.0, 0.0, 1.0), "front"),
    ((1, 0, 3, 2), (0.0, 0.0, -1.0), "back"),
    ((5, 1, 2, 6), (1.0, 0.0, 0.0), "right"),
    ((0, 4, 7, 3), (-1.0, 0.0, 0.0), "left"),
)


@dataclass
class _NodeRecord:
    id: str
    label: str
    short_label: str
    kind: str
    parent: str
    bytes_val: int | None
    parameters: int | None
    measurement: float | None
    shape: tuple[int | str, ...]
    dtype: str


@dataclass
class _EdgeRecord:
    source: str
    target: str
    kind: str
    category: str


@dataclass
class _BoxGeometry:
    node: _NodeRecord
    cx: float
    cy: float
    cz: float
    hx: float
    hy: float
    hz: float
    metric_value: float | None
    metric_norm: float | None
    base_color: QColor
    is_missing_metric: bool


@dataclass
class _GroupPlinth:
    parent_id: str
    label: str
    min_x: float
    max_x: float
    min_z: float
    max_z: float
    y: float


@dataclass
class _HitBox:
    node_id: str
    depth: float
    polygons: list[QPolygonF]
    center_2d: QPointF
    top_2d: QPointF
    screen_area: float


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _coerce_nonneg_int(raw: Any) -> int | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val) or val < 0:
        return None
    return int(round(val))


def _coerce_finite_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val):
        return None
    return val


def _coerce_shape(raw: Any) -> tuple[int | str, ...]:
    if raw is None or isinstance(raw, (str, bytes)):
        return ()
    if isinstance(raw, Iterable):
        out: list[int | str] = []
        for item in raw:
            if isinstance(item, bool):
                continue
            if isinstance(item, int):
                out.append(item)
            elif isinstance(item, float) and math.isfinite(item):
                out.append(int(item) if item.is_integer() else str(item))
            elif item is not None:
                out.append(str(item))
        return tuple(out)
    return ()


def _shorten_label(text: str, max_len: int = 18) -> str:
    cleaned = (text or "").strip()
    if not cleaned:
        return "?"
    if len(cleaned) <= max_len:
        return cleaned

    for sep in (".", "/", ":", "::"):
        if sep in cleaned:
            parts = [p for p in cleaned.split(sep) if p]
            if len(parts) >= 2:
                tail = f"{parts[-2]}.{parts[-1]}"
                if len(tail) <= max_len:
                    return tail
                last = parts[-1]
                if len(last) <= max_len:
                    return last
                return f"{last[: max_len - 1]}…"

    head = max(4, (max_len - 1) // 2)
    tail_len = max(3, max_len - 1 - head)
    return f"{cleaned[:head]}…{cleaned[-tail_len:]}"


def _classify_edge_kind(kind: str) -> str:
    low = (kind or "").strip().lower()
    if low in HIERARCHY_EDGE_KINDS or "hierarch" in low or "bind" in low:
        return "hierarchy"
    if low in MISSING_EDGE_KINDS or "missing" in low or "partial" in low:
        return "missing"
    if low in RESIDUAL_EDGE_KINDS or "skip" in low or "resid" in low:
        return "residual"
    if low in CONTROL_EDGE_KINDS or "control" in low:
        return "control"
    return "dataflow"


def _format_bytes(value: float) -> str:
    if value < 0 or not math.isfinite(value):
        return "N/A"
    units = ("B", "KB", "MB", "GB", "TB")
    scaled = float(value)
    idx = 0
    while scaled >= 1024.0 and idx < len(units) - 1:
        scaled /= 1024.0
        idx += 1
    if idx == 0:
        return f"{int(round(scaled))} B"
    if scaled >= 100:
        return f"{scaled:.0f} {units[idx]}"
    if scaled >= 10:
        return f"{scaled:.1f} {units[idx]}"
    return f"{scaled:.2f} {units[idx]}"


def _format_count(value: float) -> str:
    if value < 0 or not math.isfinite(value):
        return "N/A"
    units = ("", "K", "M", "B", "T")
    scaled = float(value)
    idx = 0
    while scaled >= 1000.0 and idx < len(units) - 1:
        scaled /= 1000.0
        idx += 1
    if idx == 0:
        return f"{int(round(scaled))}"
    if scaled >= 100:
        return f"{scaled:.0f}{units[idx]}"
    if scaled >= 10:
        return f"{scaled:.1f}{units[idx]}"
    return f"{scaled:.2f}{units[idx]}"


def _format_measurement(value: float) -> str:
    if not math.isfinite(value):
        return "N/A"
    mag = abs(value)
    if mag == 0.0:
        return "0"
    if mag < 1e-3 or mag >= 1e5:
        return f"{value:.2e}"
    if mag < 1.0:
        return f"{value:.3f}"
    if mag < 100.0:
        return f"{value:.2f}"
    return f"{value:.1f}"


def _format_metric(metric: str, value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return "Missing"
    if metric == "bytes":
        return _format_bytes(value)
    if metric == "parameters":
        return _format_count(value)
    return _format_measurement(value)


def _lerp_color(c1: QColor, c2: QColor, t: float) -> QColor:
    u = _clamp(t, 0.0, 1.0)
    r = int(round(c1.red() + (c2.red() - c1.red()) * u))
    g = int(round(c1.green() + (c2.green() - c1.green()) * u))
    b = int(round(c1.blue() + (c2.blue() - c1.blue()) * u))
    return QColor(r, g, b)


def _heat_color(norm: float | None) -> QColor:
    if norm is None or not math.isfinite(norm):
        return QColor(MISSING_FILL)
    t = _clamp(norm, 0.0, 1.0)
    stops = (
        (0.00, QColor("#125d6b")),
        (0.35, QColor("#17a89c")),
        (0.62, QColor("#2dd4bf")),
        (0.80, QColor("#f59e0b")),
        (1.00, QColor("#f97316")),
    )
    for i in range(len(stops) - 1):
        t0, col0 = stops[i]
        t1, col1 = stops[i + 1]
        if t <= t1:
            local = (t - t0) / max(1e-9, t1 - t0)
            return _lerp_color(col0, col1, local)
    return QColor(stops[-1][1])


def _shade_color(color: QColor, factor: float) -> QColor:
    r = int(_clamp(round(color.red() * factor), 0, 255))
    g = int(_clamp(round(color.green() * factor), 0, 255))
    b = int(_clamp(round(color.blue() * factor), 0, 255))
    return QColor(r, g, b, color.alpha())


class GraphScene(QWidget):
    """Interactive projected 3D architecture graph widget."""

    selected = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(320, 240)

        self._nodes: list[_NodeRecord] = []
        self._node_map: dict[str, _NodeRecord] = {}
        self._edges: list[_EdgeRecord] = []
        self._metric: str = "bytes"
        self._metric_min: float | None = None
        self._metric_max: float | None = None
        self._metric_is_log: bool = False
        self._missing_count: int = 0
        self._active_edge_categories: set[str] = set()

        self._boxes: list[_BoxGeometry] = []
        self._box_map: dict[str, _BoxGeometry] = {}
        self._plinths: list[_GroupPlinth] = []
        self._scene_center: tuple[float, float, float] = (0.0, 0.5, 0.0)
        self._scene_radius: float = 6.0
        self._cam_dist: float = 16.0

        self._yaw: float = DEFAULT_YAW
        self._pitch: float = DEFAULT_PITCH
        self._zoom: float = DEFAULT_ZOOM
        self._pan_x: float = 0.0
        self._pan_y: float = 0.0

        self._selected_id: str | None = None
        self._hovered_id: str | None = None

        self._hit_boxes: list[_HitBox] = []
        self._hit_map: dict[str, _HitBox] = {}

        self._drag_mode: str | None = None
        self._press_pos: QPointF | None = None
        self._last_pos: QPointF | None = None
        self._drag_moved: bool = False

    def sizeHint(self) -> QSize:
        return QSize(860, 560)

    def minimumSizeHint(self) -> QSize:
        return QSize(320, 240)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def set_graph(
        self,
        nodes: Sequence[dict[str, Any]],
        edges: Sequence[dict[str, Any]],
        metric: str = "bytes",
    ) -> None:
        metric_key = (metric or "bytes").strip().lower()
        if metric_key not in VALID_METRICS:
            metric_key = "bytes"
        self._metric = metric_key

        parsed_nodes: list[_NodeRecord] = []
        seen_ids: set[str] = set()
        for raw in nodes or ():
            if not isinstance(raw, dict):
                continue
            raw_id = raw.get("id")
            if raw_id is None:
                continue
            node_id = str(raw_id).strip()
            if not node_id or node_id in seen_ids:
                continue
            seen_ids.add(node_id)

            label = str(raw.get("label") or node_id)
            kind = str(raw.get("kind") or "op").strip() or "op"
            parent_raw = raw.get("parent")
            parent_id = str(parent_raw).strip() if parent_raw is not None else ""
            if parent_id == node_id:
                parent_id = ""

            rec = _NodeRecord(
                id=node_id,
                label=label,
                short_label=_shorten_label(label),
                kind=kind,
                parent=parent_id,
                bytes_val=_coerce_nonneg_int(raw.get("bytes")),
                parameters=_coerce_nonneg_int(raw.get("parameters")),
                measurement=_coerce_finite_float(raw.get("measurement")),
                shape=_coerce_shape(raw.get("shape")),
                dtype=str(raw.get("dtype") or "").strip(),
            )
            parsed_nodes.append(rec)

        self._nodes = parsed_nodes
        self._node_map = {n.id: n for n in parsed_nodes}

        parsed_edges: list[_EdgeRecord] = []
        active_cats: set[str] = set()
        for raw_e in edges or ():
            if not isinstance(raw_e, dict):
                continue
            src = raw_e.get("source")
            dst = raw_e.get("target")
            if src is None or dst is None:
                continue
            src_id = str(src).strip()
            dst_id = str(dst).strip()
            if src_id not in self._node_map or dst_id not in self._node_map:
                continue
            kind = str(raw_e.get("kind") or "dataflow").strip() or "dataflow"
            cat = _classify_edge_kind(kind)
            parsed_edges.append(_EdgeRecord(source=src_id, target=dst_id, kind=kind, category=cat))
            active_cats.add(cat)

        self._edges = parsed_edges
        self._active_edge_categories = active_cats

        if self._selected_id is not None and self._selected_id not in self._node_map:
            self._selected_id = None
        if self._hovered_id is not None and self._hovered_id not in self._node_map:
            self._hovered_id = None

        self._rebuild_geometry()
        self.update()

    def set_camera(self, yaw: float, pitch: float, zoom: float) -> None:
        if math.isfinite(float(yaw)):
            self._yaw = float(yaw)
        if math.isfinite(float(pitch)):
            self._pitch = _clamp(float(pitch), MIN_PITCH, MAX_PITCH)
        if math.isfinite(float(zoom)):
            self._zoom = _clamp(float(zoom), MIN_ZOOM, MAX_ZOOM)
        self.update()

    def camera(self) -> dict[str, float]:
        return {
            "yaw": float(self._yaw),
            "pitch": float(self._pitch),
            "zoom": float(self._zoom),
        }

    def reset(self) -> None:
        self._yaw = DEFAULT_YAW
        self._pitch = DEFAULT_PITCH
        self._zoom = DEFAULT_ZOOM
        self._pan_x = 0.0
        self._pan_y = 0.0
        self.update()

    def select(self, node_id: str | None) -> None:
        if node_id is None:
            self._selected_id = None
        else:
            key = str(node_id).strip()
            self._selected_id = key if key and key in self._node_map else None
        self.update()

    def fit(self) -> None:
        self._pan_x = 0.0
        self._pan_y = 0.0
        if not self._boxes:
            self._zoom = DEFAULT_ZOOM
            self.update()
            return

        w = float(self.width() if self.width() > 20 else self.sizeHint().width())
        h = float(self.height() if self.height() > 20 else self.sizeHint().height())

        saved_zoom = self._zoom
        self._zoom = 1.0
        min_x = float("inf")
        max_x = float("-inf")
        min_y = float("inf")
        max_y = float("-inf")

        for box in self._boxes:
            for pt in self._box_world_corners(box):
                proj = self._project_point(pt, w, h)
                if proj is None:
                    continue
                sx, sy, _ = proj
                min_x = min(min_x, sx)
                max_x = max(max_x, sx)
                min_y = min(min_y, sy)
                max_y = max(max_y, sy)

        if not (math.isfinite(min_x) and math.isfinite(max_x) and math.isfinite(min_y) and math.isfinite(max_y)):
            self._zoom = saved_zoom
            self.update()
            return

        span_x = max(16.0, max_x - min_x)
        span_y = max(16.0, max_y - min_y)
        avail_w = max(80.0, w * 0.74)
        avail_h = max(80.0, h * 0.68)
        target_zoom = _clamp(min(avail_w / span_x, avail_h / span_y), MIN_ZOOM, 4.5)
        self._zoom = target_zoom

        # Re-project at target_zoom to center cleanly in the viewport
        min_x = float("inf")
        max_x = float("-inf")
        min_y = float("inf")
        max_y = float("-inf")
        for box in self._boxes:
            for pt in self._box_world_corners(box):
                proj = self._project_point(pt, w, h)
                if proj is None:
                    continue
                sx, sy, _ = proj
                min_x = min(min_x, sx)
                max_x = max(max_x, sx)
                min_y = min(min_y, sy)
                max_y = max(max_y, sy)

        if math.isfinite(min_x) and math.isfinite(max_x):
            box_cx = 0.5 * (min_x + max_x)
            box_cy = 0.5 * (min_y + max_y)
            target_cx = w * 0.53
            target_cy = h * 0.48
            self._pan_x = target_cx - box_cx
            self._pan_y = target_cy - box_cy

        self.update()

    # ------------------------------------------------------------------
    # Metric & 3D Layout Computation
    # ------------------------------------------------------------------
    def _extract_metric(self, node: _NodeRecord) -> float | None:
        if self._metric == "bytes":
            return float(node.bytes_val) if node.bytes_val is not None else None
        if self._metric == "parameters":
            return float(node.parameters) if node.parameters is not None else None
        return node.measurement

    def _compute_metric_normalization(self) -> dict[str, tuple[float | None, float | None]]:
        raw_values: dict[str, float | None] = {}
        valid_values: list[float] = []
        missing = 0
        for node in self._nodes:
            val = self._extract_metric(node)
            raw_values[node.id] = val
            if val is None or not math.isfinite(val):
                missing += 1
            else:
                valid_values.append(val)

        self._missing_count = missing
        if not valid_values:
            self._metric_min = None
            self._metric_max = None
            self._metric_is_log = False
            return {n.id: (None, None) for n in self._nodes}

        vmin = min(valid_values)
        vmax = max(valid_values)
        self._metric_min = vmin
        self._metric_max = vmax

        positive_vals = [v for v in valid_values if v > 0.0]
        min_pos = min(positive_vals) if positive_vals else 0.0
        use_log = (
            vmin >= 0.0
            and vmax > 0.0
            and (vmax - vmin) > 0.0
            and (min_pos == 0.0 or (vmax / max(min_pos, 1e-12)) > 50.0)
        )
        self._metric_is_log = use_log

        normalized: dict[str, tuple[float | None, float | None]] = {}
        span = vmax - vmin
        log_span = math.log1p(span) if use_log and span > 0.0 else 0.0

        for node in self._nodes:
            val = raw_values[node.id]
            if val is None or not math.isfinite(val):
                normalized[node.id] = (None, None)
                continue
            if span <= 1e-12:
                norm = 0.55 if val > 0.0 else 0.12
            elif use_log:
                norm = math.log1p(max(0.0, val - vmin)) / max(1e-12, log_span)
            else:
                norm = (val - vmin) / span
            normalized[node.id] = (val, _clamp(norm, 0.0, 1.0))

        return normalized

    def _rebuild_geometry(self) -> None:
        self._boxes = []
        self._box_map = {}
        self._plinths = []
        self._hit_boxes = []
        self._hit_map = {}

        if not self._nodes:
            self._scene_center = (0.0, 0.5, 0.0)
            self._scene_radius = 6.0
            self._cam_dist = 16.0
            return

        metric_stats = self._compute_metric_normalization()
        positions_xz = self._layout_nodes_xz()

        # Group plinths for non-empty parents with >= 2 visible members
        parent_members: dict[str, list[str]] = {}
        for node in self._nodes:
            if node.parent:
                parent_members.setdefault(node.parent, []).append(node.id)
                if node.parent in self._node_map and node.parent not in parent_members[node.parent]:
                    parent_members[node.parent].append(node.parent)

        boxes: list[_BoxGeometry] = []
        for node in self._nodes:
            x, z = positions_xz[node.id]
            val, norm = metric_stats[node.id]
            is_missing = norm is None

            kind_low = node.kind.lower()
            if kind_low in ("group", "module", "block", "container", "subgraph"):
                hx, hz = 0.72, 0.62
            elif kind_low in ("tensor", "weight", "parameter", "param", "constant"):
                hx, hz = 0.52, 0.52
            elif kind_low in ("input", "output", "io"):
                hx, hz = 0.58, 0.58
            else:
                hx, hz = 0.62, 0.56

            height = 0.36 if is_missing else (0.36 + float(norm) * 2.15)
            hy = 0.5 * height
            base_y = 0.06 if (node.parent and len(parent_members.get(node.parent, ())) >= 2) else 0.0
            cy = base_y + hy

            box = _BoxGeometry(
                node=node,
                cx=x,
                cy=cy,
                cz=z,
                hx=hx,
                hy=hy,
                hz=hz,
                metric_value=val,
                metric_norm=norm,
                base_color=_heat_color(norm),
                is_missing_metric=is_missing,
            )
            boxes.append(box)

        # Center layout on X and Z
        min_x = min(b.cx - b.hx for b in boxes)
        max_x = max(b.cx + b.hx for b in boxes)
        min_z = min(b.cz - b.hz for b in boxes)
        max_z = max(b.cz + b.hz for b in boxes)
        offset_x = 0.5 * (min_x + max_x)
        offset_z = 0.5 * (min_z + max_z)

        for b in boxes:
            b.cx -= offset_x
            b.cz -= offset_z

        self._boxes = boxes
        self._box_map = {b.node.id: b for b in boxes}

        # Build group plinths after centering
        plinths: list[_GroupPlinth] = []
        for parent_id, member_ids in parent_members.items():
            member_boxes = [self._box_map[mid] for mid in member_ids if mid in self._box_map]
            if len(member_boxes) < 2:
                continue
            p_min_x = min(b.cx - b.hx for b in member_boxes) - 0.38
            p_max_x = max(b.cx + b.hx for b in member_boxes) + 0.38
            p_min_z = min(b.cz - b.hz for b in member_boxes) - 0.38
            p_max_z = max(b.cz + b.hz for b in member_boxes) + 0.38
            # Skip overly stretched plinths that span almost the entire scene
            if (p_max_x - p_min_x) > max(14.0, (max_x - min_x) * 0.92) and len(parent_members) > 1:
                continue
            label_text = self._node_map[parent_id].short_label if parent_id in self._node_map else _shorten_label(parent_id, 20)
            plinths.append(
                _GroupPlinth(
                    parent_id=parent_id,
                    label=label_text,
                    min_x=p_min_x,
                    max_x=p_max_x,
                    min_z=p_min_z,
                    max_z=p_max_z,
                    y=0.02,
                )
            )
        self._plinths = plinths

        # Compute scene center and bounding sphere radius
        max_y = max(b.cy + b.hy for b in boxes)
        mid_y = 0.45 * max_y
        self._scene_center = (0.0, mid_y, 0.0)

        max_r_sq = 9.0
        for b in boxes:
            for corner in self._box_world_corners(b):
                dx = corner[0] - self._scene_center[0]
                dy = corner[1] - self._scene_center[1]
                dz = corner[2] - self._scene_center[2]
                max_r_sq = max(max_r_sq, dx * dx + dy * dy + dz * dz)

        self._scene_radius = math.sqrt(max_r_sq)
        self._cam_dist = max(14.0, self._scene_radius * 2.65)

    def _layout_nodes_xz(self) -> dict[str, tuple[float, float]]:
        dataflow_edges = [
            e for e in self._edges if e.category != "hierarchy" and e.source != e.target
        ]
        if dataflow_edges:
            return self._layout_layered_dag(dataflow_edges)
        return self._layout_grouped_grid()

    def _layout_grouped_grid(self) -> dict[str, tuple[float, float]]:
        groups: dict[str, list[_NodeRecord]] = {}
        group_order: list[str] = []
        for node in self._nodes:
            key = node.parent or "__root__"
            if key not in groups:
                groups[key] = []
                group_order.append(key)
            groups[key].append(node)

        cell_x = 2.15
        cell_z = 2.05
        group_gap = 1.65

        # Compute sub-grid dimensions per group
        group_dims: dict[str, tuple[int, int, float, float]] = {}
        for key in group_order:
            count = len(groups[key])
            cols = max(1, int(math.ceil(math.sqrt(count))))
            rows = max(1, int(math.ceil(count / cols)))
            group_dims[key] = (cols, rows, cols * cell_x, rows * cell_z)

        n_groups = len(group_order)
        macro_cols = max(1, int(math.ceil(math.sqrt(n_groups))))

        positions: dict[str, tuple[float, float]] = {}
        row_z = 0.0
        idx = 0
        while idx < n_groups:
            row_keys = group_order[idx : idx + macro_cols]
            row_depth = max(group_dims[k][3] for k in row_keys)
            cur_x = 0.0
            for key in row_keys:
                cols, _, gw, _ = group_dims[key]
                members = groups[key]
                for m_idx, node in enumerate(members):
                    c = m_idx % cols
                    r = m_idx // cols
                    positions[node.id] = (
                        cur_x + (c + 0.5) * cell_x,
                        row_z + (r + 0.5) * cell_z,
                    )
                cur_x += gw + group_gap
            row_z += row_depth + group_gap
            idx += macro_cols

        return positions

    def _layout_layered_dag(self, flow_edges: list[_EdgeRecord]) -> dict[str, tuple[float, float]]:
        node_ids = [n.id for n in self._nodes]
        index_of = {nid: i for i, nid in enumerate(node_ids)}
        outgoing: dict[str, list[str]] = {nid: [] for nid in node_ids}
        incoming: dict[str, list[str]] = {nid: [] for nid in node_ids}
        indeg: dict[str, int] = {nid: 0 for nid in node_ids}

        for edge in flow_edges:
            outgoing[edge.source].append(edge.target)
            incoming[edge.target].append(edge.source)
            indeg[edge.target] += 1

        # Topological Kahn pass; break any cycles deterministically by lowest remaining indegree
        ready = sorted((nid for nid in node_ids if indeg[nid] == 0), key=lambda k: index_of[k])
        topo: list[str] = []
        visited: set[str] = set()
        remaining = set(node_ids)

        while remaining:
            if not ready:
                pick = min(remaining, key=lambda k: (indeg[k], index_of[k]))
                ready.append(pick)
            curr = ready.pop(0)
            if curr in visited:
                continue
            visited.add(curr)
            remaining.discard(curr)
            topo.append(curr)
            for nxt in outgoing[curr]:
                if nxt in visited:
                    continue
                indeg[nxt] = max(0, indeg[nxt] - 1)
                if indeg[nxt] == 0:
                    ready.append(nxt)
            ready.sort(key=lambda k: index_of[k])

        topo_rank = {nid: r for r, nid in enumerate(topo)}
        layer: dict[str, int] = {nid: 0 for nid in node_ids}
        connected: set[str] = set()
        for e in flow_edges:
            connected.add(e.source)
            connected.add(e.target)

        # Longest-path layering on forward edges (ignoring back-edges in cycles)
        for nid in topo:
            best = 0
            for src in incoming[nid]:
                if topo_rank[src] < topo_rank[nid]:
                    best = max(best, layer[src] + 1)
            layer[nid] = best

        # Align disconnected nodes (e.g., parent containers or parameter tensors) near their parent/children
        children_of: dict[str, list[str]] = {}
        for n in self._nodes:
            if n.parent:
                children_of.setdefault(n.parent, []).append(n.id)

        for n in self._nodes:
            if n.id in connected:
                continue
            if n.id in children_of:
                conn_kids = [k for k in children_of[n.id] if k in connected]
                if conn_kids:
                    layer[n.id] = min(layer[k] for k in conn_kids)
                    continue
            if n.parent and n.parent in connected:
                layer[n.id] = layer[n.parent]
                continue
            if n.parent and n.parent in children_of:
                conn_sibs = [k for k in children_of[n.parent] if k in connected]
                if conn_sibs:
                    layer[n.id] = min(layer[k] for k in conn_sibs)

        # Bucket nodes into layers
        max_layer = max(layer.values()) if layer else 0
        layers: list[list[str]] = [[] for _ in range(max_layer + 1)]
        parent_order: dict[str, int] = {}
        for n in self._nodes:
            if n.parent not in parent_order:
                parent_order[n.parent] = len(parent_order)
            layers[layer[n.id]].append(n.id)

        # Initial ordering inside each layer by parent group, then original order
        for bucket in layers:
            bucket.sort(key=lambda nid: (parent_order[self._node_map[nid].parent], index_of[nid]))

        # Two barycenter passes to minimize crossings while preserving group cohesion
        slot_pos: dict[str, float] = {}
        for bucket in layers:
            for idx, nid in enumerate(bucket):
                slot_pos[nid] = float(idx)

        for _ in range(2):
            for l_idx in range(1, len(layers)):
                bucket = layers[l_idx]

                def _bary_in(nid: str) -> tuple[float, int, int]:
                    preds = [p for p in incoming[nid] if layer[p] < l_idx]
                    if preds:
                        avg = sum(slot_pos[p] for p in preds) / len(preds)
                        return (avg, parent_order[self._node_map[nid].parent], index_of[nid])
                    return (
                        slot_pos[nid],
                        parent_order[self._node_map[nid].parent],
                        index_of[nid],
                    )

                bucket.sort(key=_bary_in)
                for idx, nid in enumerate(bucket):
                    slot_pos[nid] = float(idx)

            for l_idx in range(len(layers) - 2, -1, -1):
                bucket = layers[l_idx]

                def _bary_out(nid: str) -> tuple[float, int, int]:
                    succs = [s for s in outgoing[nid] if layer[s] > l_idx]
                    if succs:
                        avg = sum(slot_pos[s] for s in succs) / len(succs)
                        return (avg, parent_order[self._node_map[nid].parent], index_of[nid])
                    return (
                        slot_pos[nid],
                        parent_order[self._node_map[nid].parent],
                        index_of[nid],
                    )

                bucket.sort(key=_bary_out)
                for idx, nid in enumerate(bucket):
                    slot_pos[nid] = float(idx)

        # If any single layer is very tall (e.g. > 10 parallel nodes), wrap into sub-columns
        spacing_x = 2.45
        spacing_z = 2.10
        subcol_cap = 10
        positions: dict[str, tuple[float, float]] = {}
        cur_x = 0.0

        for bucket in layers:
            if not bucket:
                continue
            subcols = max(1, int(math.ceil(len(bucket) / subcol_cap)))
            rows_per_col = max(1, int(math.ceil(len(bucket) / subcols)))
            for idx, nid in enumerate(bucket):
                sc = idx // rows_per_col
                sr = idx % rows_per_col
                col_count = min(rows_per_col, len(bucket) - sc * rows_per_col)
                z = (sr - 0.5 * (col_count - 1)) * spacing_z
                x = cur_x + sc * (spacing_x * 0.85)
                positions[nid] = (x, z)
            cur_x += (subcols - 1) * (spacing_x * 0.85) + spacing_x

        return positions

    # ------------------------------------------------------------------
    # 3D Transform & Perspective Projection
    # ------------------------------------------------------------------
    def _camera_trig(self) -> tuple[float, float, float, float]:
        ry = math.radians(self._yaw)
        rp = math.radians(self._pitch)
        return math.cos(ry), math.sin(ry), math.cos(rp), math.sin(rp)

    def _world_to_camera(
        self,
        pt: tuple[float, float, float],
        trig: tuple[float, float, float, float] | None = None,
    ) -> tuple[float, float, float]:
        cyaw, syaw, cpitch, spitch = trig if trig is not None else self._camera_trig()
        x = pt[0] - self._scene_center[0]
        y = pt[1] - self._scene_center[1]
        z = pt[2] - self._scene_center[2]
        x1 = x * cyaw + z * syaw
        z1 = -x * syaw + z * cyaw
        y2 = y * cpitch - z1 * spitch
        z2 = y * spitch + z1 * cpitch
        return (x1, y2, z2)

    def _rotate_vector(
        self,
        vec: tuple[float, float, float],
        trig: tuple[float, float, float, float],
    ) -> tuple[float, float, float]:
        cyaw, syaw, cpitch, spitch = trig
        x, y, z = vec
        x1 = x * cyaw + z * syaw
        z1 = -x * syaw + z * cyaw
        y2 = y * cpitch - z1 * spitch
        z2 = y * spitch + z1 * cpitch
        return (x1, y2, z2)

    def _project_camera_point(
        self,
        cam_pt: tuple[float, float, float],
        width: float,
        height: float,
    ) -> tuple[float, float, float] | None:
        dist = self._cam_dist - cam_pt[2]
        if dist <= 0.35:
            return None
        focal = min(width, height) * 0.95
        scale = (focal * self._zoom) / dist
        sx = width * 0.5 + cam_pt[0] * scale + self._pan_x
        sy = height * 0.5 - cam_pt[1] * scale + self._pan_y
        return (sx, sy, dist)

    def _project_point(
        self,
        pt: tuple[float, float, float],
        width: float,
        height: float,
        trig: tuple[float, float, float, float] | None = None,
    ) -> tuple[float, float, float] | None:
        cam_pt = self._world_to_camera(pt, trig)
        return self._project_camera_point(cam_pt, width, height)

    @staticmethod
    def _box_world_corners(box: _BoxGeometry) -> tuple[tuple[float, float, float], ...]:
        cx, cy, cz = box.cx, box.cy, box.cz
        hx, hy, hz = box.hx, box.hy, box.hz
        return (
            (cx - hx, cy - hy, cz - hz),
            (cx + hx, cy - hy, cz - hz),
            (cx + hx, cy + hy, cz - hz),
            (cx - hx, cy + hy, cz - hz),
            (cx - hx, cy - hy, cz + hz),
            (cx + hx, cy - hy, cz + hz),
            (cx + hx, cy + hy, cz + hz),
            (cx - hx, cy + hy, cz + hz),
        )

    # ------------------------------------------------------------------
    # Painting
    # ------------------------------------------------------------------
    def paintEvent(self, event: Any) -> None:
        w = float(self.width())
        h = float(self.height())
        if w <= 1.0 or h <= 1.0:
            return

        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

            self._draw_background(painter, w, h)
            trig = self._camera_trig()
            self._draw_ground_grid(painter, w, h, trig)
            self._draw_group_plinths(painter, w, h, trig)

            self._hit_boxes = []
            self._hit_map = {}

            if self._boxes:
                self._draw_scene_primitives(painter, w, h, trig)
                self._draw_labels(painter, w, h)
            else:
                self._draw_empty_state(painter, w, h)

            self._draw_legend(painter, w, h)
            self._draw_hud(painter, w, h)
        finally:
            painter.end()

    def _draw_background(self, painter: QPainter, w: float, h: float) -> None:
        painter.fillRect(QRectF(0.0, 0.0, w, h), BG_COLOR)
        grad = QRadialGradient(w * 0.52, h * 0.44, max(w, h) * 0.72)
        grad.setColorAt(0.0, QColor(24, 38, 58, 120))
        grad.setColorAt(0.65, QColor(16, 23, 33, 40))
        grad.setColorAt(1.0, QColor(11, 16, 24, 160))
        painter.fillRect(QRectF(0.0, 0.0, w, h), QBrush(grad))

    def _draw_ground_grid(
        self,
        painter: QPainter,
        w: float,
        h: float,
        trig: tuple[float, float, float, float],
    ) -> None:
        extent = max(8.0, math.ceil(self._scene_radius * 1.15))
        step = 2.0 if extent <= 18.0 else (4.0 if extent <= 36.0 else 6.0)
        count = int(math.ceil(extent / step))
        limit = count * step

        minor_pen = QPen(GRID_COLOR, 1.0)
        axis_pen = QPen(GRID_AXIS_COLOR, 1.25)

        for i in range(-count, count + 1):
            coord = i * step
            painter.setPen(axis_pen if i == 0 else minor_pen)
            p1 = self._project_point((coord, 0.0, -limit), w, h, trig)
            p2 = self._project_point((coord, 0.0, limit), w, h, trig)
            if p1 is not None and p2 is not None:
                painter.drawLine(QPointF(p1[0], p1[1]), QPointF(p2[0], p2[1]))

            p3 = self._project_point((-limit, 0.0, coord), w, h, trig)
            p4 = self._project_point((limit, 0.0, coord), w, h, trig)
            if p3 is not None and p4 is not None:
                painter.drawLine(QPointF(p3[0], p3[1]), QPointF(p4[0], p4[1]))

    def _draw_group_plinths(
        self,
        painter: QPainter,
        w: float,
        h: float,
        trig: tuple[float, float, float, float],
    ) -> None:
        if not self._plinths:
            return
        font = QFont(self.font())
        font.setPointSizeF(8.0)
        font.setWeight(QFont.Weight.Medium)
        painter.setFont(font)

        for plinth in self._plinths:
            corners = (
                (plinth.min_x, plinth.y, plinth.min_z),
                (plinth.max_x, plinth.y, plinth.min_z),
                (plinth.max_x, plinth.y, plinth.max_z),
                (plinth.min_x, plinth.y, plinth.max_z),
            )
            pts: list[QPointF] = []
            for corner in corners:
                proj = self._project_point(corner, w, h, trig)
                if proj is None:
                    pts = []
                    break
                pts.append(QPointF(proj[0], proj[1]))
            if len(pts) != 4:
                continue

            poly = QPolygonF(pts)
            painter.setBrush(QColor(24, 48, 66, 90))
            painter.setPen(QPen(QColor(45, 180, 175, 85), 1.0, Qt.PenStyle.DashLine))
            painter.drawPolygon(poly)

            # Subtle group tag near front-left corner
            anchor = pts[3]
            painter.setPen(QColor(125, 170, 185, 175))
            painter.drawText(QPointF(anchor.x() + 4.0, anchor.y() + 11.0), plinth.label)

    def _draw_scene_primitives(
        self,
        painter: QPainter,
        w: float,
        h: float,
        trig: tuple[float, float, float, float],
    ) -> None:
        # Build depth-sorted draw queue combining boxes and typed edges
        # Each item: (sort_dist_desc, kind_priority, payload)
        draw_items: list[tuple[float, int, str, Any]] = []

        # Prepare boxes
        for box in self._boxes:
            center_cam = self._world_to_camera((box.cx, box.cy, box.cz), trig)
            center_dist = self._cam_dist - center_cam[2]
            if center_dist <= 0.4:
                continue
            draw_items.append((center_dist, 1, "box", (box, center_cam, center_dist)))

        # Prepare edges
        for edge in self._edges:
            src = self._box_map.get(edge.source)
            dst = self._box_map.get(edge.target)
            if src is None or dst is None:
                continue
            curve_world = self._build_edge_curve(src, dst, edge)
            cam_pts = [self._world_to_camera(p, trig) for p in curve_world]
            mid_cam = cam_pts[len(cam_pts) // 2]
            mid_dist = self._cam_dist - mid_cam[2]
            if mid_dist <= 0.4:
                continue
            # Slight depth bias so hierarchy edges sit behind boxes and highlighted edges stay clear
            is_focus_edge = (
                self._selected_id in (edge.source, edge.target)
                or self._hovered_id in (edge.source, edge.target)
            )
            priority = 2 if is_focus_edge else (0 if edge.category == "hierarchy" else 1)
            sort_dist = mid_dist - (0.35 if is_focus_edge else (0.0 if edge.category != "hierarchy" else -0.25))
            draw_items.append((sort_dist, priority, "edge", (edge, cam_pts, is_focus_edge)))

        # Painter's sort: farthest distance first
        draw_items.sort(key=lambda item: (-item[0], item[1]))

        hit_boxes: list[_HitBox] = []
        for _, _, item_type, payload in draw_items:
            if item_type == "edge":
                edge, cam_pts, is_focus_edge = payload
                self._paint_edge(painter, edge, cam_pts, is_focus_edge, w, h)
            else:
                box, center_cam, center_dist = payload
                hit = self._paint_box(painter, box, center_cam, center_dist, w, h, trig)
                if hit is not None:
                    hit_boxes.append(hit)

        # Store front-to-back for hit testing
        hit_boxes.reverse()
        self._hit_boxes = hit_boxes
        self._hit_map = {hb.node_id: hb for hb in hit_boxes}

    def _build_edge_curve(
        self,
        src: _BoxGeometry,
        dst: _BoxGeometry,
        edge: _EdgeRecord,
    ) -> list[tuple[float, float, float]]:
        samples = 14
        if src.node.id == dst.node.id:
            top_y = src.cy + src.hy
            p0 = (src.cx - src.hx * 0.45, top_y, src.cz)
            p1 = (src.cx, top_y + 1.35, src.cz - src.hz * 1.1)
            p2 = (src.cx + src.hx * 0.45, top_y, src.cz)
        else:
            dx = dst.cx - src.cx
            dz = dst.cz - src.cz
            horiz = math.hypot(dx, dz)
            if horiz < 1e-5:
                ux, uz = 1.0, 0.0
            else:
                ux, uz = dx / horiz, dz / horiz

            def _perimeter_t(box: _BoxGeometry, dir_x: float, dir_z: float) -> float:
                tx = (box.hx / abs(dir_x)) if abs(dir_x) > 1e-6 else float("inf")
                tz = (box.hz / abs(dir_z)) if abs(dir_z) > 1e-6 else float("inf")
                return min(tx, tz)

            t_src = _perimeter_t(src, ux, uz)
            t_dst = _perimeter_t(dst, ux, uz)

            y_src = min(src.cy + src.hy * 0.55, 0.55)
            y_dst = min(dst.cy + dst.hy * 0.55, 0.55)
            if edge.category == "hierarchy":
                y_src = 0.14
                y_dst = 0.14

            p0 = (src.cx + ux * (t_src + 0.05), y_src, src.cz + uz * (t_src + 0.05))
            p2 = (dst.cx - ux * (t_dst + 0.09), y_dst, dst.cz - uz * (t_dst + 0.09))

            if edge.category == "hierarchy":
                lift = 0.10 + min(0.35, horiz * 0.03)
            elif edge.category == "residual":
                lift = 0.90 + min(2.8, horiz * 0.22)
            elif edge.category == "missing":
                lift = 0.55 + min(1.8, horiz * 0.14)
            else:
                lift = 0.32 + min(1.85, horiz * 0.12)

            p1 = (
                0.5 * (p0[0] + p2[0]),
                max(y_src, y_dst) + lift,
                0.5 * (p0[2] + p2[2]),
            )

        pts: list[tuple[float, float, float]] = []
        for i in range(samples + 1):
            t = i / samples
            omt = 1.0 - t
            x = omt * omt * p0[0] + 2.0 * omt * t * p1[0] + t * t * p2[0]
            y = omt * omt * p0[1] + 2.0 * omt * t * p1[1] + t * t * p2[1]
            z = omt * omt * p0[2] + 2.0 * omt * t * p1[2] + t * t * p2[2]
            pts.append((x, y, z))
        return pts

    def _paint_edge(
        self,
        painter: QPainter,
        edge: _EdgeRecord,
        cam_pts: list[tuple[float, float, float]],
        is_focus: bool,
        w: float,
        h: float,
    ) -> None:
        screen_pts: list[QPointF] = []
        for cp in cam_pts:
            proj = self._project_camera_point(cp, w, h)
            if proj is None:
                return
            screen_pts.append(QPointF(proj[0], proj[1]))
        if len(screen_pts) < 2:
            return

        has_focus_node = self._selected_id is not None or self._hovered_id is not None
        dimmed = has_focus_node and not is_focus

        if edge.category == "hierarchy":
            color = QColor(EDGE_HIERARCHY)
            style = Qt.PenStyle.DashLine
            width = 1.35 if is_focus else 1.05
            alpha = 210 if is_focus else (65 if dimmed else 135)
        elif edge.category == "residual":
            color = QColor(EDGE_RESIDUAL)
            style = Qt.PenStyle.SolidLine
            width = 2.3 if is_focus else 1.55
            alpha = 245 if is_focus else (75 if dimmed else 185)
        elif edge.category == "missing":
            color = QColor(EDGE_MISSING)
            style = Qt.PenStyle.DotLine
            width = 2.1 if is_focus else 1.45
            alpha = 235 if is_focus else (75 if dimmed else 185)
        elif edge.category == "control":
            color = QColor(EDGE_CONTROL)
            style = Qt.PenStyle.DashDotLine
            width = 1.9 if is_focus else 1.35
            alpha = 230 if is_focus else (70 if dimmed else 165)
        else:
            color = QColor(EDGE_DATAFLOW)
            style = Qt.PenStyle.SolidLine
            width = 2.35 if is_focus else 1.55
            alpha = 248 if is_focus else (72 if dimmed else 190)

        color.setAlpha(alpha)

        path = QPainterPath(screen_pts[0])
        for pt in screen_pts[1:]:
            path.lineTo(pt)

        if is_focus:
            glow = QColor(color)
            glow.setAlpha(68)
            painter.setPen(QPen(glow, width + 3.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(path)

        pen = QPen(color, width, style, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(path)

        end_pt = screen_pts[-1]
        prev_pt = screen_pts[-2]
        tx = end_pt.x() - prev_pt.x()
        ty = end_pt.y() - prev_pt.y()
        t_len = math.hypot(tx, ty)

        if edge.category == "hierarchy":
            # Binding hierarchy uses a terminal dot instead of a dataflow arrow
            r = 3.1 if is_focus else 2.4
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)
            painter.drawEllipse(end_pt, r, r)
        elif t_len > 1e-3:
            ux, uy = tx / t_len, ty / t_len
            px, py = -uy, ux
            arrow_len = _clamp(6.8 + self._zoom * 1.4, 6.2, 10.5)
            arrow_half_w = arrow_len * 0.44
            base = QPointF(end_pt.x() - ux * arrow_len, end_pt.y() - uy * arrow_len)
            left = QPointF(base.x() + px * arrow_half_w, base.y() + py * arrow_half_w)
            right = QPointF(base.x() - px * arrow_half_w, base.y() - py * arrow_half_w)
            arrow_poly = QPolygonF([end_pt, left, right])
            if edge.category == "control":
                painter.setPen(QPen(color, 1.3))
                painter.setBrush(BG_COLOR)
            else:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(color)
            painter.drawPolygon(arrow_poly)

        if edge.category == "missing":
            mid = screen_pts[len(screen_pts) // 2]
            diamond = QPolygonF(
                [
                    QPointF(mid.x(), mid.y() - 4.0),
                    QPointF(mid.x() + 4.0, mid.y()),
                    QPointF(mid.x(), mid.y() + 4.0),
                    QPointF(mid.x() - 4.0, mid.y()),
                ]
            )
            painter.setPen(QPen(color, 1.2))
            painter.setBrush(BG_COLOR)
            painter.drawPolygon(diamond)

    def _paint_box(
        self,
        painter: QPainter,
        box: _BoxGeometry,
        center_cam: tuple[float, float, float],
        center_dist: float,
        w: float,
        h: float,
        trig: tuple[float, float, float, float],
    ) -> _HitBox | None:
        corners_world = self._box_world_corners(box)
        corners_cam = [self._world_to_camera(c, trig) for c in corners_world]
        corners_2d: list[QPointF] = []
        for cp in corners_cam:
            proj = self._project_camera_point(cp, w, h)
            if proj is None:
                return None
            corners_2d.append(QPointF(proj[0], proj[1]))

        center_proj = self._project_camera_point(center_cam, w, h)
        top_proj = self._project_point((box.cx, box.cy + box.hy + 0.08, box.cz), w, h, trig)
        if center_proj is None or top_proj is None:
            return None

        is_selected = box.node.id == self._selected_id
        is_hovered = box.node.id == self._hovered_id
        kind_low = box.node.kind.lower()
        is_missing_node = kind_low in ("missing", "unknown", "unresolved", "partial")

        # Directional key light in camera space (upper-front-left)
        lx, ly, lz = -0.38, 0.76, 0.53
        visible_faces: list[tuple[float, QPolygonF, str, float]] = []

        for indices, normal_world, face_name in _BOX_FACES:
            fc_x = 0.25 * sum(corners_cam[i][0] for i in indices)
            fc_y = 0.25 * sum(corners_cam[i][1] for i in indices)
            fc_z = 0.25 * sum(corners_cam[i][2] for i in indices)
            nx, ny, nz = self._rotate_vector(normal_world, trig)
            vx, vy, vz = -fc_x, -fc_y, self._cam_dist - fc_z
            if (nx * vx + ny * vy + nz * vz) <= 0.0:
                continue

            ndotl = max(0.0, nx * lx + ny * ly + nz * lz)
            shade = 0.56 + 0.52 * ndotl
            if face_name == "top":
                shade *= 1.08
            elif face_name == "bottom":
                shade *= 0.72

            face_dist = self._cam_dist - fc_z
            poly = QPolygonF([corners_2d[i] for i in indices])
            visible_faces.append((face_dist, poly, face_name, shade))

        if not visible_faces:
            return None

        # Draw selection halo ring on the floor under the selected box
        if is_selected:
            ring_corners = (
                (box.cx - box.hx * 1.32, box.cy - box.hy + 0.02, box.cz - box.hz * 1.32),
                (box.cx + box.hx * 1.32, box.cy - box.hy + 0.02, box.cz - box.hz * 1.32),
                (box.cx + box.hx * 1.32, box.cy - box.hy + 0.02, box.cz + box.hz * 1.32),
                (box.cx - box.hx * 1.32, box.cy - box.hy + 0.02, box.cz + box.hz * 1.32),
            )
            ring_pts: list[QPointF] = []
            for rc in ring_corners:
                rp = self._project_point(rc, w, h, trig)
                if rp is not None:
                    ring_pts.append(QPointF(rp[0], rp[1]))
            if len(ring_pts) == 4:
                ring_poly = QPolygonF(ring_pts)
                painter.setBrush(QColor(251, 146, 60, 44))
                painter.setPen(QPen(ORANGE_BRIGHT, 2.0))
                painter.drawPolygon(ring_poly)

        visible_faces.sort(key=lambda item: -item[0])

        # Determine wireframe pen
        if is_selected:
            edge_pen = QPen(QColor("#fed7aa"), 2.1)
        elif is_hovered:
            edge_pen = QPen(TEAL_BRIGHT, 1.7)
        elif is_missing_node:
            edge_pen = QPen(AMBER_MID, 1.35, Qt.PenStyle.DashLine)
        elif box.is_missing_metric:
            edge_pen = QPen(QColor("#6b829e"), 1.05, Qt.PenStyle.DashLine)
        else:
            edge_pen = QPen(QColor(11, 18, 28, 200), 1.0)

        face_polys: list[QPolygonF] = []
        for _, poly, face_name, shade in visible_faces:
            face_polys.append(poly)
            fill = _shade_color(box.base_color, shade)
            if is_selected:
                fill = _lerp_color(fill, QColor("#fff7ed"), 0.16)
            elif is_hovered:
                fill = _lerp_color(fill, QColor("#e6fffa"), 0.10)

            painter.setBrush(QBrush(fill))
            painter.setPen(edge_pen)
            painter.drawPolygon(poly)

            # Diagonal hatch overlay for missing metric values so they never blend with zero values
            if box.is_missing_metric:
                hatch_brush = QBrush(QColor(MISSING_HATCH.red(), MISSING_HATCH.green(), MISSING_HATCH.blue(), 145), Qt.BrushStyle.BDiagPattern)
                painter.setBrush(hatch_brush)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawPolygon(poly)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(edge_pen)
                painter.drawPolygon(poly)

            # Crisp metric highlight cap rim on top face for non-missing values
            if face_name == "top" and not box.is_missing_metric:
                cap_color = _lerp_color(box.base_color, QColor("#ffffff"), 0.35)
                cap_color.setAlpha(155)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(QPen(cap_color, 1.15))
                painter.drawPolygon(poly)

        # Selection outer glow rim
        if is_selected:
            glow_pen = QPen(QColor(251, 146, 60, 120), 4.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(glow_pen)
            for poly in face_polys:
                painter.drawPolygon(poly)
            painter.setPen(QPen(QColor("#ffedd5"), 1.6))
            for poly in face_polys:
                painter.drawPolygon(poly)

        # Estimate screen bounding area for label priority
        xs = [p.x() for p in corners_2d]
        ys = [p.y() for p in corners_2d]
        area = max(1.0, (max(xs) - min(xs)) * (max(ys) - min(ys)))

        return _HitBox(
            node_id=box.node.id,
            depth=center_dist,
            polygons=face_polys,
            center_2d=QPointF(center_proj[0], center_proj[1]),
            top_2d=QPointF(top_proj[0], top_proj[1]),
            screen_area=area,
        )

    def _draw_labels(self, painter: QPainter, w: float, h: float) -> None:
        if not self._hit_boxes:
            return

        font = QFont(self.font())
        font.setPointSizeF(8.5)
        font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(font)
        fm = QFontMetricsF(font)

        # Priority: selected -> hovered -> higher metric / larger on screen / nearer camera
        def _priority_key(hb: _HitBox) -> tuple[int, float, float]:
            if hb.node_id == self._selected_id:
                return (3, 1e9, 0.0)
            if hb.node_id == self._hovered_id:
                return (2, 1e8, 0.0)
            box = self._box_map[hb.node_id]
            norm = box.metric_norm if box.metric_norm is not None else -0.1
            return (1, norm * 100.0 + min(200.0, hb.screen_area * 0.04), -hb.depth)

        ordered = sorted(self._hit_boxes, key=_priority_key, reverse=True)
        placed: list[QRectF] = []

        # Avoid overlapping the bottom-left legend area and top-right HUD
        legend_guard = QRectF(8.0, h - 148.0, 265.0, 142.0)
        hud_guard = QRectF(w - 285.0, 8.0, 278.0, 56.0)

        for hb in ordered:
            box = self._box_map[hb.node_id]
            is_selected = hb.node_id == self._selected_id
            is_hovered = hb.node_id == self._hovered_id
            text = box.node.short_label
            if not text:
                continue

            tw = fm.horizontalAdvance(text)
            th = fm.height()
            pad_x = 6.0
            pad_y = 2.5
            rect_w = tw + pad_x * 2.0
            rect_h = th + pad_y * 2.0

            rx = hb.top_2d.x() - rect_w * 0.5
            ry = hb.top_2d.y() - rect_h - 6.0
            rect = QRectF(rx, ry, rect_w, rect_h)

            if not is_selected and not is_hovered:
                if rect.left() < 6.0 or rect.right() > w - 6.0 or rect.top() < 6.0 or rect.bottom() > h - 6.0:
                    continue
                if rect.intersects(legend_guard) or rect.intersects(hud_guard):
                    continue
                if any(rect.adjusted(-3.0, -2.0, 3.0, 2.0).intersects(prev) for prev in placed):
                    continue
            else:
                # Clamp selected/hovered label safely inside viewport
                dx = 0.0
                dy = 0.0
                if rect.left() < 8.0:
                    dx = 8.0 - rect.left()
                elif rect.right() > w - 8.0:
                    dx = (w - 8.0) - rect.right()
                if rect.top() < 8.0:
                    dy = 8.0 - rect.top()
                elif rect.bottom() > h - 8.0:
                    dy = (h - 8.0) - rect.bottom()
                rect.translate(dx, dy)

            placed.append(rect)

            if is_selected:
                bg = QColor(36, 24, 16, 236)
                border = ORANGE_BRIGHT
                fg = QColor("#fff7ed")
            elif is_hovered:
                bg = QColor(14, 34, 42, 234)
                border = TEAL_BRIGHT
                fg = QColor("#f0fdfa")
            else:
                bg = QColor(14, 21, 31, 204)
                border = QColor(49, 71, 96, 175)
                fg = TEXT_PRIMARY

            painter.setBrush(bg)
            painter.setPen(QPen(border, 1.35 if (is_selected or is_hovered) else 0.9))
            painter.drawRoundedRect(rect, 4.0, 4.0)

            painter.setPen(fg)
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)

    def _draw_empty_state(self, painter: QPainter, w: float, h: float) -> None:
        font = QFont(self.font())
        font.setPointSizeF(11.0)
        font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(font)
        painter.setPen(TEXT_SECONDARY)
        painter.drawText(
            QRectF(0.0, h * 0.42, w, 28.0),
            Qt.AlignmentFlag.AlignCenter,
            "No visible architecture nodes",
        )
        sub_font = QFont(self.font())
        sub_font.setPointSizeF(9.0)
        painter.setFont(sub_font)
        painter.setPen(TEXT_MUTED)
        painter.drawText(
            QRectF(0.0, h * 0.42 + 26.0, w, 24.0),
            Qt.AlignmentFlag.AlignCenter,
            "Load a model graph or adjust active filters to inspect structure.",
        )

    def _draw_legend(self, painter: QPainter, w: float, h: float) -> None:
        # Determine compact edge items to display
        edge_rows: list[tuple[str, str, QColor, Qt.PenStyle]] = [
            ("dataflow", "Dataflow", EDGE_DATAFLOW, Qt.PenStyle.SolidLine),
            ("hierarchy", "Hierarchy / Binding", EDGE_HIERARCHY, Qt.PenStyle.DashLine),
        ]
        if "residual" in self._active_edge_categories:
            edge_rows.append(("residual", "Residual / Skip", EDGE_RESIDUAL, Qt.PenStyle.SolidLine))
        if "missing" in self._active_edge_categories:
            edge_rows.append(("missing", "Missing / Partial", EDGE_MISSING, Qt.PenStyle.DotLine))
        if "control" in self._active_edge_categories:
            edge_rows.append(("control", "Control", EDGE_CONTROL, Qt.PenStyle.DashDotLine))

        card_w = min(248.0, max(190.0, w - 28.0))
        edge_cols = 2
        edge_row_count = int(math.ceil(len(edge_rows) / edge_cols))
        card_h = 88.0 + edge_row_count * 17.0
        card_x = 12.0
        card_y = max(12.0, h - card_h - 12.0)
        card = QRectF(card_x, card_y, card_w, card_h)

        painter.setBrush(PANEL_BG)
        painter.setPen(QPen(PANEL_BORDER, 1.0))
        painter.drawRoundedRect(card, 7.0, 7.0)

        # Metric title
        title_font = QFont(self.font())
        title_font.setPointSizeF(8.5)
        title_font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(title_font)
        painter.setPen(TEXT_PRIMARY)
        title = METRIC_TITLES.get(self._metric, self._metric.title())
        if self._metric_is_log:
            title = f"{title} · log"
        painter.drawText(QRectF(card_x + 10.0, card_y + 7.0, card_w - 20.0, 16.0), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, title)

        # Continuous heat gradient bar
        bar_x = card_x + 10.0
        bar_y = card_y + 26.0
        bar_w = card_w - 20.0
        bar_h = 10.0
        bar_rect = QRectF(bar_x, bar_y, bar_w, bar_h)

        grad = QLinearGradient(bar_x, bar_y, bar_x + bar_w, bar_y)
        grad.setColorAt(0.00, QColor("#125d6b"))
        grad.setColorAt(0.35, QColor("#17a89c"))
        grad.setColorAt(0.62, QColor("#2dd4bf"))
        grad.setColorAt(0.80, QColor("#f59e0b"))
        grad.setColorAt(1.00, QColor("#f97316"))
        painter.setBrush(QBrush(grad))
        painter.setPen(QPen(QColor(255, 255, 255, 45), 0.8))
        painter.drawRoundedRect(bar_rect, 3.0, 3.0)

        # Min / Max labels
        small_font = QFont(self.font())
        small_font.setPointSizeF(7.6)
        painter.setFont(small_font)
        painter.setPen(TEXT_SECONDARY)
        if self._metric_min is not None and self._metric_max is not None:
            min_text = _format_metric(self._metric, self._metric_min)
            max_text = _format_metric(self._metric, self._metric_max)
            painter.drawText(QRectF(bar_x, bar_y + 12.0, bar_w * 0.5, 14.0), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, min_text)
            painter.drawText(QRectF(bar_x + bar_w * 0.5, bar_y + 12.0, bar_w * 0.5, 14.0), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, max_text)
        else:
            painter.setPen(TEXT_MUTED)
            painter.drawText(QRectF(bar_x, bar_y + 12.0, bar_w, 14.0), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, "No declared/measured values")

        # Missing value swatch (always shown)
        miss_y = bar_y + 30.0
        swatch = QRectF(bar_x, miss_y + 1.5, 16.0, 10.0)
        painter.setBrush(MISSING_FILL)
        painter.setPen(QPen(QColor("#7d93b0"), 0.9, Qt.PenStyle.DashLine))
        painter.drawRoundedRect(swatch, 2.0, 2.0)
        painter.setBrush(QBrush(QColor(MISSING_HATCH.red(), MISSING_HATCH.green(), MISSING_HATCH.blue(), 170), Qt.BrushStyle.BDiagPattern))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(swatch, 2.0, 2.0)

        miss_label = f"Missing ({self._missing_count})" if self._missing_count > 0 else "Missing / N/A"
        painter.setPen(TEXT_SECONDARY)
        painter.drawText(QRectF(bar_x + 22.0, miss_y, bar_w - 22.0, 14.0), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, miss_label)

        # Divider
        div_y = miss_y + 18.0
        painter.setPen(QPen(QColor(46, 68, 94, 140), 0.9))
        painter.drawLine(QPointF(bar_x, div_y), QPointF(bar_x + bar_w, div_y))

        # Edge type key
        col_w = bar_w / edge_cols
        for idx, (cat, label, col, pen_style) in enumerate(edge_rows):
            r = idx // edge_cols
            c = idx % edge_cols
            ex = bar_x + c * col_w
            ey = div_y + 6.0 + r * 17.0
            line_y = ey + 6.0

            painter.setPen(QPen(col, 1.6, pen_style))
            painter.drawLine(QPointF(ex, line_y), QPointF(ex + 16.0, line_y))
            if cat == "hierarchy":
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(col)
                painter.drawEllipse(QPointF(ex + 16.0, line_y), 2.3, 2.3)
            else:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(col)
                painter.drawPolygon(
                    QPolygonF(
                        [
                            QPointF(ex + 18.0, line_y),
                            QPointF(ex + 13.0, line_y - 2.8),
                            QPointF(ex + 13.0, line_y + 2.8),
                        ]
                    )
                )

            painter.setPen(TEXT_SECONDARY)
            painter.drawText(
                QRectF(ex + 22.0, ey, col_w - 24.0, 14.0),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                label,
            )

    def _draw_hud(self, painter: QPainter, w: float, h: float) -> None:
        # Compact top-right camera & graph summary pill
        small_font = QFont(self.font())
        small_font.setPointSizeF(7.8)
        painter.setFont(small_font)
        fm = QFontMetricsF(small_font)

        stats_text = (
            f"{len(self._nodes)} nodes · {len(self._edges)} edges · "
            f"yaw {self._yaw:.0f}° pitch {self._pitch:.0f}° ×{self._zoom:.2f}"
        )
        hint_text = "Drag: Orbit · Wheel: Zoom · Arrows/N/P: Select · F: Fit · R: Reset"
        pill_w = min(w - 24.0, max(fm.horizontalAdvance(stats_text), fm.horizontalAdvance(hint_text)) + 20.0)
        pill_h = 38.0
        pill = QRectF(w - pill_w - 12.0, 12.0, pill_w, pill_h)

        painter.setBrush(PANEL_BG)
        painter.setPen(QPen(PANEL_BORDER, 1.0))
        painter.drawRoundedRect(pill, 6.0, 6.0)

        painter.setPen(TEXT_PRIMARY)
        painter.drawText(
            QRectF(pill.left() + 10.0, pill.top() + 4.0, pill_w - 20.0, 15.0),
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            stats_text,
        )
        painter.setPen(TEXT_MUTED)
        painter.drawText(
            QRectF(pill.left() + 10.0, pill.top() + 19.0, pill_w - 20.0, 15.0),
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            hint_text,
        )

        # Compact top-left focus readout for hovered or selected node
        focus_id = self._hovered_id or self._selected_id
        if focus_id and focus_id in self._box_map:
            box = self._box_map[focus_id]
            node = box.node
            metric_str = _format_metric(self._metric, box.metric_value)
            meta_parts = [node.kind, f"{self._metric}: {metric_str}"]
            if node.dtype:
                meta_parts.append(node.dtype)
            if node.shape:
                shape_txt = "×".join(str(d) for d in node.shape)
                meta_parts.append(f"[{shape_txt}]")
            line1 = node.label if len(node.label) <= 44 else _shorten_label(node.label, 44)
            line2 = " · ".join(meta_parts)

            title_font = QFont(self.font())
            title_font.setPointSizeF(8.3)
            title_font.setWeight(QFont.Weight.DemiBold)
            fm1 = QFontMetricsF(title_font)

            box_w = min(w - pill_w - 36.0, max(fm1.horizontalAdvance(line1), fm.horizontalAdvance(line2)) + 20.0)
            if box_w >= 130.0:
                info_rect = QRectF(12.0, 12.0, box_w, 38.0)
                accent = ORANGE_BRIGHT if focus_id == self._selected_id else TEAL_BRIGHT
                painter.setBrush(PANEL_BG)
                painter.setPen(QPen(accent, 1.15))
                painter.drawRoundedRect(info_rect, 6.0, 6.0)

                painter.setFont(title_font)
                painter.setPen(TEXT_PRIMARY)
                painter.drawText(
                    QRectF(info_rect.left() + 10.0, info_rect.top() + 4.0, box_w - 20.0, 15.0),
                    Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                    line1,
                )
                painter.setFont(small_font)
                painter.setPen(TEXT_SECONDARY)
                painter.drawText(
                    QRectF(info_rect.left() + 10.0, info_rect.top() + 19.0, box_w - 20.0, 15.0),
                    Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                    line2,
                )

    # ------------------------------------------------------------------
    # Hit Testing & Interaction Events
    # ------------------------------------------------------------------
    def _hit_test(self, pos: QPointF) -> str | None:
        # _hit_boxes is stored front-to-back
        for hb in self._hit_boxes:
            for poly in hb.polygons:
                if poly.containsPoint(pos, Qt.FillRule.OddEvenFill):
                    return hb.node_id
        return None

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        pos = event.position()
        self._press_pos = pos
        self._last_pos = pos
        self._drag_moved = False

        if event.button() == Qt.MouseButton.LeftButton:
            if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                self._drag_mode = "pan"
            else:
                self._drag_mode = "orbit"
            event.accept()
            return
        if event.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            self._drag_mode = "pan"
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        if self._drag_mode is not None and self._last_pos is not None:
            dx = pos.x() - self._last_pos.x()
            dy = pos.y() - self._last_pos.y()
            if self._press_pos is not None:
                if math.hypot(pos.x() - self._press_pos.x(), pos.y() - self._press_pos.y()) > 4.0:
                    self._drag_moved = True

            if self._drag_mode == "orbit":
                self._yaw = (self._yaw + dx * 0.45) % 360.0
                if self._yaw > 180.0:
                    self._yaw -= 360.0
                self._pitch = _clamp(self._pitch + dy * 0.45, MIN_PITCH, MAX_PITCH)
            elif self._drag_mode == "pan":
                self._pan_x += dx
                self._pan_y += dy

            self._last_pos = pos
            self.update()
            event.accept()
            return

        hit_id = self._hit_test(pos)
        if hit_id != self._hovered_id:
            self._hovered_id = hit_id
            self.setCursor(Qt.CursorShape.PointingHandCursor if hit_id else Qt.CursorShape.ArrowCursor)
            self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        was_orbit = self._drag_mode == "orbit"
        moved = self._drag_moved
        self._drag_mode = None
        self._press_pos = None
        self._last_pos = None
        self._drag_moved = False

        if event.button() == Qt.MouseButton.LeftButton and was_orbit and not moved:
            hit_id = self._hit_test(pos)
            if hit_id is not None:
                self._selected_id = hit_id
                self.update()
                self.selected.emit(hit_id)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            hit_id = self._hit_test(event.position())
            if hit_id is None:
                self.fit()
            else:
                self._selected_id = hit_id
                self.update()
                self.selected.emit(hit_id)
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        if delta == 0:
            delta = event.pixelDelta().y()
        if delta == 0:
            return
        factor = math.pow(1.0016, delta)
        self._zoom = _clamp(self._zoom * factor, MIN_ZOOM, MAX_ZOOM)
        self.update()
        event.accept()

    def leaveEvent(self, event: Any) -> None:
        if self._hovered_id is not None:
            self._hovered_id = None
            self.setCursor(Qt.CursorShape.ArrowCursor)
            self.update()
        super().leaveEvent(event)

    # ------------------------------------------------------------------
    # Keyboard Navigation
    # ------------------------------------------------------------------
    def _ensure_hit_cache(self) -> None:
        if self._hit_map or not self._boxes:
            return
        w = float(self.width() if self.width() > 20 else self.sizeHint().width())
        h = float(self.height() if self.height() > 20 else self.sizeHint().height())
        trig = self._camera_trig()
        temp_hits: list[_HitBox] = []
        for box in self._boxes:
            proj = self._project_point((box.cx, box.cy, box.cz), w, h, trig)
            top = self._project_point((box.cx, box.cy + box.hy, box.cz), w, h, trig)
            if proj is None or top is None:
                continue
            temp_hits.append(
                _HitBox(
                    node_id=box.node.id,
                    depth=proj[2],
                    polygons=[],
                    center_2d=QPointF(proj[0], proj[1]),
                    top_2d=QPointF(top[0], top[1]),
                    screen_area=1.0,
                )
            )
        self._hit_boxes = temp_hits
        self._hit_map = {hb.node_id: hb for hb in temp_hits}

    def _select_spatial_neighbor(self, dir_x: float, dir_y: float) -> None:
        if not self._nodes:
            return
        self._ensure_hit_cache()
        if not self._hit_map:
            target = self._nodes[0].id
            self._selected_id = target
            self.update()
            self.selected.emit(target)
            return

        if self._selected_id is None or self._selected_id not in self._hit_map:
            # Start from the node closest to the viewport center
            w = float(self.width() if self.width() > 20 else self.sizeHint().width())
            h = float(self.height() if self.height() > 20 else self.sizeHint().height())
            best = min(
                self._hit_map.values(),
                key=lambda hb: math.hypot(hb.center_2d.x() - w * 0.5, hb.center_2d.y() - h * 0.5),
            )
            self._selected_id = best.node_id
            self.update()
            self.selected.emit(best.node_id)
            return

        origin = self._hit_map[self._selected_id].center_2d
        best_id: str | None = None
        best_score = float("inf")
        for nid, hb in self._hit_map.items():
            if nid == self._selected_id:
                continue
            vx = hb.center_2d.x() - origin.x()
            vy = hb.center_2d.y() - origin.y()
            along = vx * dir_x + vy * dir_y
            if along <= 1.0:
                continue
            perp = abs(-vx * dir_y + vy * dir_x)
            score = along + 2.2 * perp
            if score < best_score:
                best_score = score
                best_id = nid

        if best_id is not None:
            self._selected_id = best_id
            self.update()
            self.selected.emit(best_id)

    def _cycle_selection(self, step: int) -> None:
        if not self._nodes:
            return
        ids = [n.id for n in self._nodes]
        if self._selected_id not in self._node_map:
            nxt = ids[0] if step >= 0 else ids[-1]
        else:
            idx = ids.index(self._selected_id)
            nxt = ids[(idx + step) % len(ids)]
        self._selected_id = nxt
        self.update()
        self.selected.emit(nxt)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        key = event.key()
        mods = event.modifiers()
        orbit_mod = bool(mods & (Qt.KeyboardModifier.ShiftModifier | Qt.KeyboardModifier.ControlModifier))

        if key == Qt.Key.Key_F:
            self.fit()
            event.accept()
            return
        if key in (Qt.Key.Key_R, Qt.Key.Key_0, Qt.Key.Key_Home):
            self.reset()
            event.accept()
            return
        if key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            self._zoom = _clamp(self._zoom * 1.18, MIN_ZOOM, MAX_ZOOM)
            self.update()
            event.accept()
            return
        if key in (Qt.Key.Key_Minus, Qt.Key.Key_Underscore):
            self._zoom = _clamp(self._zoom / 1.18, MIN_ZOOM, MAX_ZOOM)
            self.update()
            event.accept()
            return
        if key == Qt.Key.Key_Escape:
            if self._selected_id is not None:
                self._selected_id = None
                self.update()
            event.accept()
            return

        # Camera orbit keys (WASD or Shift/Ctrl + Arrows)
        if key == Qt.Key.Key_A or (key == Qt.Key.Key_Left and orbit_mod):
            self._yaw = ((self._yaw - 10.0 + 180.0) % 360.0) - 180.0
            self.update()
            event.accept()
            return
        if key == Qt.Key.Key_D or (key == Qt.Key.Key_Right and orbit_mod):
            self._yaw = ((self._yaw + 10.0 + 180.0) % 360.0) - 180.0
            self.update()
            event.accept()
            return
        if key == Qt.Key.Key_W or (key == Qt.Key.Key_Up and orbit_mod):
            self._pitch = _clamp(self._pitch + 8.0, MIN_PITCH, MAX_PITCH)
            self.update()
            event.accept()
            return
        if key == Qt.Key.Key_S or (key == Qt.Key.Key_Down and orbit_mod):
            self._pitch = _clamp(self._pitch - 8.0, MIN_PITCH, MAX_PITCH)
            self.update()
            event.accept()
            return

        # Spatial node navigation with arrow keys
        if key == Qt.Key.Key_Left:
            self._select_spatial_neighbor(-1.0, 0.0)
            event.accept()
            return
        if key == Qt.Key.Key_Right:
            self._select_spatial_neighbor(1.0, 0.0)
            event.accept()
            return
        if key == Qt.Key.Key_Up:
            self._select_spatial_neighbor(0.0, -1.0)
            event.accept()
            return
        if key == Qt.Key.Key_Down:
            self._select_spatial_neighbor(0.0, 1.0)
            event.accept()
            return

        # Cyclic node selection
        if key in (Qt.Key.Key_N, Qt.Key.Key_BracketRight):
            self._cycle_selection(1)
            event.accept()
            return
        if key in (Qt.Key.Key_P, Qt.Key.Key_BracketLeft):
            self._cycle_selection(-1)
            event.accept()
            return

        super().keyPressEvent(event)
