"""Interactive directed causal attribution graph widget for PySide6."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import html
import math
import re
from typing import Any

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetrics,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
    QTextOption,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTextBrowser,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

__all__ = ["Plot", "control_example"]

_OUTPUT_ID = "out"
_MIN_NODES = 1
_MAX_NODES = 64
_DEFAULT_TOP = 8
_VALID_NODE_KINDS = frozenset({"head", "mlp"})
_VALID_EDGE_KINDS = frozenset({"direct", "interaction"})
_VALID_SIGNS = frozenset({"all", "positive", "negative"})
_VALID_CONTROL_KEYS = frozenset({"node", "sign", "threshold", "top", "zoom", "pan"})

_INTERACTION_NOTE = (
    "Interaction edges report signed joint ablation excess "
    "(joint removal minus sum of individual removals); they reflect "
    "functional dependencies, not proof of direct physical connections."
)

_BG_OUTER = "#0E1117"
_BG_CANVAS = "#12161F"
_BG_BAND_ALT = "#161C27"
_BG_PANEL = "#151A24"
_BG_CONTROL = "#1B2230"
_BG_CONTROL_HOVER = "#242E40"
_BORDER = "#273144"
_BORDER_SUBTLE = "#1E2636"
_TEXT_PRIMARY = "#E8EEF7"
_TEXT_SECONDARY = "#9AA8BE"
_TEXT_MUTED = "#6E7D95"

_TEAL = "#2DD4BF"
_TEAL_TINT = "#142D2E"
_GOLD = "#F5B749"
_GOLD_TINT = "#2E2414"
_NEUTRAL = "#7B8AA0"
_SELECT_RING = "#F8FAFC"


def _sans_font(point_size: float, weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
    font = QFont()
    font.setFamilies(["Inter", "SF Pro Text", "Helvetica Neue", "Segoe UI", "DejaVu Sans"])
    font.setStyleHint(QFont.StyleHint.SansSerif)
    font.setPointSizeF(point_size)
    font.setWeight(weight)
    return font


def _natural_sort_key(text: str) -> tuple[Any, ...]:
    parts = re.split(r"(\d+)", text)
    return tuple(int(p) if p.isdigit() else p.lower() for p in parts)


def _require_nonempty_str(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _require_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer")
    return int(value)


def _require_finite_float(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field} must be finite")
    return result


def _passes_filter(value: float, sign: str, threshold: float) -> bool:
    if abs(value) < threshold:
        return False
    if sign == "positive":
        return value > 0.0
    if sign == "negative":
        return value < 0.0
    return True


def _format_signed(value: float, decimals: int = 3) -> str:
    if abs(value) < 0.5 * (10.0 ** (-decimals)):
        return f"{0.0:+.{decimals}f}"
    return f"{value:+.{decimals}f}"


def _sign_hex(value: float) -> str:
    if value > 0.0:
        return _TEAL
    if value < 0.0:
        return _GOLD
    return _NEUTRAL


def _sign_color(value: float) -> QColor:
    return QColor(_sign_hex(value))


@dataclass(frozen=True)
class _NodeData:
    id: str
    label: str
    layer: int
    kind: str
    effect: float
    ablated: float


@dataclass(frozen=True)
class _EdgeData:
    source: str
    target: str
    effect: float
    kind: str
    joint: float


@dataclass(frozen=True)
class _AttributionData:
    baseline: float
    target: int
    foil: int
    position: int
    identity_error: float
    nodes: tuple[_NodeData, ...]
    edges: tuple[_EdgeData, ...]
    node_map: Mapping[str, _NodeData]
    rank_map: Mapping[str, int]


@dataclass(frozen=True)
class _FilterState:
    node: str = _OUTPUT_ID
    sign: str = "all"
    threshold: float = 0.0
    top: int = _DEFAULT_TOP


@dataclass(frozen=True)
class _GraphSnapshot:
    visible_nodes: tuple[_NodeData, ...]
    visible_node_ids: frozenset[str]
    visible_edges: tuple[_EdgeData, ...]
    highlighted_nodes: frozenset[str]
    highlighted_edges: frozenset[int]
    max_node_abs: float
    max_edge_abs: float


def _parse_attribution_data(data: Any) -> _AttributionData:
    if not isinstance(data, Mapping):
        raise ValueError("data must be a JSON-like mapping")

    required_top = (
        "baseline",
        "target",
        "foil",
        "position",
        "identity_error",
        "nodes",
        "edges",
    )
    missing = [key for key in required_top if key not in data]
    if missing:
        raise ValueError(f"Missing required data key(s): {', '.join(missing)}")

    baseline = _require_finite_float(data["baseline"], "baseline")
    target = _require_int(data["target"], "target")
    foil = _require_int(data["foil"], "foil")
    position = _require_int(data["position"], "position")
    identity_error = _require_finite_float(data["identity_error"], "identity_error")

    raw_nodes = data["nodes"]
    if not isinstance(raw_nodes, list):
        raise ValueError("nodes must be a list")
    if not (_MIN_NODES <= len(raw_nodes) <= _MAX_NODES):
        raise ValueError(f"nodes must contain between {_MIN_NODES} and {_MAX_NODES} items")

    parsed_nodes: list[_NodeData] = []
    node_map: dict[str, _NodeData] = {}
    for idx, item in enumerate(raw_nodes):
        if not isinstance(item, Mapping):
            raise ValueError(f"nodes[{idx}] must be a mapping")
        for key in ("id", "label", "layer", "kind", "effect", "ablated"):
            if key not in item:
                raise ValueError(f"nodes[{idx}] missing required key '{key}'")
        node_id = _require_nonempty_str(item["id"], f"nodes[{idx}].id")
        if node_id == _OUTPUT_ID:
            raise ValueError("nodes must not include the special output destination 'out'")
        if node_id in node_map:
            raise ValueError(f"Duplicate node id: {node_id!r}")
        label = _require_nonempty_str(item["label"], f"nodes[{idx}].label")
        layer = _require_int(item["layer"], f"nodes[{idx}].layer")
        if layer < 0:
            raise ValueError(f"nodes[{idx}].layer must be non-negative")
        kind = _require_nonempty_str(item["kind"], f"nodes[{idx}].kind")
        if kind not in _VALID_NODE_KINDS:
            raise ValueError(f"nodes[{idx}].kind must be one of {sorted(_VALID_NODE_KINDS)}")
        effect = _require_finite_float(item["effect"], f"nodes[{idx}].effect")
        ablated = _require_finite_float(item["ablated"], f"nodes[{idx}].ablated")

        node = _NodeData(
            id=node_id,
            label=label,
            layer=layer,
            kind=kind,
            effect=effect,
            ablated=ablated,
        )
        parsed_nodes.append(node)
        node_map[node_id] = node

    raw_edges = data["edges"]
    if not isinstance(raw_edges, list):
        raise ValueError("edges must be a list")

    parsed_edges: list[_EdgeData] = []
    for idx, item in enumerate(raw_edges):
        if not isinstance(item, Mapping):
            raise ValueError(f"edges[{idx}] must be a mapping")
        for key in ("source", "target", "effect", "kind", "joint"):
            if key not in item:
                raise ValueError(f"edges[{idx}] missing required key '{key}'")
        source = _require_nonempty_str(item["source"], f"edges[{idx}].source")
        target_id = _require_nonempty_str(item["target"], f"edges[{idx}].target")
        kind = _require_nonempty_str(item["kind"], f"edges[{idx}].kind")
        if kind not in _VALID_EDGE_KINDS:
            raise ValueError(f"edges[{idx}].kind must be one of {sorted(_VALID_EDGE_KINDS)}")
        if source not in node_map:
            raise ValueError(f"edges[{idx}].source references unknown node {source!r}")
        if kind == "direct":
            if target_id != _OUTPUT_ID:
                raise ValueError(f"edges[{idx}] direct edge target must be 'out'")
        else:
            if target_id not in node_map:
                raise ValueError(f"edges[{idx}].target references unknown node {target_id!r}")
            if target_id == source:
                raise ValueError(f"edges[{idx}] interaction edge cannot be a self-loop")
            if node_map[source].layer > node_map[target_id].layer:
                raise ValueError(
                    f"edges[{idx}] interaction edge source layer ({node_map[source].layer}) "
                    f"cannot exceed target layer ({node_map[target_id].layer})"
                )
        effect = _require_finite_float(item["effect"], f"edges[{idx}].effect")
        joint = _require_finite_float(item["joint"], f"edges[{idx}].joint")
        parsed_edges.append(
            _EdgeData(
                source=source,
                target=target_id,
                effect=effect,
                kind=kind,
                joint=joint,
            )
        )

    ranked = sorted(
        parsed_nodes,
        key=lambda n: (-abs(n.effect), n.layer, 0 if n.kind == "head" else 1, _natural_sort_key(n.id)),
    )
    rank_map = {node.id: i + 1 for i, node in enumerate(ranked)}

    return _AttributionData(
        baseline=baseline,
        target=target,
        foil=foil,
        position=position,
        identity_error=identity_error,
        nodes=tuple(parsed_nodes),
        edges=tuple(parsed_edges),
        node_map=node_map,
        rank_map=rank_map,
    )


def _structural_node_key(node: _NodeData) -> tuple[Any, ...]:
    return (node.layer, 0 if node.kind == "head" else 1, _natural_sort_key(node.label), node.id)


def _compute_snapshot(data: _AttributionData | None, state: _FilterState) -> _GraphSnapshot:
    if data is None:
        return _GraphSnapshot(
            visible_nodes=(),
            visible_node_ids=frozenset(),
            visible_edges=(),
            highlighted_nodes=frozenset({_OUTPUT_ID}),
            highlighted_edges=frozenset(),
            max_node_abs=1.0,
            max_edge_abs=1.0,
        )

    passing_edges = [e for e in data.edges if _passes_filter(e.effect, state.sign, state.threshold)]

    best_edge_for_node: dict[str, float] = {}
    for edge in passing_edges:
        mag = abs(edge.effect)
        if mag > best_edge_for_node.get(edge.source, -1.0):
            best_edge_for_node[edge.source] = mag
        if edge.target != _OUTPUT_ID and mag > best_edge_for_node.get(edge.target, -1.0):
            best_edge_for_node[edge.target] = mag

    qualifying_scores: dict[str, float] = {}
    for node in data.nodes:
        node_passes = _passes_filter(node.effect, state.sign, state.threshold)
        edge_score = best_edge_for_node.get(node.id, -1.0)
        if node_passes or edge_score >= 0.0:
            score = max(abs(node.effect) if node_passes else 0.0, max(edge_score, 0.0))
            qualifying_scores[node.id] = score

    chosen_ids: list[str] = []
    chosen_set: set[str] = set()

    if state.node != _OUTPUT_ID and state.node in data.node_map:
        selected_id = state.node
        chosen_ids.append(selected_id)
        chosen_set.add(selected_id)

        neighbor_strength: dict[str, float] = {}
        for edge in passing_edges:
            if edge.kind != "interaction":
                continue
            if edge.source == selected_id and edge.target != selected_id:
                neighbor_strength[edge.target] = max(
                    neighbor_strength.get(edge.target, 0.0), abs(edge.effect)
                )
            elif edge.target == selected_id and edge.source != selected_id:
                neighbor_strength[edge.source] = max(
                    neighbor_strength.get(edge.source, 0.0), abs(edge.effect)
                )

        ordered_neighbors = sorted(
            neighbor_strength.keys(),
            key=lambda nid: (
                -neighbor_strength[nid],
                -abs(data.node_map[nid].effect),
                data.node_map[nid].layer,
                _natural_sort_key(nid),
            ),
        )
        for nid in ordered_neighbors:
            if len(chosen_ids) >= state.top:
                break
            if nid not in chosen_set:
                chosen_ids.append(nid)
                chosen_set.add(nid)

    remaining = sorted(
        (nid for nid in qualifying_scores if nid not in chosen_set),
        key=lambda nid: (
            -qualifying_scores[nid],
            -abs(data.node_map[nid].effect),
            data.node_map[nid].layer,
            _natural_sort_key(nid),
        ),
    )
    for nid in remaining:
        if len(chosen_ids) >= state.top:
            break
        chosen_ids.append(nid)
        chosen_set.add(nid)

    visible_nodes = tuple(sorted((data.node_map[nid] for nid in chosen_ids), key=_structural_node_key))
    visible_node_ids = frozenset(n.id for n in visible_nodes)

    visible_edges = tuple(
        edge
        for edge in passing_edges
        if edge.source in visible_node_ids
        and (edge.target == _OUTPUT_ID or edge.target in visible_node_ids)
    )

    highlighted_nodes: set[str] = {state.node}
    highlighted_edges: set[int] = set()
    if state.node == _OUTPUT_ID:
        for idx, edge in enumerate(visible_edges):
            if edge.target == _OUTPUT_ID:
                highlighted_edges.add(idx)
                highlighted_nodes.add(edge.source)
    else:
        for idx, edge in enumerate(visible_edges):
            if edge.source == state.node or edge.target == state.node:
                highlighted_edges.add(idx)
                highlighted_nodes.add(edge.source)
                highlighted_nodes.add(edge.target)

    max_node_abs = max((abs(n.effect) for n in data.nodes), default=0.0)
    max_edge_abs = max((abs(e.effect) for e in data.edges), default=0.0)

    return _GraphSnapshot(
        visible_nodes=visible_nodes,
        visible_node_ids=visible_node_ids,
        visible_edges=visible_edges,
        highlighted_nodes=frozenset(highlighted_nodes),
        highlighted_edges=frozenset(highlighted_edges),
        max_node_abs=max_node_abs if max_node_abs > 1e-12 else 1.0,
        max_edge_abs=max_edge_abs if max_edge_abs > 1e-12 else 1.0,
    )


def control_example() -> dict[str, Any]:
    """Return an example control settings dictionary accepted by Plot.control()."""
    return {
        "node": _OUTPUT_ID,
        "sign": "all",
        "threshold": 0.0,
        "top": _DEFAULT_TOP, "zoom": 1.0, "pan": [0.,0.],
    }


@dataclass
class _EdgeRenderItem:
    index: int
    edge: _EdgeData
    path: QPainterPath
    tip: QPointF
    tangent: QPointF
    start: QPointF
    label_pos: QPointF
    samples: tuple[QPointF, ...]


class _AttributionCanvas(QWidget):
    """Custom QPainter interactive canvas for directed causal attribution graphs."""

    nodeSelected = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setAccessibleName("Causal Attribution Graph Canvas")
        self.setAccessibleDescription(
            "Directed causal attribution graph ordered by layer. Click nodes to inspect, "
            "scroll to zoom, drag background to pan, or use arrow keys to step across visible nodes."
        )

        self._data: _AttributionData | None = None
        self._state = _FilterState()
        self._snapshot = _compute_snapshot(None, self._state)

        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        self._dragging = False
        self._drag_last = QPointF()
        self._drag_moved = False

        self._hovered_node: str | None = None
        self._hovered_edge: int | None = None

        self._scene_rect = QRectF(0.0, 0.0, 640.0, 420.0)
        self._col_meta: list[tuple[float, float, str]] = []
        self._node_rects: dict[str, QRectF] = {}
        self._edge_items: list[_EdgeRenderItem] = []

    def set_graph(
        self,
        data: _AttributionData | None,
        state: _FilterState,
        snapshot: _GraphSnapshot,
    ) -> None:
        self._data = data
        self._state = state
        self._snapshot = snapshot
        self._hovered_node = None
        self._hovered_edge = None
        self._rebuild_geometry()
        self.update()

    def zoom_in(self) -> None:
        self._set_zoom(self._zoom * 1.18)

    def zoom_out(self) -> None:
        self._set_zoom(self._zoom / 1.18)

    def reset_view(self) -> None:
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        self.update()

    def _set_zoom(self, new_zoom: float, anchor: QPointF | None = None) -> None:
        clamped = max(0.45, min(4.5, new_zoom))
        if abs(clamped - self._zoom) < 1e-4:
            return
        if anchor is not None:
            before = self._screen_to_world(anchor)
            self._zoom = clamped
            after_screen = self._world_to_screen(before)
            self._pan += anchor - after_screen
        else:
            self._zoom = clamped
        self.update()

    def _view_transform(self) -> tuple[float, QPointF]:
        pad = 14.0
        vw = max(1.0, self.width() - 2.0 * pad)
        vh = max(1.0, self.height() - 2.0 * pad)
        sw = max(1.0, self._scene_rect.width())
        sh = max(1.0, self._scene_rect.height())
        base_scale = min(vw / sw, vh / sh)
        scale = base_scale * self._zoom
        cx = self.width() * 0.5 + self._pan.x()
        cy = self.height() * 0.5 + self._pan.y()
        sc = self._scene_rect.center()
        offset = QPointF(cx - sc.x() * scale, cy - sc.y() * scale)
        return scale, offset

    def _world_to_screen(self, pt: QPointF) -> QPointF:
        scale, offset = self._view_transform()
        return QPointF(pt.x() * scale + offset.x(), pt.y() * scale + offset.y())

    def _screen_to_world(self, pt: QPointF) -> QPointF:
        scale, offset = self._view_transform()
        return QPointF((pt.x() - offset.x()) / scale, (pt.y() - offset.y()) / scale)

    def _rebuild_geometry(self) -> None:
        self._col_meta = []
        self._node_rects = {}
        self._edge_items = []

        if self._data is None:
            self._scene_rect = QRectF(0.0, 0.0, 620.0, 380.0)
            return

        layers: dict[int, list[_NodeData]] = {}
        for node in self._snapshot.visible_nodes:
            layers.setdefault(node.layer, []).append(node)
        sorted_layers = sorted(layers.keys())

        node_w = 112.0
        node_h = 56.0
        out_w = 118.0
        out_h = 66.0
        col_gap = 43.0
        row_gap = 59.0
        header_h = 32.0
        pad_x = 16.0
        pad_y = 22.0

        num_comp_cols = len(sorted_layers)
        max_rows = max((len(layers[ly]) for ly in sorted_layers), default=1)
        body_h = max(250.0, max_rows * node_h + max(0, max_rows - 1) * row_gap + 44.0)

        total_w = (
            2.0 * pad_x
            + num_comp_cols * node_w
            + max(0, num_comp_cols) * col_gap
            + out_w
        )
        total_w = max(560.0, total_w)
        total_h = header_h + body_h + pad_y
        self._scene_rect = QRectF(0.0, 0.0, total_w, total_h)

        if num_comp_cols > 0:
            usable_w = total_w - 2.0 * pad_x - out_w - col_gap
            step = usable_w / max(1, num_comp_cols)
            x_cursor = pad_x + step * 0.5
            for idx, layer in enumerate(sorted_layers):
                cx = x_cursor + idx * step
                band_w = min(node_w + 32.0, max(node_w + 14.0, step * 0.86))
                self._col_meta.append((cx, band_w, f"L{layer}"))
                col_nodes = layers[layer]
                col_total_h = len(col_nodes) * node_h + max(0, len(col_nodes) - 1) * row_gap
                y_start = header_h + (body_h - col_total_h) * 0.5
                for r_idx, node in enumerate(col_nodes):
                    top_y = y_start + r_idx * (node_h + row_gap)
                    self._node_rects[node.id] = QRectF(cx - node_w * 0.5, top_y, node_w, node_h)

        out_cx = total_w - pad_x - out_w * 0.5
        self._col_meta.append((out_cx, out_w + 18.0, "OUT"))
        out_y = header_h + (body_h - out_h) * 0.5
        self._node_rects[_OUTPUT_ID] = QRectF(out_cx - out_w * 0.5, out_y, out_w, out_h)

        layer_to_col = {layer: idx for idx, layer in enumerate(sorted_layers)}
        direct_indices = [
            i for i, e in enumerate(self._snapshot.visible_edges) if e.kind == "direct"
        ]
        direct_sorted = sorted(
            direct_indices,
            key=lambda i: self._node_rects[self._snapshot.visible_edges[i].source].center().y(),
        )
        direct_slot = {edge_idx: rank for rank, edge_idx in enumerate(direct_sorted)}
        direct_total = max(1, len(direct_sorted))

        pair_seen: dict[tuple[str, str], int] = {}

        for idx, edge in enumerate(self._snapshot.visible_edges):
            src_rect = self._node_rects.get(edge.source)
            dst_rect = self._node_rects.get(edge.target)
            if src_rect is None or dst_rect is None:
                continue

            pair_key = (edge.source, edge.target)
            dup_index = pair_seen.get(pair_key, 0)
            pair_seen[pair_key] = dup_index + 1

            path = QPainterPath()
            if edge.kind == "direct":
                slot = direct_slot.get(idx, 0)
                frac = 0.5 if direct_total == 1 else slot / (direct_total - 1)
                target_y = dst_rect.top() + 10.0 + frac * (dst_rect.height() - 20.0)
                start = QPointF(src_rect.right(), src_rect.center().y())
                end = QPointF(dst_rect.left() - 2.0, target_y)
                dx = max(28.0, (end.x() - start.x()) * 0.45)
                c1 = QPointF(start.x() + dx, start.y())
                c2 = QPointF(end.x() - dx * 0.85, end.y())
                path.moveTo(start)
                path.cubicTo(c1, c2, end)
            else:
                src_node = self._data.node_map[edge.source]
                dst_node = self._data.node_map[edge.target]
                src_col = layer_to_col.get(src_node.layer, 0)
                dst_col = layer_to_col.get(dst_node.layer, 0)
                col_span = dst_col - src_col

                if col_span == 0:
                    start = QPointF(src_rect.right() - 2.0, src_rect.center().y())
                    end = QPointF(dst_rect.right() - 2.0, dst_rect.center().y())
                    bow = 32.0 + 14.0 * dup_index + min(26.0, abs(end.y() - start.y()) * 0.16)
                    c1 = QPointF(start.x() + bow, start.y())
                    c2 = QPointF(end.x() + bow, end.y())
                    path.moveTo(start)
                    path.cubicTo(c1, c2, end)
                else:
                    start = QPointF(src_rect.right(), src_rect.center().y())
                    end = QPointF(dst_rect.left() - 2.0, dst_rect.center().y())
                    mid_y = 0.5 * (start.y() + end.y())
                    scene_mid_y = header_h + body_h * 0.5
                    direction = -1.0 if mid_y <= scene_mid_y else 1.0
                    if dup_index % 2 == 1:
                        direction *= -1.0
                    arch = (24.0 + 18.0 * max(0, col_span - 1) + 12.0 * dup_index) * direction
                    dx = max(26.0, (end.x() - start.x()) * 0.36)
                    c1 = QPointF(start.x() + dx, start.y() + arch)
                    c2 = QPointF(end.x() - dx, end.y() + arch)
                    path.moveTo(start)
                    path.cubicTo(c1, c2, end)

            samples = tuple(path.pointAtPercent(step / 20.0) for step in range(21))
            tip = path.pointAtPercent(1.0)
            prev_pt = path.pointAtPercent(0.95)
            tangent = QPointF(tip.x() - prev_pt.x(), tip.y() - prev_pt.y())
            label_pos = path.pointAtPercent(0.5)
            self._edge_items.append(
                _EdgeRenderItem(
                    index=idx,
                    edge=edge,
                    path=path,
                    tip=tip,
                    tangent=tangent,
                    start=samples[0],
                    label_pos=label_pos,
                    samples=samples,
                )
            )

    def _hit_test_node(self, world_pt: QPointF) -> str | None:
        for node_id in reversed(list(self._node_rects.keys())):
            if self._node_rects[node_id].contains(world_pt):
                return node_id
        return None

    def _hit_test_edge(self, world_pt: QPointF) -> int | None:
        scale, _ = self._view_transform()
        max_dist_sq = (8.5 / max(scale, 0.25)) ** 2
        best_idx: int | None = None
        best_dist_sq = max_dist_sq

        for item in self._edge_items:
            pts = item.samples
            for i in range(len(pts) - 1):
                a = pts[i]
                b = pts[i + 1]
                abx = b.x() - a.x()
                aby = b.y() - a.y()
                ab_len_sq = abx * abx + aby * aby
                if ab_len_sq <= 1e-9:
                    dx = world_pt.x() - a.x()
                    dy = world_pt.y() - a.y()
                else:
                    t = max(
                        0.0,
                        min(1.0, ((world_pt.x() - a.x()) * abx + (world_pt.y() - a.y()) * aby) / ab_len_sq),
                    )
                    proj_x = a.x() + t * abx
                    proj_y = a.y() + t * aby
                    dx = world_pt.x() - proj_x
                    dy = world_pt.y() - proj_y
                dist_sq = dx * dx + dy * dy
                if dist_sq < best_dist_sq:
                    best_dist_sq = dist_sq
                    best_idx = item.index
        return best_idx

    def _build_node_tooltip(self, node_id: str) -> str:
        if self._data is None:
            return ""
        if node_id == _OUTPUT_ID:
            return (
                f"<div style='color:{_TEXT_PRIMARY};'>"
                f"<b>Output ({_OUTPUT_ID})</b><br>"
                f"Baseline margin: <b>{_format_signed(self._data.baseline, 4)}</b><br>"
                f"Target token: {self._data.target} &nbsp;|&nbsp; Foil token: {self._data.foil}<br>"
                f"Position: {self._data.position} &nbsp;|&nbsp; Identity error: {self._data.identity_error:.6g}"
                f"</div>"
            )
        node = self._data.node_map.get(node_id)
        if node is None:
            return ""
        inc_count = sum(1 for e in self._data.edges if e.target == node.id)
        out_count = sum(1 for e in self._data.edges if e.source == node.id)
        rank = self._data.rank_map.get(node.id, 0)
        color = _sign_hex(node.effect)
        kind_label = "Attention Head" if node.kind == "head" else "MLP"
        return (
            f"<div style='color:{_TEXT_PRIMARY};'>"
            f"<b>{html.escape(node.label)}</b> "
            f"<span style='color:{_TEXT_SECONDARY};'>({html.escape(node.id)})</span><br>"
            f"Layer {node.layer} &middot; {kind_label} &middot; Rank #{rank}/{len(self._data.nodes)}<br>"
            f"Effect (base &minus; ablated): <b style='color:{color};'>{_format_signed(node.effect, 4)}</b><br>"
            f"Ablated margin: {_format_signed(node.ablated, 4)} &nbsp;|&nbsp; "
            f"Baseline: {_format_signed(self._data.baseline, 4)}<br>"
            f"Edges: {inc_count} in, {out_count} out"
            f"</div>"
        )

    def _build_edge_tooltip(self, edge_idx: int) -> str:
        if self._data is None or not (0 <= edge_idx < len(self._snapshot.visible_edges)):
            return ""
        edge = self._snapshot.visible_edges[edge_idx]
        src_label = self._data.node_map[edge.source].label
        dst_label = "Output (out)" if edge.target == _OUTPUT_ID else self._data.node_map[edge.target].label
        color = _sign_hex(edge.effect)
        if edge.kind == "direct":
            header = "Direct attribution"
            extra = f"Joint / ablated field: {_format_signed(edge.joint, 4)}"
        else:
            header = "Interaction (joint ablation dependency)"
            extra = (
                f"Joint value: {_format_signed(edge.joint, 4)}<br>"
                f"<span style='color:{_TEXT_SECONDARY};font-size:11px;'>"
                f"Dependency metric, not proof of direct physical connection.</span>"
            )
        return (
            f"<div style='color:{_TEXT_PRIMARY};'>"
            f"<b>{html.escape(src_label)} &rarr; {html.escape(dst_label)}</b><br>"
            f"{header}<br>"
            f"Effect: <b style='color:{color};'>{_format_signed(edge.effect, 4)}</b><br>"
            f"{extra}"
            f"</div>"
        )

    def paintEvent(self, event: Any) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        painter.fillRect(self.rect(), QColor(_BG_CANVAS))

        if self._data is None:
            self._paint_empty_state(painter)
            painter.end()
            return

        scale, offset = self._view_transform()

        painter.save()
        painter.translate(offset)
        painter.scale(scale, scale)

        self._paint_columns(painter)
        if not self._snapshot.visible_nodes:
            self._paint_filtered_empty(painter)
        self._paint_edges(painter)
        self._paint_nodes(painter)
        self._paint_edge_labels(painter)

        painter.restore()

        if abs(self._zoom - 1.0) > 0.02:
            badge = f"{int(round(self._zoom * 100))}%"
            painter.setFont(_sans_font(8.5, QFont.Weight.Medium))
            fm = QFontMetrics(painter.font())
            bw = fm.horizontalAdvance(badge) + 12
            bh = fm.height() + 4
            rect = QRectF(self.width() - bw - 8.0, self.height() - bh - 8.0, bw, bh)
            painter.setPen(QPen(QColor(_BORDER), 1.0))
            painter.setBrush(QColor(_BG_CONTROL))
            painter.drawRoundedRect(rect, 4.0, 4.0)
            painter.setPen(QColor(_TEXT_SECONDARY))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, badge)

        painter.end()

    def _paint_empty_state(self, painter: QPainter) -> None:
        painter.setPen(QColor(_TEXT_SECONDARY))
        painter.setFont(_sans_font(12.0, QFont.Weight.Medium))
        title_rect = QRectF(0.0, self.height() * 0.5 - 24.0, self.width(), 24.0)
        painter.drawText(title_rect, Qt.AlignmentFlag.AlignCenter, "No attribution data loaded")
        painter.setPen(QColor(_TEXT_MUTED))
        painter.setFont(_sans_font(9.5))
        sub_rect = QRectF(0.0, self.height() * 0.5 + 2.0, self.width(), 20.0)
        painter.drawText(
            sub_rect,
            Qt.AlignmentFlag.AlignCenter,
            "Provide an attribution dict via Plot.load(data)",
        )

    def _paint_filtered_empty(self, painter: QPainter) -> None:
        out_rect = self._node_rects.get(_OUTPUT_ID)
        right_bound = out_rect.left() - 20.0 if out_rect is not None else self._scene_rect.width()
        msg_rect = QRectF(20.0, self._scene_rect.height() * 0.5 - 24.0, max(120.0, right_bound - 20.0), 48.0)
        painter.setPen(QColor(_TEXT_SECONDARY))
        painter.setFont(_sans_font(10.5, QFont.Weight.Medium))
        text_opt = QTextOption(Qt.AlignmentFlag.AlignCenter)
        text_opt.setWrapMode(QTextOption.WrapMode.WordWrap)
        painter.drawText(
            msg_rect,
            f"No components match filter (sign={self._state.sign}, |Δ| ≥ {self._state.threshold:.2f})",
            text_opt,
        )

    def _paint_columns(self, painter: QPainter) -> None:
        top_y = 6.0
        bottom_y = self._scene_rect.height() - 10.0
        painter.setFont(_sans_font(9.0, QFont.Weight.DemiBold))

        for idx, (cx, col_w, label) in enumerate(self._col_meta):
            is_out = label == "OUT"
            band_rect = QRectF(cx - col_w * 0.5, top_y, col_w, bottom_y - top_y)
            if is_out:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(25, 34, 48, 120))
                painter.drawRoundedRect(band_rect, 8.0, 8.0)
            elif idx % 2 == 1:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(_BG_BAND_ALT))
                painter.drawRoundedRect(band_rect, 6.0, 6.0)

            guide_pen = QPen(QColor(_BORDER_SUBTLE), 1.0, Qt.PenStyle.DotLine)
            painter.setPen(guide_pen)
            painter.drawLine(QPointF(cx, 28.0), QPointF(cx, bottom_y - 4.0))

            painter.setPen(QColor(_TEAL if is_out else _TEXT_MUTED))
            header_rect = QRectF(cx - col_w * 0.5, top_y + 2.0, col_w, 20.0)
            painter.drawText(header_rect, Qt.AlignmentFlag.AlignCenter, label)

    def _paint_edges(self, painter: QPainter) -> None:
        ordered_items = sorted(
            self._edge_items,
            key=lambda it: (
                it.index in self._snapshot.highlighted_edges or it.index == self._hovered_edge,
                it.edge.kind == "interaction",
                abs(it.edge.effect),
            ),
        )
        max_abs = self._snapshot.max_edge_abs
        focus_active = self._state.node != _OUTPUT_ID or self._hovered_edge is not None

        for item in ordered_items:
            edge = item.edge
            is_highlighted = item.index in self._snapshot.highlighted_edges
            is_hovered = item.index == self._hovered_edge
            norm = min(1.0, abs(edge.effect) / max_abs)

            base_color = _sign_color(edge.effect)
            if is_hovered:
                alpha = 255
                width = 2.4 + 3.0 * norm
            elif is_highlighted:
                alpha = 235 if edge.kind == "direct" else 225
                width = 1.6 + 2.8 * norm
            elif focus_active:
                alpha = 52
                width = 1.1 + 1.5 * norm
            else:
                alpha = int(115 + 115 * norm)
                width = 1.3 + 2.6 * norm

            color = QColor(base_color)
            color.setAlpha(alpha)

            pen = QPen(color, width)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            if edge.kind == "interaction":
                pen.setDashPattern([5.5, 4.0])

            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(item.path)

            self._paint_arrowhead(painter, item, color, width, edge.kind == "interaction")
            if edge.kind == "interaction":
                self._paint_interaction_origin(painter, item.start, color, max(2.6, width * 0.9))

    def _paint_arrowhead(
        self,
        painter: QPainter,
        item: _EdgeRenderItem,
        color: QColor,
        stroke_width: float,
        is_interaction: bool,
    ) -> None:
        tx = item.tangent.x()
        ty = item.tangent.y()
        length = math.hypot(tx, ty)
        if length < 1e-6:
            return
        ux = tx / length
        uy = ty / length
        px = -uy
        py = ux

        head_len = 7.5 + stroke_width * 1.15
        head_half_w = 3.8 + stroke_width * 0.65

        tip = item.tip
        base_x = tip.x() - ux * head_len
        base_y = tip.y() - uy * head_len
        left = QPointF(base_x + px * head_half_w, base_y + py * head_half_w)
        right = QPointF(base_x - px * head_half_w, base_y - py * head_half_w)

        if is_interaction:
            chevron_pen = QPen(color, max(1.5, stroke_width * 0.85))
            chevron_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            chevron_pen.setJoinStyle(Qt.PenJoinStyle.MiterJoin)
            painter.setPen(chevron_pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPolyline(QPolygonF([left, tip, right]))
        else:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(color))
            painter.drawPolygon(QPolygonF([tip, left, right]))

    def _paint_interaction_origin(
        self,
        painter: QPainter,
        pos: QPointF,
        color: QColor,
        radius: float,
    ) -> None:
        diamond = QPolygonF(
            [
                QPointF(pos.x(), pos.y() - radius),
                QPointF(pos.x() + radius, pos.y()),
                QPointF(pos.x(), pos.y() + radius),
                QPointF(pos.x() - radius, pos.y()),
            ]
        )
        painter.setPen(QPen(color, 1.1))
        painter.setBrush(QColor(_BG_CANVAS))
        painter.drawPolygon(diamond)

    def _paint_edge_labels(self, painter: QPainter) -> None:
        painter.setFont(_sans_font(8.0, QFont.Weight.DemiBold))
        fm = QFontMetrics(painter.font())

        for item in self._edge_items:
            show = item.index == self._hovered_edge or (
                self._state.node != _OUTPUT_ID and item.index in self._snapshot.highlighted_edges
            )
            if not show:
                continue
            prefix = "× " if item.edge.kind == "interaction" else ""
            text = f"{prefix}{_format_signed(item.edge.effect, 2)}"
            tw = fm.horizontalAdvance(text) + 10.0
            th = fm.height() + 3.0
            pill = QRectF(
                item.label_pos.x() - tw * 0.5,
                item.label_pos.y() - th * 0.5,
                tw,
                th,
            )
            accent = _sign_color(item.edge.effect)
            bg = QColor(_BG_OUTER)
            bg.setAlpha(235)
            painter.setPen(QPen(accent, 1.0))
            painter.setBrush(bg)
            painter.drawRoundedRect(pill, 4.0, 4.0)
            painter.setPen(accent)
            painter.drawText(pill, Qt.AlignmentFlag.AlignCenter, text)

    def _paint_nodes(self, painter: QPainter) -> None:
        if self._data is None:
            return
        focus_active = self._state.node != _OUTPUT_ID

        for node in self._snapshot.visible_nodes:
            rect = self._node_rects.get(node.id)
            if rect is None:
                continue
            is_selected = node.id == self._state.node
            is_hovered = node.id == self._hovered_node
            is_neighbor = node.id in self._snapshot.highlighted_nodes
            dimmed = focus_active and not (is_selected or is_neighbor or is_hovered)
            self._paint_component_node(painter, node, rect, is_selected, is_hovered, dimmed)

        out_rect = self._node_rects.get(_OUTPUT_ID)
        if out_rect is not None:
            self._paint_output_node(
                painter,
                out_rect,
                is_selected=self._state.node == _OUTPUT_ID,
                is_hovered=self._hovered_node == _OUTPUT_ID,
            )

    def _paint_component_node(
        self,
        painter: QPainter,
        node: _NodeData,
        rect: QRectF,
        is_selected: bool,
        is_hovered: bool,
        dimmed: bool,
    ) -> None:
        accent = _sign_color(node.effect)
        norm = min(1.0, abs(node.effect) / self._snapshot.max_node_abs)

        fill = QColor(_TEAL_TINT if node.effect > 0.0 else _GOLD_TINT if node.effect < 0.0 else _BG_CONTROL)
        border = QColor(accent)
        if dimmed:
            fill.setAlpha(115)
            border.setAlpha(90)
        elif is_selected or is_hovered:
            border = border.lighter(118)
        else:
            border.setAlpha(int(165 + 85 * norm))

        radius = rect.height() * 0.48 if node.kind == "head" else 6.0

        if is_selected:
            halo = QRectF(rect).adjusted(-3.5, -3.5, 3.5, 3.5)
            halo_pen = QPen(QColor(_SELECT_RING), 2.0)
            painter.setPen(halo_pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(halo, radius + 3.0, radius + 3.0)

        painter.setPen(QPen(border, 2.0 if (is_selected or is_hovered) else 1.4))
        painter.setBrush(fill)
        painter.drawRoundedRect(rect, radius, radius)

        if node.kind == "mlp":
            bar_color = QColor(accent)
            bar_color.setAlpha(110 if dimmed else 230)
            bar_rect = QRectF(rect.left() + 3.5, rect.top() + 5.0, 3.0, rect.height() - 10.0)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(bar_color)
            painter.drawRoundedRect(bar_rect, 1.5, 1.5)

        meter_margin = 14.0 if node.kind == "head" else 10.0
        meter_w = max(8.0, (rect.width() - 2.0 * meter_margin) * max(0.08, norm))
        meter_rect = QRectF(rect.left() + meter_margin, rect.bottom() - 5.0, meter_w, 2.2)
        meter_col = QColor(accent)
        meter_col.setAlpha(75 if dimmed else 200)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(meter_col)
        painter.drawRoundedRect(meter_rect, 1.1, 1.1)

        label_font = _sans_font(12.0, QFont.Weight.DemiBold)
        painter.setFont(label_font)
        fm = QFontMetrics(label_font)
        text_pad = 12.0 if node.kind == "head" else 11.0
        text_rect = QRectF(rect.left() + text_pad, rect.top() + 5.0, rect.width() - 2.0 * text_pad, 22.0)
        elided = fm.elidedText(node.label, Qt.TextElideMode.ElideRight, int(text_rect.width()))
        text_col = QColor(_TEXT_PRIMARY)
        if dimmed:
            text_col.setAlpha(120)
        painter.setPen(text_col)
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignCenter, elided)

        sub_font = _sans_font(11.0, QFont.Weight.Medium)
        painter.setFont(sub_font)
        val_col = QColor(accent)
        if dimmed:
            val_col.setAlpha(115)
        painter.setPen(val_col)
        val_rect = QRectF(rect.left() + 8.0, rect.top() + 27.0, rect.width() - 16.0, 20.0)
        kind_tag = "H" if node.kind == "head" else "M"
        painter.drawText(
            val_rect,
            Qt.AlignmentFlag.AlignCenter,
            f"{kind_tag} · {_format_signed(node.effect, 2)}",
        )

    def _paint_output_node(
        self,
        painter: QPainter,
        rect: QRectF,
        is_selected: bool,
        is_hovered: bool,
    ) -> None:
        assert self._data is not None
        accent = _sign_color(self._data.baseline)
        chamfer = 10.0

        def _oct_poly(r: QRectF, c: float) -> QPolygonF:
            return QPolygonF(
                [
                    QPointF(r.left() + c, r.top()),
                    QPointF(r.right() - c, r.top()),
                    QPointF(r.right(), r.top() + c),
                    QPointF(r.right(), r.bottom() - c),
                    QPointF(r.right() - c, r.bottom()),
                    QPointF(r.left() + c, r.bottom()),
                    QPointF(r.left(), r.bottom() - c),
                    QPointF(r.left(), r.top() + c),
                ]
            )

        if is_selected:
            painter.setPen(QPen(QColor(_SELECT_RING), 2.0))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPolygon(_oct_poly(QRectF(rect).adjusted(-3.5, -3.5, 3.5, 3.5), chamfer + 1.5))

        border = accent.lighter(115) if (is_selected or is_hovered) else accent
        painter.setPen(QPen(border, 2.0))
        painter.setBrush(QColor("#1A2333"))
        painter.drawPolygon(_oct_poly(rect, chamfer))

        inner = QRectF(rect).adjusted(3.5, 3.5, -3.5, -3.5)
        inner_pen = QPen(QColor(accent.red(), accent.green(), accent.blue(), 80), 1.0)
        painter.setPen(inner_pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPolygon(_oct_poly(inner, max(4.0, chamfer - 2.0)))

        painter.setFont(_sans_font(9.5, QFont.Weight.Bold))
        painter.setPen(QColor(_TEXT_PRIMARY))
        painter.drawText(
            QRectF(rect.left() + 8.0, rect.top() + 8.0, rect.width() - 16.0, 16.0),
            Qt.AlignmentFlag.AlignCenter,
            "OUT",
        )

        painter.setFont(_sans_font(9.0, QFont.Weight.DemiBold))
        painter.setPen(accent)
        painter.drawText(
            QRectF(rect.left() + 8.0, rect.top() + 25.0, rect.width() - 16.0, 17.0),
            Qt.AlignmentFlag.AlignCenter,
            _format_signed(self._data.baseline, 3),
        )

        painter.setFont(_sans_font(7.5))
        painter.setPen(QColor(_TEXT_SECONDARY))
        painter.drawText(
            QRectF(rect.left() + 8.0, rect.top() + 43.0, rect.width() - 16.0, 15.0),
            Qt.AlignmentFlag.AlignCenter,
            f"p{self._data.position} · {self._data.target}/{self._data.foil}",
        )

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            pos = event.position()
            world_pt = self._screen_to_world(pos)
            hit_node = self._hit_test_node(world_pt)
            if hit_node is not None:
                self.nodeSelected.emit(hit_node)
                self.setFocus(Qt.FocusReason.MouseFocusReason)
                event.accept()
                return
            self._dragging = True
            self._drag_last = pos
            self._drag_moved = False
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        if self._dragging:
            delta = pos - self._drag_last
            if abs(delta.x()) > 1.5 or abs(delta.y()) > 1.5:
                self._drag_moved = True
            self._pan += delta
            self._drag_last = pos
            self.update()
            event.accept()
            return

        world_pt = self._screen_to_world(pos)
        hit_node = self._hit_test_node(world_pt)
        hit_edge = None if hit_node is not None else self._hit_test_edge(world_pt)

        changed = hit_node != self._hovered_node or hit_edge != self._hovered_edge
        self._hovered_node = hit_node
        self._hovered_edge = hit_edge

        if hit_node is not None:
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            tip = self._build_node_tooltip(hit_node)
            if tip:
                QToolTip.showText(event.globalPosition().toPoint(), tip, self)
        elif hit_edge is not None:
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            tip = self._build_edge_tooltip(hit_edge)
            if tip:
                QToolTip.showText(event.globalPosition().toPoint(), tip, self)
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)
            QToolTip.hideText()

        if changed:
            self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._dragging:
            self._dragging = False
            self.setCursor(Qt.CursorShape.ArrowCursor)
            if not self._drag_moved:
                hit_edge = self._hit_test_edge(self._screen_to_world(event.position()))
                if hit_edge is not None and 0 <= hit_edge < len(self._snapshot.visible_edges):
                    self.nodeSelected.emit(self._snapshot.visible_edges[hit_edge].source)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            if self._hit_test_node(self._screen_to_world(event.position())) is None:
                self.reset_view()
                event.accept()
                return
        super().mouseDoubleClickEvent(event)

    def leaveEvent(self, event: Any) -> None:
        if self._hovered_node is not None or self._hovered_edge is not None:
            self._hovered_node = None
            self._hovered_edge = None
            QToolTip.hideText()
            self.update()
        super().leaveEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.12 if delta > 0 else 1.0 / 1.12
        self._set_zoom(self._zoom * factor, anchor=event.position())
        event.accept()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        key = event.key()
        if key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            self.zoom_in()
            event.accept()
            return
        if key == Qt.Key.Key_Minus:
            self.zoom_out()
            event.accept()
            return
        if key == Qt.Key.Key_0:
            self.reset_view()
            event.accept()
            return
        if key == Qt.Key.Key_Escape:
            self.nodeSelected.emit(_OUTPUT_ID)
            event.accept()
            return
        if key in (Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Up, Qt.Key.Key_Down):
            ordered = [n.id for n in self._snapshot.visible_nodes] + [_OUTPUT_ID]
            if ordered:
                try:
                    cur_idx = ordered.index(self._state.node)
                except ValueError:
                    cur_idx = 0
                step = 1 if key in (Qt.Key.Key_Right, Qt.Key.Key_Down) else -1
                self.nodeSelected.emit(ordered[(cur_idx + step) % len(ordered)])
            event.accept()
            return
        super().keyPressEvent(event)


class Plot(QWidget):
    """Embeddable interactive causal attribution graph figure with inspector and table."""

    selectionChanged = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._data: _AttributionData | None = None
        self._state = _FilterState()
        self._snapshot = _compute_snapshot(None, self._state)
        self._syncing = False
        self._sort_col: int | None = None
        self._sort_order = Qt.SortOrder.DescendingOrder

        self.setMinimumSize(650, 410)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setFont(_sans_font(9.5))
        self.setObjectName("AttributionPlotRoot")
        self._build_ui()
        self._apply_styles()
        self._refresh_views()

    def sizeHint(self) -> QSize:
        return QSize(880, 580)

    def minimumSizeHint(self) -> QSize:
        return QSize(650, 410)

    def _build_ui(self) -> None:
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(6, 6, 6, 5)
        root_layout.setSpacing(5)

        toolbar = QFrame(self)
        toolbar.setObjectName("ControlBar")
        tb_layout = QHBoxLayout(toolbar)
        tb_layout.setContentsMargins(6, 4, 6, 4)
        tb_layout.setSpacing(5)

        self._sign_group = QButtonGroup(self)
        self._sign_group.setExclusive(True)
        self._sign_buttons: dict[str, QPushButton] = {}
        sign_specs = (("all", "All"), ("positive", "+"), ("negative", "−"))
        for sign_key, text in sign_specs:
            btn = QPushButton(text, toolbar)
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setObjectName(f"SignBtn_{sign_key}")
            btn.setFixedHeight(24)
            btn.setMinimumWidth(26 if sign_key != "all" else 34)
            btn.setToolTip(f"Filter sign: {sign_key}")
            btn.setAccessibleName(f"Sign filter {sign_key}")
            self._sign_group.addButton(btn)
            self._sign_buttons[sign_key] = btn
            tb_layout.addWidget(btn)
            btn.clicked.connect(lambda checked, s=sign_key: self._on_sign_clicked(s))
        self._sign_buttons["all"].setChecked(True)

        tb_layout.addWidget(self._make_divider(toolbar))

        thresh_lbl = QLabel("|Δ| ≥", toolbar)
        thresh_lbl.setObjectName("MutedLabel")
        tb_layout.addWidget(thresh_lbl)

        self._threshold_spin = QDoubleSpinBox(toolbar)
        self._threshold_spin.setRange(0.0, 1_000_000.0)
        self._threshold_spin.setDecimals(3)
        self._threshold_spin.setSingleStep(0.05)
        self._threshold_spin.setValue(0.0)
        self._threshold_spin.setFixedHeight(24)
        self._threshold_spin.setFixedWidth(68)
        self._threshold_spin.setAccessibleName("Minimum absolute effect threshold")
        self._threshold_spin.valueChanged.connect(self._on_threshold_changed)
        tb_layout.addWidget(self._threshold_spin)

        top_lbl = QLabel("Top", toolbar)
        top_lbl.setObjectName("MutedLabel")
        tb_layout.addWidget(top_lbl)

        self._top_spin = QSpinBox(toolbar)
        self._top_spin.setRange(_MIN_NODES, _MAX_NODES)
        self._top_spin.setValue(_DEFAULT_TOP)
        self._top_spin.setFixedHeight(24)
        self._top_spin.setFixedWidth(48)
        self._top_spin.setAccessibleName("Maximum visible nodes")
        self._top_spin.valueChanged.connect(self._on_top_changed)
        tb_layout.addWidget(self._top_spin)

        tb_layout.addWidget(self._make_divider(toolbar))

        self._zoom_out_btn = QPushButton("−", toolbar)
        self._zoom_out_btn.setFixedSize(24, 24)
        self._zoom_out_btn.setToolTip("Zoom out (-)")
        self._zoom_out_btn.setAccessibleName("Zoom out")
        self._zoom_fit_btn = QPushButton("Fit", toolbar)
        self._zoom_fit_btn.setFixedSize(32, 24)
        self._zoom_fit_btn.setToolTip("Reset zoom and pan (0)")
        self._zoom_fit_btn.setAccessibleName("Reset view")
        self._zoom_in_btn = QPushButton("+", toolbar)
        self._zoom_in_btn.setFixedSize(24, 24)
        self._zoom_in_btn.setToolTip("Zoom in (+)")
        self._zoom_in_btn.setAccessibleName("Zoom in")
        tb_layout.addWidget(self._zoom_out_btn)
        tb_layout.addWidget(self._zoom_fit_btn)
        tb_layout.addWidget(self._zoom_in_btn)

        self._out_btn = QPushButton("OUT", toolbar)
        self._out_btn.setCheckable(True)
        self._out_btn.setChecked(True)
        self._out_btn.setFixedHeight(24)
        self._out_btn.setMinimumWidth(40)
        self._out_btn.setToolTip("Select output logit margin node (Esc)")
        self._out_btn.setAccessibleName("Select output node")
        self._out_btn.clicked.connect(lambda: self._select_node(_OUTPUT_ID))
        tb_layout.addWidget(self._out_btn)

        tb_layout.addStretch(1)

        self._header_summary = QLabel("No data", toolbar)
        self._header_summary.setObjectName("SummaryPill")
        self._header_summary.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        tb_layout.addWidget(self._header_summary)

        root_layout.addWidget(toolbar)

        self._main_splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self._main_splitter.setChildrenCollapsible(False)
        self._main_splitter.setHandleWidth(5)

        self._canvas = _AttributionCanvas(self._main_splitter)
        self._canvas.setMinimumWidth(360)
        self._canvas.nodeSelected.connect(self._select_node)
        self._zoom_out_btn.clicked.connect(self._canvas.zoom_out)
        self._zoom_fit_btn.clicked.connect(self._canvas.reset_view)
        self._zoom_in_btn.clicked.connect(self._canvas.zoom_in)
        self._main_splitter.addWidget(self._canvas)

        side_splitter = QSplitter(Qt.Orientation.Vertical, self._main_splitter)
        side_splitter.setChildrenCollapsible(False)
        side_splitter.setHandleWidth(5)
        side_splitter.setMinimumWidth(205)

        inspector_wrap = QFrame(side_splitter)
        inspector_wrap.setObjectName("PanelFrame")
        insp_layout = QVBoxLayout(inspector_wrap)
        insp_layout.setContentsMargins(6, 5, 6, 5)
        insp_layout.setSpacing(4)

        insp_hdr = QLabel("INSPECTOR", inspector_wrap)
        insp_hdr.setObjectName("SectionHeader")
        insp_layout.addWidget(insp_hdr)

        self._inspector = QTextBrowser(inspector_wrap)
        self._inspector.setObjectName("InspectorView")
        self._inspector.setOpenLinks(False)
        self._inspector.setOpenExternalLinks(False)
        self._inspector.setFrameShape(QFrame.Shape.NoFrame)
        self._inspector.setAccessibleName("Selected node numeric inspector")
        self._inspector.anchorClicked.connect(self._on_inspector_anchor)
        insp_layout.addWidget(self._inspector)
        side_splitter.addWidget(inspector_wrap)

        table_wrap = QFrame(side_splitter)
        table_wrap.setObjectName("PanelFrame")
        tbl_layout = QVBoxLayout(table_wrap)
        tbl_layout.setContentsMargins(6, 5, 6, 5)
        tbl_layout.setSpacing(4)

        tbl_hdr_row = QHBoxLayout()
        tbl_hdr_row.setContentsMargins(0, 0, 0, 0)
        tbl_hdr = QLabel("ALL NODES", table_wrap)
        tbl_hdr.setObjectName("SectionHeader")
        self._table_count_lbl = QLabel("0", table_wrap)
        self._table_count_lbl.setObjectName("MutedLabel")
        tbl_hdr_row.addWidget(tbl_hdr)
        tbl_hdr_row.addStretch(1)
        tbl_hdr_row.addWidget(self._table_count_lbl)
        tbl_layout.addLayout(tbl_hdr_row)

        self._table = QTableWidget(0, 4, table_wrap)
        self._table.setObjectName("NodeTable")
        self._table.setHorizontalHeaderLabels(["Node", "L", "Kind", "Effect"])
        self._table.verticalHeader().setVisible(False)
        self._table.verticalHeader().setDefaultSectionSize(22)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.setAlternatingRowColors(True)
        self._table.setShowGrid(False)
        self._table.setTabKeyNavigation(False)
        self._table.setSortingEnabled(False)
        self._table.setAccessibleName("All component nodes table")
        self._table.setAccessibleDescription(
            "Keyboard-accessible table of all component nodes including hidden nodes. "
            "Use Up and Down arrows to select and focus any node."
        )

        hdr = self._table.horizontalHeader()
        hdr.setHighlightSections(False)
        hdr.setSectionsClickable(True)
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSortIndicatorShown(True)
        hdr.sectionClicked.connect(self._on_table_header_clicked)

        self._table.itemSelectionChanged.connect(self._on_table_selection_changed)
        self._table.cellActivated.connect(self._on_table_cell_activated)
        tbl_layout.addWidget(self._table)
        side_splitter.addWidget(table_wrap)

        side_splitter.setStretchFactor(0, 5)
        side_splitter.setStretchFactor(1, 5)

        self._main_splitter.addWidget(side_splitter)
        self._main_splitter.setStretchFactor(0, 3)
        self._main_splitter.setStretchFactor(1, 1)
        self._main_splitter.setSizes([610, 250])

        root_layout.addWidget(self._main_splitter, stretch=1)

        legend = QLabel(
            f"<span style='color:{_TEAL};'>&#9644;&#9656;</span> +direct &nbsp;&nbsp;"
            f"<span style='color:{_GOLD};'>&#9644;&#9656;</span> &minus;direct &nbsp;&nbsp;"
            f"<span style='color:{_TEAL};'>&#9671;---&gt;</span>/"
            f"<span style='color:{_GOLD};'>&#9671;---&gt;</span> interaction "
            f"<span style='color:{_TEXT_MUTED};'>(joint excess; dependency &ne; physical wire)</span> &nbsp;&nbsp;"
            f"<span style='color:{_TEXT_SECONDARY};'>&#9679; shown &nbsp; &#9675; hidden</span>",
            self,
        )
        legend.setObjectName("LegendBar")
        legend.setTextFormat(Qt.TextFormat.RichText)
        root_layout.addWidget(legend)

    @staticmethod
    def _make_divider(parent: QWidget) -> QFrame:
        div = QFrame(parent)
        div.setFrameShape(QFrame.Shape.VLine)
        div.setFixedHeight(16)
        div.setObjectName("ToolbarDivider")
        return div

    def _apply_styles(self) -> None:
        self.setStyleSheet(
            f"""
            QWidget#AttributionPlotRoot {{
                background-color: {_BG_OUTER};
                color: {_TEXT_PRIMARY};
            }}
            QFrame#ControlBar, QFrame#PanelFrame {{
                background-color: {_BG_PANEL};
                border: 1px solid {_BORDER};
                border-radius: 6px;
            }}
            QFrame#ToolbarDivider {{
                color: {_BORDER};
                background-color: {_BORDER};
                max-width: 1px;
            }}
            QLabel#SectionHeader {{
                color: {_TEXT_MUTED};
                font-size: 10px;
                font-weight: 700;
                letter-spacing: 0.8px;
            }}
            QLabel#MutedLabel {{
                color: {_TEXT_SECONDARY};
                font-size: 11px;
            }}
            QLabel#SummaryPill {{
                color: {_TEXT_SECONDARY};
                font-size: 11px;
                padding: 0 2px;
            }}
            QLabel#LegendBar {{
                color: {_TEXT_SECONDARY};
                font-size: 10.5px;
                padding: 1px 4px;
            }}
            QPushButton {{
                background-color: {_BG_CONTROL};
                color: {_TEXT_PRIMARY};
                border: 1px solid {_BORDER};
                border-radius: 4px;
                padding: 2px 7px;
                font-size: 11px;
                font-weight: 600;
            }}
            QPushButton:hover {{
                background-color: {_BG_CONTROL_HOVER};
                border-color: #3A4963;
            }}
            QPushButton:checked {{
                background-color: #243449;
                border-color: {_TEAL};
                color: {_TEXT_PRIMARY};
            }}
            QPushButton#SignBtn_positive:checked {{
                background-color: {_TEAL_TINT};
                border-color: {_TEAL};
                color: {_TEAL};
            }}
            QPushButton#SignBtn_negative:checked {{
                background-color: {_GOLD_TINT};
                border-color: {_GOLD};
                color: {_GOLD};
            }}
            QSpinBox, QDoubleSpinBox {{
                background-color: {_BG_CONTROL};
                color: {_TEXT_PRIMARY};
                border: 1px solid {_BORDER};
                border-radius: 4px;
                padding: 1px 4px;
                font-size: 11px;
            }}
            QSpinBox:focus, QDoubleSpinBox:focus, QTableWidget:focus, QPushButton:focus {{
                border: 1px solid {_TEAL};
            }}
            QTextBrowser#InspectorView {{
                background-color: {_BG_PANEL};
                color: {_TEXT_PRIMARY};
                selection-background-color: #264054;
                font-size: 11.5px;
            }}
            QTableWidget#NodeTable {{
                background-color: {_BG_CANVAS};
                alternate-background-color: #161C26;
                color: {_TEXT_PRIMARY};
                border: 1px solid {_BORDER_SUBTLE};
                border-radius: 4px;
                selection-background-color: #22384A;
                selection-color: {_TEXT_PRIMARY};
                font-size: 11px;
                outline: none;
            }}
            QHeaderView::section {{
                background-color: {_BG_CONTROL};
                color: {_TEXT_SECONDARY};
                border: none;
                border-bottom: 1px solid {_BORDER};
                padding: 3px 4px;
                font-size: 10.5px;
                font-weight: 600;
            }}
            QSplitter::handle {{
                background-color: {_BG_OUTER};
            }}
            QToolTip {{
                background-color: #141A24;
                color: {_TEXT_PRIMARY};
                border: 1px solid {_BORDER};
                padding: 5px 7px;
                font-size: 11px;
            }}
            """
        )

    def load(self, data: Mapping[str, Any]) -> None:
        """Validate and load an attribution JSON dict, refreshing all views."""
        parsed = _parse_attribution_data(data)
        self._data = parsed
        if self._state.node != _OUTPUT_ID and self._state.node not in parsed.node_map:
            self._state = _FilterState(
                node=_OUTPUT_ID,
                sign=self._state.sign,
                threshold=self._state.threshold,
                top=self._state.top,
            )
        self._canvas.reset_view()
        self._refresh_views(rebuild_table=True)

    def control(self, settings: dict[str, Any]) -> dict[str, Any]:
        """Apply a validated subset of control settings and return JSON-safe selection state."""
        if not isinstance(settings, dict):
            raise ValueError("settings must be a dict")

        unknown = set(settings.keys()) - _VALID_CONTROL_KEYS
        if unknown:
            raise ValueError(f"Unsupported control key(s): {', '.join(sorted(map(str, unknown)))}")

        next_node = self._state.node
        next_sign = self._state.sign
        next_threshold = self._state.threshold
        next_top = self._state.top

        if "node" in settings:
            raw_node = settings["node"]
            if not isinstance(raw_node, str) or not raw_node.strip():
                raise ValueError("node must be a non-empty string")
            if raw_node != _OUTPUT_ID:
                if self._data is None or raw_node not in self._data.node_map:
                    raise ValueError(f"Unknown node: {raw_node!r}")
            next_node = raw_node

        if "sign" in settings:
            raw_sign = settings["sign"]
            if not isinstance(raw_sign, str) or raw_sign not in _VALID_SIGNS:
                raise ValueError(f"sign must be one of {sorted(_VALID_SIGNS)}")
            next_sign = raw_sign

        if "threshold" in settings:
            raw_thresh = _require_finite_float(settings["threshold"], "threshold")
            if raw_thresh < 0.0:
                raise ValueError("threshold must be non-negative")
            next_threshold = raw_thresh

        if "top" in settings:
            raw_top = _require_int(settings["top"], "top")
            if not (_MIN_NODES <= raw_top <= _MAX_NODES):
                raise ValueError(f"top must be an integer between {_MIN_NODES} and {_MAX_NODES}")
            next_top = raw_top

        zoom = _require_finite_float(settings.get("zoom",self._canvas._zoom),"zoom")
        pan = settings.get("pan",[self._canvas._pan.x(),self._canvas._pan.y()])
        if (not .45 <= zoom <= 4.5 or not isinstance(pan,list) or len(pan)!=2
                or any(abs(_require_finite_float(v,"pan"))>10000 for v in pan)):
            raise ValueError("Invalid zoom or pan")
        self._canvas._set_zoom(zoom)
        self._canvas._pan = QPointF(*pan)
        changed_node = next_node != self._state.node
        self._state = _FilterState(
            node=next_node,
            sign=next_sign,
            threshold=next_threshold,
            top=next_top,
        )
        self._refresh_views()
        if changed_node:
            self.selectionChanged.emit(self._state.node)
        return dict(self._export_state(),zoom=self._canvas._zoom,
                    pan=[self._canvas._pan.x(),self._canvas._pan.y()])

    def _export_state(self) -> dict[str, Any]:
        if self._data is None:
            return {
                "loaded": False,
                "node": self._state.node,
                "sign": self._state.sign,
                "threshold": float(self._state.threshold),
                "top": int(self._state.top),
                "summary": None,
                "visible_nodes": [],
                "selected": {
                    "id": _OUTPUT_ID,
                    "label": "Output",
                    "kind": "output",
                    "layer": None,
                    "visible": False,
                    "effect": None,
                    "ablated": None,
                    "baseline": None,
                    "delta_check": None,
                    "rank": None,
                },
                "evidence": {
                    "note": _INTERACTION_NOTE,
                    "incoming": [],
                    "outgoing": [],
                    "visible_edges": [],
                },
            }

        visible_edge_set = set(self._snapshot.visible_edges)

        def _edge_dict(edge: _EdgeData) -> dict[str, Any]:
            assert self._data is not None
            return {
                "source": edge.source,
                "source_label": self._data.node_map[edge.source].label,
                "target": edge.target,
                "target_label": (
                    "Output" if edge.target == _OUTPUT_ID else self._data.node_map[edge.target].label
                ),
                "kind": edge.kind,
                "effect": float(edge.effect),
                "joint": float(edge.joint),
                "visible": edge in visible_edge_set,
                "passes_filter": _passes_filter(edge.effect, self._state.sign, self._state.threshold),
            }

        if self._state.node == _OUTPUT_ID:
            selected_info: dict[str, Any] = {
                "id": _OUTPUT_ID,
                "label": "Output",
                "kind": "output",
                "layer": None,
                "visible": True,
                "effect": float(self._data.baseline),
                "ablated": None,
                "baseline": float(self._data.baseline),
                "delta_check": None,
                "rank": None,
            }
            incoming = sorted(
                (e for e in self._data.edges if e.target == _OUTPUT_ID),
                key=lambda e: -abs(e.effect),
            )
            outgoing: list[_EdgeData] = []
        else:
            node = self._data.node_map[self._state.node]
            selected_info = {
                "id": node.id,
                "label": node.label,
                "kind": node.kind,
                "layer": int(node.layer),
                "visible": node.id in self._snapshot.visible_node_ids,
                "effect": float(node.effect),
                "ablated": float(node.ablated),
                "baseline": float(self._data.baseline),
                "delta_check": float(self._data.baseline - node.ablated),
                "rank": int(self._data.rank_map[node.id]),
            }
            incoming = sorted(
                (e for e in self._data.edges if e.target == node.id),
                key=lambda e: -abs(e.effect),
            )
            outgoing = sorted(
                (e for e in self._data.edges if e.source == node.id),
                key=lambda e: -abs(e.effect),
            )

        return {
            "loaded": True,
            "node": self._state.node,
            "sign": self._state.sign,
            "threshold": float(self._state.threshold),
            "top": int(self._state.top),
            "summary": {
                "baseline": float(self._data.baseline),
                "target": int(self._data.target),
                "foil": int(self._data.foil),
                "position": int(self._data.position),
                "identity_error": float(self._data.identity_error),
                "total_nodes": len(self._data.nodes),
                "visible_nodes": len(self._snapshot.visible_nodes),
                "total_edges": len(self._data.edges),
                "visible_edges": len(self._snapshot.visible_edges),
            },
            "visible_nodes": [n.id for n in self._snapshot.visible_nodes],
            "selected": selected_info,
            "evidence": {
                "note": _INTERACTION_NOTE,
                "incoming": [_edge_dict(e) for e in incoming],
                "outgoing": [_edge_dict(e) for e in outgoing],
                "visible_edges": [_edge_dict(e) for e in self._snapshot.visible_edges],
            },
        }

    def _on_sign_clicked(self, sign: str) -> None:
        if self._syncing:
            return
        self._state = _FilterState(
            node=self._state.node,
            sign=sign,
            threshold=self._state.threshold,
            top=self._state.top,
        )
        self._refresh_views()

    def _on_threshold_changed(self, value: float) -> None:
        if self._syncing:
            return
        self._state = _FilterState(
            node=self._state.node,
            sign=self._state.sign,
            threshold=max(0.0, float(value)),
            top=self._state.top,
        )
        self._refresh_views()

    def _on_top_changed(self, value: int) -> None:
        if self._syncing:
            return
        self._state = _FilterState(
            node=self._state.node,
            sign=self._state.sign,
            threshold=self._state.threshold,
            top=int(value),
        )
        self._refresh_views()

    def _select_node(self, node_id: str) -> None:
        if node_id != _OUTPUT_ID and (self._data is None or node_id not in self._data.node_map):
            return
        if node_id == self._state.node:
            return
        self._state = _FilterState(
            node=node_id,
            sign=self._state.sign,
            threshold=self._state.threshold,
            top=self._state.top,
        )
        self._refresh_views()
        self.selectionChanged.emit(node_id)

    def _on_table_selection_changed(self) -> None:
        if self._syncing:
            return
        items = self._table.selectedItems()
        if not items:
            return
        self._select_table_row(items[0].row())

    def _on_table_cell_activated(self, row: int, _col: int) -> None:
        if self._syncing:
            return
        self._select_table_row(row)

    def _select_table_row(self, row: int) -> None:
        first = self._table.item(row, 0)
        if first is None:
            return
        node_id = first.data(Qt.ItemDataRole.UserRole)
        if isinstance(node_id, str):
            self._select_node(node_id)

    def _on_table_header_clicked(self, section: int) -> None:
        if self._data is None:
            return
        if self._sort_col == section:
            self._sort_order = (
                Qt.SortOrder.AscendingOrder
                if self._sort_order == Qt.SortOrder.DescendingOrder
                else Qt.SortOrder.DescendingOrder
            )
        else:
            self._sort_col = section
            self._sort_order = (
                Qt.SortOrder.DescendingOrder if section == 3 else Qt.SortOrder.AscendingOrder
            )
        self._syncing = True
        try:
            self._populate_table()
        finally:
            self._syncing = False

    def _on_inspector_anchor(self, url: Any) -> None:
        if url.scheme() != "node":
            return
        raw_hex = url.path() or url.host()
        if not raw_hex:
            return
        try:
            node_id = bytes.fromhex(raw_hex).decode("utf-8")
        except ValueError:
            return
        self._select_node(node_id)

    def _refresh_views(self, rebuild_table: bool = False) -> None:
        self._snapshot = _compute_snapshot(self._data, self._state)

        self._syncing = True
        try:
            self._sign_buttons[self._state.sign].setChecked(True)
            if self._state.threshold > self._threshold_spin.maximum():
                self._threshold_spin.setMaximum(self._state.threshold * 2.0)
            if abs(self._threshold_spin.value() - self._state.threshold) > 1e-6:
                self._threshold_spin.setValue(self._state.threshold)
            if self._top_spin.value() != self._state.top:
                self._top_spin.setValue(self._state.top)
            self._out_btn.setChecked(self._state.node == _OUTPUT_ID)

            self._update_header_summary()
            self._canvas.set_graph(self._data, self._state, self._snapshot)
            self._update_inspector()
            if rebuild_table:
                self._sort_col = None
                self._sort_order = Qt.SortOrder.DescendingOrder
                self._populate_table()
            else:
                self._update_table_visibility_and_selection()
        finally:
            self._syncing = False

    def _update_header_summary(self) -> None:
        if self._data is None:
            self._header_summary.setText("No data")
            return
        vis_n = len(self._snapshot.visible_nodes)
        tot_n = len(self._data.nodes)
        self._header_summary.setText(
            f"Base {_format_signed(self._data.baseline, 2)} · "
            f"Err {self._data.identity_error:.2e} · "
            f"{vis_n}/{tot_n}"
        )

    def _ordered_table_nodes(self) -> list[_NodeData]:
        assert self._data is not None
        nodes = list(self._data.nodes)
        reverse = self._sort_order == Qt.SortOrder.DescendingOrder
        if self._sort_col == 0:
            nodes.sort(key=lambda n: (_natural_sort_key(n.label), n.id), reverse=reverse)
        elif self._sort_col == 1:
            nodes.sort(key=lambda n: (n.layer, _natural_sort_key(n.label), n.id), reverse=reverse)
        elif self._sort_col == 2:
            nodes.sort(key=lambda n: (n.kind, n.layer, _natural_sort_key(n.label)), reverse=reverse)
        elif self._sort_col == 3:
            nodes.sort(key=lambda n: (n.effect, abs(n.effect)), reverse=reverse)
        else:
            nodes.sort(key=lambda n: (-abs(n.effect), n.layer, _natural_sort_key(n.id)))
        return nodes

    def _populate_table(self) -> None:
        self._table.setRowCount(0)
        hdr = self._table.horizontalHeader()
        if self._data is None:
            self._table_count_lbl.setText("0")
            hdr.setSortIndicator(-1, Qt.SortOrder.DescendingOrder)
            return

        if self._sort_col is None:
            hdr.setSortIndicator(-1, Qt.SortOrder.DescendingOrder)
        else:
            hdr.setSortIndicator(self._sort_col, self._sort_order)

        ordered = self._ordered_table_nodes()
        self._table.setRowCount(len(ordered))
        for row, node in enumerate(ordered):
            is_vis = node.id in self._snapshot.visible_node_ids
            marker = "●" if is_vis else "○"
            node_item = QTableWidgetItem(f"{marker} {node.label}")
            node_item.setData(Qt.ItemDataRole.UserRole, node.id)
            node_item.setForeground(QColor(_TEXT_PRIMARY if is_vis else _TEXT_SECONDARY))
            node_item.setToolTip(
                f"{node.id} ({'visible on graph' if is_vis else 'hidden; select to focus'})"
            )

            layer_item = QTableWidgetItem(str(node.layer))
            layer_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            layer_item.setForeground(QColor(_TEXT_SECONDARY))

            kind_item = QTableWidgetItem(node.kind)
            kind_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            kind_item.setForeground(QColor(_TEXT_SECONDARY))

            eff_item = QTableWidgetItem(_format_signed(node.effect, 3))
            eff_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            eff_item.setForeground(_sign_color(node.effect))

            self._table.setItem(row, 0, node_item)
            self._table.setItem(row, 1, layer_item)
            self._table.setItem(row, 2, kind_item)
            self._table.setItem(row, 3, eff_item)

        self._table_count_lbl.setText(f"{len(self._snapshot.visible_nodes)}/{len(self._data.nodes)}")
        self._sync_table_selection()

    def _update_table_visibility_and_selection(self) -> None:
        if self._data is None:
            self._table_count_lbl.setText("0")
            return
        for row in range(self._table.rowCount()):
            item = self._table.item(row, 0)
            if item is None:
                continue
            node_id = item.data(Qt.ItemDataRole.UserRole)
            if not isinstance(node_id, str) or node_id not in self._data.node_map:
                continue
            node = self._data.node_map[node_id]
            is_vis = node_id in self._snapshot.visible_node_ids
            marker = "●" if is_vis else "○"
            item.setText(f"{marker} {node.label}")
            item.setForeground(QColor(_TEXT_PRIMARY if is_vis else _TEXT_SECONDARY))
            item.setToolTip(
                f"{node.id} ({'visible on graph' if is_vis else 'hidden; select to focus'})"
            )
        self._table_count_lbl.setText(f"{len(self._snapshot.visible_nodes)}/{len(self._data.nodes)}")
        self._sync_table_selection()

    def _sync_table_selection(self) -> None:
        if self._state.node == _OUTPUT_ID:
            self._table.clearSelection()
            return
        sel_model = self._table.selectionModel()
        for row in range(self._table.rowCount()):
            item = self._table.item(row, 0)
            if item is not None and item.data(Qt.ItemDataRole.UserRole) == self._state.node:
                if sel_model is None or not sel_model.isRowSelected(row) or self._table.currentRow() != row:
                    self._table.selectRow(row)
                self._table.scrollToItem(item, QAbstractItemView.ScrollHint.EnsureVisible)
                return

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self._select_node(_OUTPUT_ID)
            event.accept()
            return
        super().keyPressEvent(event)

    def _update_inspector(self) -> None:
        if self._data is None:
            self._inspector.setHtml(
                f"<div style='color:{_TEXT_MUTED};font-family:sans-serif;'>"
                f"No attribution data loaded."
                f"</div>"
            )
            return

        if self._state.node == _OUTPUT_ID:
            self._inspector.setHtml(self._render_output_inspector())
        else:
            node = self._data.node_map[self._state.node]
            self._inspector.setHtml(self._render_node_inspector(node))

    def _render_output_inspector(self) -> str:
        assert self._data is not None
        direct_edges = sorted(
            (e for e in self._snapshot.visible_edges if e.kind == "direct"),
            key=lambda e: -abs(e.effect),
        )
        inter_edges = sorted(
            (e for e in self._snapshot.visible_edges if e.kind == "interaction"),
            key=lambda e: -abs(e.effect),
        )

        rows_html = [
            self._kv_row("Baseline", _format_signed(self._data.baseline, 4), _sign_hex(self._data.baseline)),
            self._kv_row("Target / Foil", f"{self._data.target} / {self._data.foil}"),
            self._kv_row("Position", str(self._data.position)),
            self._kv_row("Identity err", f"{self._data.identity_error:.6g}"),
            self._kv_row(
                "Visible",
                f"{len(self._snapshot.visible_nodes)}/{len(self._data.nodes)} nodes · "
                f"{len(self._snapshot.visible_edges)}/{len(self._data.edges)} edges",
            ),
        ]

        direct_html = self._render_edge_list(direct_edges[:8], show_target=False)
        inter_html = self._render_edge_list(inter_edges[:6], show_target=True)

        return (
            f"<div style='font-family:sans-serif;color:{_TEXT_PRIMARY};font-size:11.5px;'>"
            f"<div style='font-size:13px;font-weight:700;margin-bottom:2px;'>Output (out)</div>"
            f"<div style='color:{_TEXT_SECONDARY};font-size:10.5px;margin-bottom:6px;'>"
            f"Unmodified target&minus;foil logit margin</div>"
            f"<table width='100%' cellspacing='0' cellpadding='2'>{''.join(rows_html)}</table>"
            f"<div style='color:{_TEXT_MUTED};font-size:10px;font-weight:700;margin-top:8px;'>"
            f"DIRECT TO OUT ({len(direct_edges)})</div>"
            f"{direct_html}"
            f"<div style='color:{_TEXT_MUTED};font-size:10px;font-weight:700;margin-top:8px;'>"
            f"INTERACTIONS ({len(inter_edges)})</div>"
            f"{inter_html}"
            f"<div style='color:{_TEXT_MUTED};font-size:10px;margin-top:8px;line-height:1.3;'>"
            f"{html.escape(_INTERACTION_NOTE)}</div>"
            f"</div>"
        )

    @staticmethod
    def _node_href(node_id: str) -> str:
        return f"node:{node_id.encode('utf-8').hex()}"

    def _render_node_inspector(self, node: _NodeData) -> str:
        assert self._data is not None
        direct_edges = [e for e in self._data.edges if e.source == node.id and e.kind == "direct"]
        incoming = sorted(
            (e for e in self._data.edges if e.target == node.id and e.kind == "interaction"),
            key=lambda e: -abs(e.effect),
        )
        outgoing = sorted(
            (e for e in self._data.edges if e.source == node.id and e.kind == "interaction"),
            key=lambda e: -abs(e.effect),
        )

        passes = _passes_filter(node.effect, self._state.sign, self._state.threshold)
        filter_badge = "" if passes else (
            f" <span style='color:{_GOLD};font-size:10px;'>[outside filter]</span>"
        )
        rank = self._data.rank_map[node.id]
        delta_check = self._data.baseline - node.ablated

        rows_html = [
            self._kv_row("Effect (Δ)", _format_signed(node.effect, 4), _sign_hex(node.effect)),
            self._kv_row("Ablated", _format_signed(node.ablated, 4)),
            self._kv_row("Baseline", _format_signed(self._data.baseline, 4)),
            self._kv_row("Base − Abl", _format_signed(delta_check, 4)),
            self._kv_row("Rank |Δ|", f"#{rank} / {len(self._data.nodes)}"),
        ]
        if direct_edges:
            de = direct_edges[0]
            rows_html.append(
                self._kv_row(
                    "Direct edge",
                    f"{_format_signed(de.effect, 4)} (joint {_format_signed(de.joint, 3)})",
                    _sign_hex(de.effect),
                )
            )

        in_html = self._render_edge_list(incoming, show_target=False, peer_side="source")
        out_html = self._render_edge_list(outgoing, show_target=False, peer_side="target")

        return (
            f"<div style='font-family:sans-serif;color:{_TEXT_PRIMARY};font-size:11.5px;'>"
            f"<div style='font-size:13px;font-weight:700;margin-bottom:2px;'>"
            f"{html.escape(node.label)}{filter_badge}</div>"
            f"<div style='color:{_TEXT_SECONDARY};font-size:10.5px;margin-bottom:6px;'>"
            f"id: {html.escape(node.id)} &middot; L{node.layer} &middot; {node.kind} &middot; "
            f"<a href='{self._node_href(_OUTPUT_ID)}' style='color:{_TEAL};text-decoration:none;'>back to out</a></div>"
            f"<table width='100%' cellspacing='0' cellpadding='2'>{''.join(rows_html)}</table>"
            f"<div style='color:{_TEXT_MUTED};font-size:10px;font-weight:700;margin-top:8px;'>"
            f"INCOMING INTERACTIONS ({len(incoming)})</div>"
            f"{in_html}"
            f"<div style='color:{_TEXT_MUTED};font-size:10px;font-weight:700;margin-top:8px;'>"
            f"OUTGOING INTERACTIONS ({len(outgoing)})</div>"
            f"{out_html}"
            f"<div style='color:{_TEXT_MUTED};font-size:10px;margin-top:8px;line-height:1.3;'>"
            f"{html.escape(_INTERACTION_NOTE)}</div>"
            f"</div>"
        )

    def _render_edge_list(
        self,
        edges: list[_EdgeData],
        *,
        show_target: bool,
        peer_side: str = "source",
    ) -> str:
        assert self._data is not None
        if not edges:
            return f"<div style='color:{_TEXT_MUTED};font-size:10.5px;padding:2px 0;'>None</div>"

        vis_set = set(self._snapshot.visible_edges)
        lines: list[str] = ["<table width='100%' cellspacing='0' cellpadding='1'>"]
        for edge in edges:
            is_vis = edge in vis_set
            src_lbl = html.escape(self._data.node_map[edge.source].label)
            dst_lbl = (
                "out"
                if edge.target == _OUTPUT_ID
                else html.escape(self._data.node_map[edge.target].label)
            )
            if show_target:
                link_html = (
                    f"<a href='{self._node_href(edge.source)}' style='color:{_TEXT_PRIMARY};"
                    f"text-decoration:none;'>{src_lbl}</a> &rarr; "
                    f"<a href='{self._node_href(edge.target)}' style='color:{_TEXT_PRIMARY};"
                    f"text-decoration:none;'>{dst_lbl}</a>"
                )
            elif peer_side == "target":
                link_html = (
                    f"&rarr; <a href='{self._node_href(edge.target)}' style='color:{_TEXT_PRIMARY};"
                    f"text-decoration:none;'>{dst_lbl}</a>"
                )
            else:
                link_html = (
                    f"<a href='{self._node_href(edge.source)}' style='color:{_TEXT_PRIMARY};"
                    f"text-decoration:none;'>{src_lbl}</a>"
                )
            dim = "" if is_vis else f" <span style='color:{_TEXT_MUTED};'>(filtered)</span>"
            val_col = _sign_hex(edge.effect) if is_vis else _TEXT_MUTED
            extra = (
                f" <span style='color:{_TEXT_MUTED};font-size:10px;'>j={_format_signed(edge.joint, 2)}</span>"
                if edge.kind == "interaction"
                else ""
            )
            lines.append(
                f"<tr>"
                f"<td style='font-size:11px;'>{link_html}{dim}</td>"
                f"<td align='right' style='font-size:11px;color:{val_col};white-space:nowrap;'>"
                f"<b>{_format_signed(edge.effect, 3)}</b>{extra}</td>"
                f"</tr>"
            )
        lines.append("</table>")
        return "".join(lines)

    @staticmethod
    def _kv_row(label: str, value: str, value_color: str = _TEXT_PRIMARY) -> str:
        return (
            f"<tr>"
            f"<td style='color:{_TEXT_SECONDARY};font-size:11px;'>{html.escape(label)}</td>"
            f"<td align='right' style='color:{value_color};font-size:11px;font-weight:600;'>"
            f"{html.escape(value)}</td>"
            f"</tr>"
        )
