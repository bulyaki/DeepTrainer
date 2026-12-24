"""Desktop view actions for an explicitly authorized local session on the GUI thread."""
import base64
import copy
import math

from PySide6.QtCore import QBuffer, QIODevice, QThread, Qt
from PySide6.QtWidgets import QApplication


_TABS = ("architecture", "tensor", "prediction", "evidence")
_ACTIONS = {
    "view_state": ("Read view modes, zero-based selection indices and layout. Excludes prompts and paths.", {}),
    "view_panel": ("Show explore, workbench, architecture, tensor, prediction, evidence, split, network, host or installer. No service is started.",
                   {"panel": "explore"}),
    "view_layout": ("Set workbench docks (library, controls, history), text scale (100/125/150/200) and units (B/MiB).",
                    {"library": True, "controls": True, "history": True, "scale": 100, "units": "MiB"}),
    "view_save": ("Save a named project layout. Existing names need overwrite=true.", {"name": "Comparison"}),
    "view_restore": ("Restore a saved project layout and its linked local results.", {"name": "Comparison"}),
    "view_job": ("Display a run, imported revision, split report or measured analysis in its native view.",
                 {"job": "$job"}),
    "view_operation": ("Select a workbench operation and display its settings without submitting it.",
                       {"operation": "infer"}),
    "view_explore": ("Select map, attention, similarity, changes, flow, lens or effects. Optional zero-based stage or layer, head, token and focused flag. Use view_job first for measurements.",
                     {"mode": "lens", "layer": 0, "head": 0, "token": 0, "focused": False}),
    "view_camera": ("Rotate or zoom the 3D model with yaw and pitch in radians. Empty settings reset the camera.",
                    {"yaw": -.49, "pitch": .29, "zoom": 1.2}),
    "view_graph": ("Navigate a graph path. Optional action is select, back, toggle, bookmark or fit. Zoom 0.55–3.",
                   {"path": "blocks.0.attention", "zoom": 1.1, "action": "bookmark"}),
    "view_design": ("Modify only the active TINY design draft, bound to its model job. Supply one edit, undo or redo. Validation and export are separate worker operations.",
                    {"job": "$job", "edit": {"action": "disable", "path": "blocks.0.q"}}),
    "view_matrix": ("Change the tensor or prediction tile to heatmap, table, histogram or line. Optionally set symmetric and limits [min,max].",
                    {"panel": "tensor", "mode": "histogram", "symmetric": True}),
    "view_split": ("Select a zero-based placement candidate on the displayed split report.",
                   {"job": "$job", "index": 0}),
    "view_capture": ("Return a PNG of the displayed map, chart, graph, tensor, prediction or split diagram for the named job. May include token labels and numeric values.",
                     {"job": "$job", "surface": "chart"}),
}


def catalog():
    return {name: {"description": doc, "example": copy.deepcopy(sample)}
            for name, (doc, sample) in _ACTIONS.items()}


def _keys(params, required=(), optional=()):
    if not set(required) <= params.keys() or params.keys() - set(required) - set(optional):
        raise ValueError("Missing or unknown view argument")


def _number(value, low, high):
    if type(value) not in (float, int) or not low <= value <= high:
        raise ValueError("Out-of-range view argument")


def _flag(value):
    if type(value) is not bool:
        raise ValueError("Expected a boolean")
    return value


def _index(value, count):
    if type(value) is not int or not 0 <= value < count:
        raise ValueError("Selection index out of range")


def _state(w):
    e = w.explorer
    return dict(panel="explore" if w.pages.currentWidget() is e else _TABS[w.tabs.currentIndex()],
                mode=e.mode, stage=e.stage.currentIndex(), layer=e.layer.currentIndex(),
                head=e.head.currentIndex(), token=e.position.currentIndex(), focused=e.focus.isChecked(),
                stages=e.stage.count(), layers=e.layer.count(), heads=e.head.count(), tokens=e.position.count(),
                yaw=e.scene.yaw, pitch=e.scene.pitch, zoom=e.scene.zoom, units=w.units,
                library=not w.left.isHidden(), controls=not w.right.isHidden(), history=not w.bottom.isHidden())


def _panel(w, name):
    if name in _TABS or name in ("explore", "workbench"):
        w.visual(name == "explore")
        if name in _TABS:
            w.tabs.setCurrentIndex(_TABS.index(name))
    elif name == "split":
        w.open_planner()
    elif name == "network":
        w.open_network()
    elif name == "host":
        w.open_client()
    elif name == "installer":
        from .store import require_direct
        require_direct("Standalone client management")
        from .installer import InstallerDialog
        if getattr(w, "_install_view", None) is None:
            w._install_view = InstallerDialog(w)
        w._install_view.show()
        w._install_view.raise_()
    else:
        raise ValueError("Unknown panel")


def _explore(w, p):
    _keys(p, ("mode",), ("stage", "layer", "head", "token", "focused"))
    e = w.explorer
    if p["mode"] not in e.modes or not e.scene.parts or ("stage" in p and "layer" in p):
        raise ValueError("Select a mapped model, valid view and either a layer or stage")
    # Explorer.switch requests new work when no measurement is present. A view grant
    # must never submit an analysis or pass the current prompt to a worker.
    if p["mode"] != "map" and not e.data:
        raise ValueError("Open a completed explore result first")
    if p["mode"] in ("lens", "effects") and "effects" not in e.data:
        raise ValueError("These measurements are missing from the selected recording")
    boxes = {"stage": e.stage, "layer": e.layer, "head": e.head, "token": e.position}
    for key, box in boxes.items():
        if key in p:
            _index(p[key], box.count())
    focused = _flag(p.get("focused", e.focus.isChecked()))
    w.visual(True)
    for key, box in boxes.items():
        if key in p:
            box.setCurrentIndex(p[key])
    e.focus.setChecked(focused)
    e.zoom_points()
    e.switch(e.modes.index(p["mode"]))


def _matrix(w, p):
    _keys(p, ("panel", "mode"), ("symmetric", "limits"))
    if p["panel"] not in ("tensor", "prediction") or p["mode"] not in ("heatmap", "table", "line", "histogram"):
        raise ValueError("Unknown numeric panel or plot mode")
    tile = w.tensor_view if p["panel"] == "tensor" else w.prediction
    if not tile.rows:
        raise ValueError("Load the numeric result first")
    symmetric = _flag(p.get("symmetric", tile.symmetric.isChecked()))
    if "limits" in p:
        limits = p["limits"]
        if type(limits) is not list or len(limits) != 2:
            raise ValueError("Expected two limits")
        for v in limits:
            _number(v, -1e12, 1e12)
        if round(limits[0], 5) >= round(limits[1], 5):
            raise ValueError("Limits must increase at the displayed precision")
        for control, value in zip(tile.limits, limits):
            control.setValue(value)
    else:
        tile.fit()
    tile.symmetric.setChecked(symmetric)
    tile.mode.setCurrentText(p["mode"].title())
    tile.draw()
    _panel(w, p["panel"])
    return dict(panel=p["panel"], mode=tile.mode.currentText().lower(), symmetric=symmetric,
                limits=[c.value() for c in tile.limits])


def _capture(w, surface, job):
    """Render only dedicated child widgets. No screen, window, text editor or host controls."""
    e, planner = w.explorer, w.planner
    selected = None
    if surface == "map" and e.mode == "map" and e.scene.parts and job == (e.jid or w.current):
        selected = e.scene
    elif surface == "chart" and e.mode != "map" and e.jid == job and e.chart.data is e.data and e.data:
        selected = e.chart
    elif surface == "graph" and w.current == job and w.canvas.revision == w.info.get("revision"):
        selected = w.canvas.list
    elif surface in ("tensor", "prediction"):
        tile = w.tensor_view if surface == "tensor" else w.prediction
        if tile.rows and tile.property("job") == job:
            selected = tile.stack.currentWidget()
    elif surface == "split" and planner and planner.job_id == job and planner.report:
        if planner.diagram.report is planner.report and planner.controls.isEnabled():
            selected = planner.diagram
    if selected is None or not selected.isVisible():
        raise ValueError("Show the matching job and surface before capture")
    if selected.width() * selected.height() * selected.devicePixelRatioF()**2 > 16_000_000:
        raise ValueError("Reduce the chart size before capture")
    image = selected.grab().toImage()
    image.setDevicePixelRatio(1.)
    if image.width() > 1280 or image.height() > 960:
        image = image.scaled(1280, 960, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
    buffer = QBuffer()
    if not buffer.open(QIODevice.OpenModeFlag.WriteOnly) or not image.save(buffer, "PNG"):
        raise ValueError("Could not capture this diagram")
    if buffer.size() > 1 << 20:
        raise ValueError("Reduce the diagram size before capture")
    return dict(surface=surface, width=image.width(), height=image.height(),
                png=base64.b64encode(bytes(buffer.data())).decode("ascii"))


def run(window, name, params):
    """Dispatch a finite, pre-approved command. The host resolves job references and consent."""
    w, p = window, params
    if not QApplication.instance() or QThread.currentThread() != w.thread():
        raise RuntimeError("Desktop view actions require the Qt owner thread")
    if type(name) is not str or name not in _ACTIONS or type(p) is not dict or not w.project or w.project.closed:
        raise ValueError("Invalid desktop action or unavailable project")
    if "job" in p:
        job = w.project.jobs.get(p["job"]) if type(p["job"]) is str else None
        if not job:
            raise ValueError("Unknown project run")
    if name == "view_state":
        _keys(p)
    elif name == "view_panel":
        _keys(p, ("panel",))
        _panel(w, p["panel"])
        return {"shown": p["panel"]}
    elif name == "view_layout":
        docks = {"library": w.left, "controls": w.right, "history": w.bottom}
        _keys(p, (), (*docks, "scale", "units"))
        if p.get("units", w.units) not in ("B", "MiB") or p.get("scale", 100) not in (100, 125, 150, 200):
            raise ValueError("Unknown units or text scale")
        shown = {key: _flag(p[key]) for key in docks if key in p}
        if shown:
            w.visual(False)
            for key, value in shown.items():
                docks[key].setVisible(value)
        if "scale" in p:
            w.scale(p["scale"] / 100)
        if w.units != p.get("units", w.units):
            w.toggle_units()
    elif name in ("view_save", "view_restore"):
        saving = name == "view_save"
        _keys(p, ("name",), ("overwrite",) if saving else ())
        key = p["name"]
        if type(key) is not str or not key.strip() or not key.isprintable() or len(key) > 96:
            raise ValueError("Invalid workspace view name")
        exists = key in w.project.views
        if saving:
            overwrite = _flag(p.get("overwrite", False))
            if key == "Autosave" or (exists and not overwrite):
                raise ValueError("Choose another name or explicitly authorize overwriting this view")
            w.store(key)
        elif exists:
            w.restore(key)
        else:
            raise ValueError("Unknown workspace view")
    elif name == "view_operation":
        _keys(p, ("operation",))
        if type(p["operation"]) is not str or p["operation"] not in (w.project.hello or {}).get("groups", {}):
            raise ValueError("Unavailable worker operation")
        w.configure(p["operation"])
        return {"operation": w.operation.currentData()}
    elif name == "view_job":
        _keys(p, ("job",))
        result = job.get("result") or {}
        if job["operation"] in ("explore", "split_model") and job["state"] == "succeeded":
            if result.get("revision") != w.info.get("revision"):
                raise ValueError("Open the matching model revision first")
        if job["id"] in w.job_ids:
            w.jobs.selectRow(w.job_ids.index(job["id"]))
        w.show_job(job["id"])
        if job["operation"] != "explore" or job["state"] != "succeeded":
            w.visual(False)
    elif name == "view_explore":
        _explore(w, p)
    elif name == "view_camera":
        _keys(p, (), ("yaw", "pitch", "zoom"))
        scene = w.explorer.scene
        if not scene.parts:
            raise ValueError("Select a mapped model first")
        for key, lo, hi in (("yaw", -2*math.pi, 2*math.pi), ("pitch", -.85, .95), ("zoom", .55, 2.5)):
            if key in p:
                _number(p[key], lo, hi)
        _explore(w, {"mode": "map"})
        if p:
            scene.pitch, scene.yaw, scene.zoom = p.get("pitch", scene.pitch), p.get("yaw", scene.yaw), p.get("zoom", scene.zoom)
            scene.update()
        else:
            scene.reset()
    elif name == "view_graph":
        _keys(p, (), ("path", "zoom", "action"))
        c = w.canvas
        methods = {"select": None, "back": c.back, "toggle": c.toggle, "bookmark": c.bookmark, "fit": c.fit}
        action = p.get("action", "select")
        if type(action) is not str or action not in methods or not w.info:
            raise ValueError("Unknown graph action or no model")
        if "zoom" in p:
            _number(p["zoom"], .55, 3)
        if "path" in p and (type(p["path"]) is not str or not 1 <= len(p["path"]) <= 256 or not c.select(p["path"])):
            raise ValueError("Unknown graph path")
        _panel(w, "architecture")
        if methods[action]:
            methods[action]()
        if "zoom" in p:
            c.zoom(p["zoom"])
        return dict(zoom=c.card.zoom, expanded=len(c.expanded), bookmarks=len(c.bookmarks))
    elif name == "view_design":
        _keys(p, ("job",), ("edit", "action"))
        c = w.canvas
        if not c.design or p["job"] != w.current or w.project.read_only:
            raise ValueError("Open a writable TINY model revision first")
        if "edit" in p and "action" not in p and type(p["edit"]) is dict:
            if len(c.edits) >= 128 or len(c.nodes) > 4096:
                raise ValueError("Draft edit limit reached")
            c.apply_edit(copy.deepcopy(p["edit"]))
        elif "edit" not in p and p.get("action") in ("undo", "redo"):
            (c.undo if p["action"] == "undo" else c.redo)()
        else:
            raise ValueError("Provide an edit or one history action")
        _panel(w, "architecture")
        return dict(edits=len(c.edits), redo=len(c.future))
    elif name == "view_matrix":
        return _matrix(w, p)
    elif name == "view_split":
        _keys(p, ("job", "index"))
        planner = w.planner
        if not planner or not planner.report or planner.job_id != p["job"] or not planner.controls.isEnabled():
            raise ValueError("Open the matching split result first")
        _index(p["index"], len(planner.report["candidates"]))
        planner.grid.selectRow(p["index"])
        planner.show_candidate(p["index"])
        return {"index": p["index"]}
    elif name == "view_capture":
        _keys(p, ("job", "surface"))
        return _capture(w, p["surface"], p["job"])
    return _state(w)
