"""Result panels shared by the desktop and session-scoped research figures."""
import base64
import json
import math

from PySide6.QtCore import QBuffer, QIODevice, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QHBoxLayout, QLabel, QLineEdit,
    QPlainTextEdit, QPushButton, QSplitter, QTabWidget, QVBoxLayout, QWidget)

from .common import file_sha
from .graph_scene import GraphScene, VALID_METRICS
from .views import populate, table


def plain(text=""):
    label = QLabel()
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    label.setText(text)
    label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return label


def action(layout, text, slot):
    widget = QPushButton(text)
    widget.setAutoDefault(False)
    widget.clicked.connect(lambda: slot())
    layout.addWidget(widget)
    return widget


def compact(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)[:250]
    return str(value)[:500]


class Bars(QWidget):
    """Show the first visible effects against a labelled zero line."""
    def __init__(self, rows, label, metric):
        super().__init__()
        self.items = [(str(r[label]), r[metric]) for r in rows if type(r.get(metric)) in (int, float)][:12]
        self.setMinimumHeight(32+20*len(self.items))
        self.setAccessibleName({"effect": "Patch effect by feature", "max_tv": "Maximum total variation by candidate"}.get(metric,metric))

    def paintEvent(self, event):
        p = QPainter(self)
        p.setPen(QColor("#b4c7da"))
        p.drawText(10, 18, self.accessibleName())
        scale = max((abs(v) for _,v in self.items), default=0) or 1
        zero = self.width() * .54
        p.drawLine(int(zero), 23, int(zero), self.height()-5)
        for i, (name, value) in enumerate(self.items):
            y = 29 + 20*i
            w = value / scale * max(0, self.width()*.36-62)
            p.drawText(10, y+11, name[:16])
            p.fillRect(QRectF(zero+min(0,w), y, abs(w), 12), QColor("#58cfbe" if value>=0 else "#ed995b"))
            p.drawText(self.width()-90, y+11, f"{value:+.5g}")
        p.end()


class Architecture(QWidget):
    PAGE = 64

    def __init__(self, data):
        super().__init__()
        self.data = data
        self.index = {r["id"]:r for r in data["nodes"]}
        self.group = self.selected = ""
        self.offset = 0
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        title = f"{data['format']}   ·   {data['tensors']:,} tensors   ·   {data['parameters']:,} elements   ·   {data['topology']} topology"
        layout.addWidget(plain(title))
        if data.get("diagnostics"):
            layout.addWidget(plain("  ".join(data["diagnostics"])[:350]))
        controls = QHBoxLayout()
        layout.addLayout(controls)
        self.up = action(controls, "Up", self.ascend)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Find a node in the full model")
        self.search.setClearButtonEnabled(True)
        self.search.textEdited.connect(self.find)
        controls.addWidget(self.search, 1)
        self.overlay = QComboBox()
        for title,key in zip(("Storage","Elements","Measured · "+data["unit"]), VALID_METRICS):
            self.overlay.addItem(title, key)
        controls.addWidget(self.overlay)
        self.overlay.activated.connect(lambda: self.refresh())
        self.scene = GraphScene()
        action(controls, "Reset", self.scene.reset)
        split = QSplitter(Qt.Orientation.Vertical)
        split.addWidget(self.scene)
        self.rows = table("Architecture nodes. Double click a group to open it.")
        self.rows.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.rows.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.rows.cellDoubleClicked.connect(lambda *_: self.descend())
        self.rows.itemSelectionChanged.connect(self.pick)
        self.scene.selected.connect(self.select)
        split.addWidget(self.rows)
        split.setSizes([430,145])
        layout.addWidget(split, 1)
        nav = QHBoxLayout()
        layout.addLayout(nav)
        self.desc = action(nav, "Open group", self.descend)
        self.count = plain()
        nav.addWidget(self.count, 1)
        self.prev = action(nav, "Previous", lambda:self.page(-1))
        self.next = action(nav, "Next", lambda:self.page(1))
        self.detail = plain()
        layout.addWidget(self.detail)
        self.refresh()

    def find(self):
        self.group = ""
        self.offset = 0
        self.refresh()

    def page(self, direction):
        self.offset += direction*self.PAGE
        self.refresh()

    def descend(self):
        if self.index.get(self.selected, {}).get("kind") == "group":
            self.group = self.selected
            self.offset = 0
            self.search.clear()
            self.refresh()

    def ascend(self):
        self.group = self.index[self.group]["parent"] if self.group else ""
        self.search.clear()
        self.offset = 0
        self.refresh()

    def refresh(self):
        query = self.search.text().casefold().strip()
        matches = [n for n in self.data["nodes"] if (query in n["id"].casefold() if query else n["parent"] == self.group)]
        if self.offset and self.offset >= len(matches):
            raise ValueError("Page outside result set")
        self.visible = matches[self.offset:self.offset+self.PAGE]
        ids = {n["id"] for n in self.visible}
        # Aggregate actual crossing edges at the visible hierarchy level.
        owners = {}
        for key in self.index:
            parent = key
            while parent and parent not in ids:
                parent = self.index[parent]["parent"]
            if parent:
                owners[key] = parent
        links = {}
        for edge in self.data["edges"]:
            a,b = owners.get(edge["source"]),owners.get(edge["target"])
            if a and b and a != b:
                links[a,b,edge["kind"]] = dict(source=a,target=b,kind=edge["kind"])
        self.links = list(links.values())
        self.scene.set_graph(self.visible, self.links, self.overlay.currentData())
        self.scene.fit()
        self.rows.blockSignals(True)
        populate(self.rows, ["Name","Kind","Shape","Type","Elements","Bytes",self.data["unit"]],
                 [[compact(n[k]) for k in ("label","kind","shape","dtype","parameters","bytes","measurement")]
                  for n in self.visible])
        self.rows.blockSignals(False)
        self.up.setEnabled(bool(self.group or query))
        self.prev.setEnabled(self.offset > 0)
        self.next.setEnabled(self.offset + self.PAGE < len(matches))
        self.count.setText(f"{self.group[6:] or 'Model'}   ·   {self.offset + bool(self.visible)}–{self.offset+len(self.visible)} of {len(matches)}")
        self.select(self.selected if self.selected in ids else (self.visible[0]["id"] if self.visible else ""))

    def pick(self):
        row = self.rows.currentRow()
        if 0 <= row < len(self.visible):
            self.select(self.visible[row]["id"])

    def select(self, key):
        self.selected = key
        self.scene.select(key)
        self.desc.setEnabled(self.index.get(key, {}).get("kind") == "group")
        if not key:
            self.detail.setText("No matching nodes")
            return
        position = next(i for i, n in enumerate(self.visible) if n["id"]==key)
        if self.rows.currentRow()!=position or not self.rows.selectedItems():
            self.rows.blockSignals(True)
            self.rows.selectRow(position)
            self.rows.blockSignals(False)
        n = self.index[key]
        self.detail.setText(f"{key}   ·   {n['tensors']:,} tensors   ·   {n['bytes']:,} bytes   ·   {compact(n['measurement'])} {self.data['unit']}"[:420])

    def configure(self, metric="bytes", group="", query="", offset=0, selected="", camera=None):
        if (metric not in VALID_METRICS or type(offset)!=int or offset < 0 or offset%self.PAGE
                or (group and self.index.get(group,{}).get("kind")!="group") or (group and query)
                or not isinstance(query,str) or len(query)>512):
            raise ValueError("Invalid graph navigation")
        self.overlay.setCurrentIndex(self.overlay.findData(metric))
        self.search.setText(query)
        self.group, self.offset = group, offset
        self.refresh()
        if selected:
            if selected not in {n["id"] for n in self.visible}:
                raise ValueError("Select a visible node")
            self.select(selected)
        if camera is not None:
            if (not isinstance(camera,dict) or camera.keys() != {"yaw","pitch","zoom"}
                    or any(type(v) not in (float,int) or not math.isfinite(v) or abs(v)>1e5 for v in camera.values())):
                raise ValueError("Invalid camera")
            self.scene.set_camera(**camera)

    def state(self):
        return dict(group=self.group, offset=self.offset, selected=self.selected, metric=self.overlay.currentData(),
                    query=self.search.text(), camera=self.scene.camera(), nodes=self.visible, edges=self.links)


class Result(QTabWidget):
    def __init__(self, project, jid):
        super().__init__()
        self.jid = jid
        self.op = project.jobs[jid]["operation"]
        self.data = data = project.result(jid)
        self.graph = None
        self.grid = None
        self.records = []
        if self.op == "graph_inspect":
            self.graph = Architecture(data)
            self.addTab(self.graph, "3D architecture")
        elif self.op == "framework_diffuse":
            path = project.work(jid)/"generation.png"
            if path.is_symlink() or file_sha(path)!=data["sha256"]:
                raise ValueError("Generated image changed")
            view = QLabel()
            view.setAlignment(Qt.AlignmentFlag.AlignCenter)
            view.setPixmap(QPixmap(str(path)).scaled(480,480,Qt.AspectRatioMode.KeepAspectRatio,
                                                     Qt.TransformationMode.SmoothTransformation))
            self.addTab(view,"Image")
        elif self.op in ("framework_generate","serving_generate"):
            output = QPlainTextEdit(data["text"])
            output.setReadOnly(True)
            self.addTab(output,"Generated text")
        else:
            self.tables()
        detail = QPlainTextEdit()
        detail.setReadOnly(True)
        detail.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        raw = json.dumps(data, ensure_ascii=False, indent=2)
        detail.setPlainText(raw[:80000]+("\n… See result.json in the run folder for all records." if len(raw)>80000 else ""))
        self.addTab(detail,"Result")

    def tables(self):
        data = self.data
        if self.op == "graph_compare":
            data = dict(differences=[dict(change=k,**r) for k in ("added","removed","changed") for r in data[k]])
        for name in ("features","candidates","differences","models","files","profiles","metrics","rows","runs",
                     "outputs","topology","input_specs","trials","spans"):
            items = data.get(name)
            if not isinstance(items,list) or not items or not all(isinstance(r,dict) for r in items):
                continue
            fields = list(dict.fromkeys(k for r in items[:500] for k in r))
            if name=="candidates":
                priority = ["id","overlap","qualified","max_tv","match_rate","peak_bytes","replicated_bytes","residual_cut"]
            elif name=="features":
                priority = ["feature","effect","ablation_effect","variation","recovery"]
            else:
                priority = ["change","id","name","repo","revision","model","bytes","parameters","sha256","provider"]
            fields = [k for k in priority if k in fields]+[k for k in fields if k not in priority]
            panel = QWidget()
            layout = QVBoxLayout(panel)
            layout.setContentsMargins(0,6,0,0)
            if name=="features":
                layout.addWidget(Bars(items,"feature","effect"))
            if name=="candidates":
                diagnostics = data.get("diagnostics", {})
                layout.addWidget(plain(f"Recommendation   {data.get('selected') or 'Abstain'}   ·   "
                                       + str(diagnostics.get("decision",""))[:200]))
                layout.addWidget(plain("Lower total variation means closer predictions. Link costs are estimates."))
                layout.addWidget(Bars(items,"id","max_tv"))
            if name=="files" and "plan" in data:
                layout.addWidget(plain(f"{data['repo']}   ·   {data['revision'][:12]}   ·   {data['bytes']:,} bytes   ·   License {data.get('license') or 'unspecified'}"))
            grid = table(name)
            grid.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
            grid.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
            populate(grid, [k.replace("_"," ").capitalize() for k in fields],
                     [[compact(r.get(k)) for k in fields] for r in items[:500]])
            if len(items)>500:
                layout.addWidget(plain(f"Showing the first 500 of {len(items)}. All rows are in the run folder."))
            layout.addWidget(grid)
            if self.grid is None:
                self.grid, self.records = grid, items
                grid.selectRow(0)
            self.addTab(panel, name.replace("_"," ").title())


def render(window, jid, settings=None, capture=False):
    from .integration_ui import ACTIONS
    if (window.project.jobs[jid]["operation"] not in ACTIONS or type(capture)!=bool
            or (settings is not None and not isinstance(settings,dict))):
        raise ValueError("Expected a completed Model Lab job and valid figure options")
    # Render an isolated, verified result so captures cannot include other jobs or operator settings.
    panel = Result(window.project, jid)
    try:
        panel.resize(1040,730)
        panel.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        panel.show()
        opts = dict(settings or {})
        tab = opts.pop("tab",0)
        if type(tab)!=int or not 0<=tab<panel.count():
            raise ValueError("Invalid tab")
        panel.setCurrentIndex(tab)
        state = dict(operation=panel.op, tabs=[panel.tabText(i) for i in range(panel.count())], tab=tab)
        if panel.graph:
            panel.graph.configure(**opts)
            state.update(panel.graph.state())
        elif opts:
            raise ValueError("Unknown view option")
        result = dict(view=state)
        if capture:
            buf = QBuffer()
            buf.open(QIODevice.OpenModeFlag.WriteOnly)
            if not panel.grab().save(buf, "PNG"):
                raise ValueError("Figure capture failed")
            result["png"] = base64.b64encode(bytes(buf.data())).decode("ascii")
        return result
    finally:
        panel.close()
        panel.deleteLater()
