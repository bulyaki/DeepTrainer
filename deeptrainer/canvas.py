"""Virtual graph strip, accessible port inspector and revision-local design controls."""
import html
import json

from PySide6.QtCore import QAbstractListModel, QModelIndex, QSize, Qt, Signal
from PySide6.QtGui import QPainter, QPen
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QLineEdit, QListView,
    QMenu, QPlainTextEdit, QPushButton, QSplitter, QStyledItemDelegate, QStyle,
    QTextBrowser, QToolButton, QVBoxLayout, QWidget,
)

from .design import Design, PALETTE
from .graph import consumers, from_info


class _Rows(QAbstractListModel):
    def __init__(self, parent):
        super().__init__(parent)
        self.items = []

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.items)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if index.isValid() and role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.AccessibleTextRole):
            path, label, _ = self.items[index.row()]
            return f"{path}    {label}"

    def update_rows(self, rows):
        self.beginResetModel()
        self.items = rows
        self.endResetModel()


class _Strip(QListView):
    """Show only real dependencies of the selected operation, even across folds."""
    def __init__(self, canvas):
        super().__init__(canvas)
        self.canvas = canvas

    def paintEvent(self, event):
        super().paintEvent(event)
        canvas = self.canvas
        active = canvas.path
        if active not in canvas.nodes or active not in canvas.indices:
            return
        def spot(path):
            if path not in canvas.indices:
                path = ".".join(path.split(".")[:2])
            if path not in canvas.indices:
                return None
            row = self.visualRect(canvas.rows.index(canvas.indices[path]))
            offset = 15 if canvas.rows.items[canvas.indices[path]][2] == "group" else 32
            return row.left()+offset, row.center().y()
        painter = QPainter(self.viewport())
        painter.setPen(QPen(self.palette().highlight().color(), 2))
        edges = [(src,active) for src in canvas.nodes[active]["inputs"]]
        edges.extend((active,dst) for dst in canvas.uses[active])
        for i,(source, target) in enumerate(edges):
            a,b = spot(source), spot(target)
            if not a or not b:
                continue
            x = 3+4*(i%3)-self.horizontalScrollBar().value()
            painter.drawLine(a[0], a[1], x, a[1])
            painter.drawLine(x, a[1], x, b[1])
            painter.drawLine(x, b[1], b[0], b[1])
            for sign in (-1,1):
                painter.drawLine(b[0]-4, b[1]+sign*4,b[0],b[1])
        painter.end()


class _Card(QStyledItemDelegate):
    """Draw only mounted rows. The accessible model exposes the same paths as text."""
    def __init__(self, parent):
        super().__init__(parent)
        self.zoom = 1.0

    def sizeHint(self, option, index):
        unit = max(14, option.fontMetrics.height())
        return QSize(round(29*unit*self.zoom),round(2.3*unit*self.zoom))

    def paint(self, painter, option, index):
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = option.rect
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        path, label, kind = index.model().items[index.row()]
        indent = (15 if kind=="group" else 52 if kind=="head" else 32)
        pal = option.palette
        painter.setPen(pal.mid().color())
        card = rect.adjusted(indent,2,-6,-2)
        painter.setBrush(pal.highlight() if selected else pal.alternateBase())
        painter.drawRoundedRect(card,6,6)
        font = option.font
        font.setPixelSize(round(option.fontMetrics.height()*.75*self.zoom))
        font.setBold(kind=="group")
        painter.setFont(font)
        painter.setPen(pal.highlightedText().color() if selected else pal.text().color())
        painter.drawText(card.adjusted(10,0,-8,0),Qt.AlignmentFlag.AlignVCenter,
                         f"{path}    {label}")
        painter.restore()


class _Overview(QWidget):
    def __init__(self, view):
        super().__init__()
        self.view = view
        self.setFixedWidth(22)
        self.setAccessibleName("Graph overview")
        view.verticalScrollBar().valueChanged.connect(self.update)

    def paintEvent(self, event):
        painter = QPainter(self)
        items = self.view.model().items
        if not items:
            return
        height = self.height() / len(items)
        for i,(_,_,kind) in enumerate(items):
            width = 20 if kind == "group" else 14 if kind == "node" else 8
            painter.fillRect(1,round(i*height),width,max(1,int(height)-1),self.palette().mid())
        bar = self.view.verticalScrollBar()
        portion = self.height()/max(1,bar.maximum()+bar.pageStep())
        painter.setPen(self.palette().highlight().color())
        painter.drawRect(0,round(bar.value()*portion),21,max(3,round(bar.pageStep()*portion)-1))
        painter.end()

    def mousePressEvent(self, event):
        bar = self.view.verticalScrollBar()
        bar.setValue(round(event.position().y()/max(1,self.height())*(bar.maximum()+bar.pageStep())-bar.pageStep()/2))


class Canvas(QWidget):
    tensorSelected = Signal(str)
    submit = Signal(str,dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.info, self.nodes, self.bookmarks = {}, {}, []
        self.history, self.expanded, self.edits, self.future = [], set(), [], []
        self.path = self.revision = self.design = None
        self.saved = {}
        self.search = QLineEdit()
        self.search.setPlaceholderText("Find a block, head or operation…")
        self.search.setAccessibleName("Find graph path")
        self.search.returnPressed.connect(lambda:self.select(self.search.text().strip()))
        self.rows = _Rows(self)
        self.list = _Strip(self)
        self.list.setAccessibleName("Architecture • Enter expands a block")
        self.list.setModel(self.rows)
        self.list.setUniformItemSizes(True)
        self.list.setHorizontalScrollMode(QListView.ScrollMode.ScrollPerPixel)
        self.list.setVerticalScrollMode(QListView.ScrollMode.ScrollPerPixel)
        self.card = _Card(self.list)
        self.list.setItemDelegate(self.card)
        self.list.selectionModel().currentChanged.connect(self._changed)
        self.list.activated.connect(self._activate)
        self.overview = _Overview(self.list)
        self.details = QTextBrowser()
        self.details.setOpenLinks(False)
        self.details.anchorClicked.connect(lambda url:self.select(url.toString().removeprefix("path:")))
        self.details.setAccessibleName("Port details and connected operations")
        self.crumb = QLabel("Open a model to inspect its graph")
        self.crumb.setTextFormat(Qt.TextFormat.PlainText)
        self.crumb.setWordWrap(True)
        self.book = QComboBox()
        self.book.setAccessibleName("Saved graph paths")
        self.book.activated.connect(lambda i:self.select(self.book.itemText(i)))
        self.book.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.book.setMinimumContentsLength(8)
        self.book.setPlaceholderText("Bookmarks")

        def button(label, callback, row):
            btn = QPushButton(label)
            btn.clicked.connect(lambda:callback())
            row.addWidget(btn)
            return btn

        layout = QVBoxLayout(self)
        bar = QHBoxLayout()
        button("Back", self.back, bar)
        bar.addWidget(self.search, 1)
        button("−",lambda:self.zoom(self.card.zoom/1.2),bar).setAccessibleName("Zoom out")
        button("+",lambda:self.zoom(self.card.zoom*1.2),bar).setAccessibleName("Zoom in")
        button("Fit",self.fit,bar)
        layout.addLayout(bar)
        nav = QHBoxLayout()
        button("Bookmark",self.bookmark,nav)
        nav.addWidget(self.book,1)
        button("Expand / fold",self.toggle,nav)
        layout.addLayout(nav)
        layout.addWidget(self.crumb)
        split = QSplitter(Qt.Orientation.Vertical)
        strip = QWidget()
        box = QHBoxLayout(strip)
        box.setContentsMargins(0,0,0,0)
        box.addWidget(self.list,1)
        box.addWidget(self.overview)
        split.addWidget(strip)
        split.addWidget(self.details)
        split.setStretchFactor(0,3)
        split.setStretchFactor(1,1)
        split.setSizes([390,130])
        layout.addWidget(split,1)
        tools = QHBoxLayout()
        self.binding = QComboBox()
        self.binding.setAccessibleName("Bound tensor")
        self.binding.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.binding.setMinimumContentsLength(8)
        tools.addWidget(self.binding,1)
        self.open_tensor = button("Open tensor",self._open,tools)
        layout.addLayout(tools)
        self.editor = QWidget()
        edits = QHBoxLayout(self.editor)
        edits.setContentsMargins(0,0,0,0)
        menu_button = QToolButton()
        menu_button.setText("Edit design")
        menu_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(menu_button)
        for label, op in (("Duplicate block","duplicate_block"),("Untie output","untie_output"),
                          ("Replace by zero","zero"),("Edit operation…","custom"),("Discard edits","reset")):
            menu.addAction(label,lambda checked=False, action=op:self._edit_menu(action))
        menu_button.setMenu(menu)
        edits.addWidget(menu_button)
        button("Undo",self.undo,edits)
        button("Redo",self.redo,edits)
        button("Preview",lambda:self.dispatch("preview_variant"),edits)
        button("Check",lambda:self.dispatch("validate_design"),edits)
        button("Export",lambda:self.dispatch("export_variant"),edits)
        layout.addWidget(self.editor)
        self.editor.setEnabled(False)
        self.open_tensor.setEnabled(False)

    def load_model(self, info):
        if self.revision:
            self.saved[self.revision] = self.save_view()
        self.info = info
        self.revision = info["revision"]
        self.nodes = from_info(info)
        self.uses = consumers(self.nodes)
        cfg = info.get("config") or {}
        self.design = Design(cfg,self.revision) if cfg.get("family")=="tiny" and "logits" in self.nodes else None
        self.editor.setEnabled(self.design is not None)
        self.path = None
        self.edits, self.future, self.history = [], [], []
        self.bookmarks, self.expanded = [], set()
        self.book.clear()
        self._rows()
        if self.revision in self.saved:
            self.restore_view(self.saved[self.revision])
        else:
            self.select(next(iter(self.indices)), remember=False)

    def _rows(self):
        rows = []
        groups = set()
        for path,n in self.nodes.items():
            if path.startswith("blocks."):
                group = ".".join(path.split(".")[:2])
                if group not in groups:
                    groups.add(group)
                    rows.append((group,"▾  Expanded" if group in self.expanded else "▸  Block","group"))
                if group not in self.expanded:
                    continue
            data = " × ".join(map(str,n["shape"]))
            rows.append((path, ("disabled" if n.get("disabled") else n["op"])+f"   {data}","node"))
            if path.endswith(".head_output"):
                for h in range(n["shape"][1]):
                    rows.append((path.rsplit(".",1)[0]+f".head.{h}", "value aggregation","head"))
        self.indices = {item[0]:i for i,item in enumerate(rows)}
        self.rows.update_rows(rows)
        self.overview.update()

    def _changed(self,index,old):
        if index.isValid():
            self._show(self.rows.items[index.row()][0])

    def _activate(self,index):
        if self.rows.items[index.row()][2] == "group":
            self.toggle()
        else:
            self._open()

    def _open(self):
        if self.binding.currentText():
            self.tensorSelected.emit(self.binding.currentText())

    def _show(self,path,remember=True):
        if remember and self.path and self.path!=path:
            self.history = self.history[-99:]+[self.path]
        self.path = path
        self.list.viewport().update()
        self.crumb.setText(f"{str(self.revision)[:10]}   ›   "+path.replace("."," › "))
        self.binding.clear()
        self.open_tensor.setEnabled(False)
        key = path.split(".head.")[0]+".head_output" if ".head." in path else path
        n = self.nodes.get(key)
        if not n:
            self.details.setPlainText("Activate this block to view its operations.")
            return
        self.binding.addItems(n["bindings"])
        self.open_tensor.setEnabled(bool(n["bindings"]))
        def links(names):
            return " · ".join(f'<a href="path:{html.escape(name)}">{html.escape(name)}</a>' for name in names) or "—"
        caps = self.info.get("capabilities",{})
        label = ", ".join(k for k,v in caps.items() if v) or "inspection only"
        if self.edits:
            label = "design pending validation"
        desc = n["op"]+" · "+n["dtype"]+" · "+str(n["axes"])+" → "+str(n["shape"])
        if ".head." in path:
            desc += f" · head index {path.split('.')[-1]}"
        tensors = self.info.get("tensors",{})
        shapes = ", ".join(f"{k} {tensors.get(k,{}).get('shape','')}" for k in n["bindings"])
        self.details.setHtml(f"<b>{html.escape(desc)}</b><br>From {links(n['inputs'])}<br>"
                             f"To {links(self.uses[key])}<br>{html.escape(shapes)}<br>"
                             f"{html.escape(n['attrs'].get('provenance','Mapped graph'))} · {html.escape(label)}")

    def select(self, path, remember=True):
        if not path or not self.nodes:
            return False
        if path not in self.indices and path not in self.nodes and ".head." not in path:
            path = next((k for k,n in self.nodes.items() if path.lower() in k.lower()
                         or path.lower() == n["op"].lower()),path)
        if path.startswith("blocks.") and path.count(".")>=2:
            group = ".".join(path.split(".")[:2])
            if group not in self.expanded:
                self.expanded.add(group)
                self._rows()
        if path not in self.indices:
            self.crumb.setText(f"Unresolved selection · {path}")
            return False
        index = self.rows.index(self.indices[path])
        self._show(path,remember)
        self.list.setCurrentIndex(index)
        self.list.scrollTo(index)
        return True

    def toggle(self):
        path = self.path or ""
        if not path.startswith("blocks."):
            return
        group = ".".join(path.split(".")[:2])
        if group in self.expanded:
            self.expanded.remove(group)
            self._rows()
            self.select(group)
        else:
            self.expanded.add(group)
            self._rows()
            restore = self.history[-1] if self.history and self.history[-1].startswith(group+".") else group
            self.select(restore)

    def bookmark(self):
        if self.path and self.path not in self.bookmarks:
            self.bookmarks.append(self.path)
            self.book.addItem(self.path)

    def back(self):
        if self.history:
            self.select(self.history.pop(),remember=False)

    def zoom(self,value):
        self.card.zoom = max(.55,min(3,value))
        self.list.doItemsLayout()

    def fit(self):
        self.zoom(self.list.viewport().width()/(29*max(14,self.list.fontMetrics().height())))

    def save_view(self):
        return dict(revision=self.revision, path=self.path, zoom=self.card.zoom, expanded=sorted(self.expanded),
                    history=list(self.history), bookmarks=list(self.bookmarks), edits=list(self.edits))

    def restore_view(self,state):
        if not state:
            return
        if state.get("revision")!=self.revision:
            self.crumb.setText("Unresolved selection · model revision differs")
            if state.get("revision"):
                self.saved[state["revision"]] = state
            return
        self.expanded = set(state.get("expanded",[]))
        self.bookmarks = list(state.get("bookmarks",[]))
        self.book.clear()
        self.book.addItems(self.bookmarks)
        self.history = list(state.get("history",[]))
        self.zoom(state.get("zoom",1))
        if self.design:
            self.design = Design(self.info["config"], self.revision)
            self.edits, self.future = [], []
            for e in state.get("edits",[]):
                self.design.edit(e)
                self.edits.append(e)
            self.nodes = self.design.nodes
            self.uses = consumers(self.nodes)
        self._rows()
        self.select(state.get("path"),remember=False)

    def _refresh(self):
        self.nodes = self.design.nodes
        self.uses = consumers(self.nodes)
        self._rows()
        if not self.select(self.path,remember=False):
            self.select(next(iter(self.nodes),None),remember=False)

    def apply_edit(self, change):
        self.design.edit(change)
        self.edits.append(change)
        self.future.clear()
        self._refresh()

    def undo(self):
        if self.edits:
            self.design.undo()
            self.future.append(self.edits.pop())
            self._refresh()

    def redo(self):
        if self.future:
            self.design.redo()
            self.edits.append(self.future.pop())
            self._refresh()

    def _edit_menu(self,action):
        try:
            if action == "reset":
                while self.edits:
                    self.undo()
                return
            if action == "custom":
                dialog = QDialog(self)
                dialog.setWindowTitle("Edit selected operation")
                box = QVBoxLayout(dialog)
                label = QLabel("Actions: insert, connect, replace, duplicate, reorder, group, disable, delete.\n"
                               "Operators: "+", ".join(PALETTE))
                label.setWordWrap(True)
                box.addWidget(label)
                field = QPlainTextEdit(json.dumps({"action":"replace","path":self.path,"op":"identity"},indent=2))
                field.setAccessibleName("Edit JSON")
                box.addWidget(field)
                buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel)
                buttons.accepted.connect(dialog.accept)
                buttons.rejected.connect(dialog.reject)
                box.addWidget(buttons)
                if dialog.exec():
                    self.apply_edit(json.loads(field.toPlainText()))
            elif action == "zero":
                self.apply_edit({"action":"replace","path":self.path,"op":"zero","bindings":[]})
            elif action == "duplicate_block" and self.path.startswith("blocks."):
                self.apply_edit({"action":action,"index":int(self.path.split(".")[1])})
            else:
                self.apply_edit({"action":action})
        except (ValueError,KeyError,TypeError,IndexError) as error:
            self.crumb.setText(f"Cannot apply edit · {error}")

    def dispatch(self,operation):
        self.submit.emit(operation,{"model":self.info.get("model",""),"revision":self.revision,
                                    "edits":list(self.edits)})
