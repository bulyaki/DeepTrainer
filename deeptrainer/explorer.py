"""Linked visual views of one checkpoint revision and one measured prompt."""
from PySide6.QtCore import Qt, Signal, QSignalBlocker
from PySide6.QtWidgets import (QWidget, QHBoxLayout, QVBoxLayout, QLabel, QLineEdit,
    QComboBox, QStackedWidget, QScrollArea, QPushButton, QButtonGroup,
    QProgressBar)
from .model_map import ModelMap, KINDS, TEAL, MUTED, GOLD, TEXT
from .lens import COLORS, LensChart, token


def caption(layout, text="", color=MUTED, size=13, bold=False, wrap=False):
    widget = QLabel(text)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    widget.setWordWrap(wrap)
    widget.setStyleSheet(f"color:{color};font-size:{size}px;font-weight:{650 if bold else 400}")
    layout.addWidget(widget)
    return widget


def row(layout, gap=8):
    line = QHBoxLayout()
    line.setSpacing(gap)
    layout.addLayout(line)
    return line


def button(layout, text, callback):
    widget = QPushButton(text)
    widget.clicked.connect(lambda:callback())
    layout.addWidget(widget)
    return widget


def choices(layout, name):
    widget = QComboBox()
    widget.setAccessibleName(name)
    widget.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    widget.setMinimumContentsLength(7)
    layout.addWidget(widget)
    return widget


class Explorer(QScrollArea):
    analyze = Signal(dict)
    inspect = Signal(str)
    tensor = Signal(str)
    modes = ("map", "attention", "similarity", "changes", *LensChart.views)

    def __init__(self):
        super().__init__()
        self.setWidgetResizable(True)
        self.setFrameShape(QScrollArea.Shape.NoFrame)
        body = QWidget()
        body.setMinimumSize(950,650)
        body.setObjectName("explorer")
        self.setWidget(body)
        self.setStyleSheet("""
            #explorer {background:#101925}
            #details {background:#172435;border:1px solid #2a3b4f;border-radius:11px}
            QPushButton:checked {color:#75ecd3;background:#183c3d;border:1px solid #3e8d80;font-weight:650}
            QComboBox,QLineEdit {background:#101b29;padding:6px}
            QPushButton {padding:6px 10px}
        """)
        self.info = {}
        self.data = self.jid = None
        self.mode = "map"
        outer = QVBoxLayout(body)
        outer.setContentsMargins(20,14,20,16)
        outer.setSpacing(12)
        header = row(outer,18)
        self.title = caption(header,"Model explorer",TEXT,22,True)
        self.meta = caption(header)
        header.addStretch()
        self.revision = caption(header)
        tools = row(outer)
        self.prompt_label = caption(tools,"Prompt",TEXT,13,True)
        self.prompt = QLineEdit()
        self.prompt.setMaxLength(4096)
        self.prompt.setAccessibleName("Prompt for visual analysis")
        self.prompt.returnPressed.connect(self.request)
        self.prompt.textEdited.connect(self.invalidate)
        tools.addWidget(self.prompt,1)
        self.run = button(tools,"Analyze prompt",self.request)
        self.run.setObjectName("primary")
        self.position = choices(tools,"Prediction after token")
        self.position.setMinimumWidth(165)
        self.position.currentIndexChanged.connect(self.redraw)
        self.message = caption(outer,"",GOLD,13,False,True)
        self.message.hide()
        modes = row(outer,5)
        self.buttons = QButtonGroup(self)
        for i,name in enumerate(("3D model","Attention","Similar tokens","Layer changes",
                                  "Token flow","Logit lens","Head effects")):
            b = button(modes,name,lambda i=i:self.switch(i))
            b.setCheckable(True)
            self.buttons.addButton(b,i)
        self.buttons.button(0).setChecked(True)
        modes.addStretch()
        self.layer = choices(modes,"Layer")
        self.layer.currentIndexChanged.connect(self.choose_layer)
        self.head = choices(modes,"Attention head")
        self.head.currentIndexChanged.connect(self.redraw)
        area = row(outer,14)
        outer.setStretchFactor(area,1)
        left = QVBoxLayout()
        area.addLayout(left,1)
        self.scene = ModelMap()
        self.chart = LensChart()
        self.stack = QStackedWidget()
        self.stack.addWidget(self.scene)
        self.stack.addWidget(self.chart)
        self.scene.picked.connect(lambda i:self.stage.setCurrentIndex(i))
        self.scene.headPicked.connect(self.head.setCurrentIndex)
        self.chart.picked.connect(self.position.setCurrentIndex)
        self.chart.depth.connect(self.layer.setCurrentIndex)
        self.chart.comparison.connect(self.choose_head)
        left.addWidget(self.stack,1)
        footer = row(left)
        self.tip = caption(footer,wrap=True)
        footer.setStretchFactor(self.tip,1)
        self.focus = button(footer,"Focus on selection",self.zoom_points)
        self.focus.setCheckable(True)
        self.home = button(footer,"Reset view",self.scene.reset)
        self.values = button(footer,"View values…",self.chart.values)
        panel = QWidget()
        panel.setObjectName("details")
        panel.setFixedWidth(330)
        area.addWidget(panel)
        side = QVBoxLayout(panel)
        side.setContentsMargins(17,16,17,16)
        side.setSpacing(9)
        self.kicker = caption(side,"FOLLOW THE MODEL",TEAL,12,True)
        self.stage = choices(side,"Selected processing stage")
        self.stage.currentIndexChanged.connect(self.select_stage)
        self.story = caption(side,"",TEXT,14,False,True)
        self.subtitle = caption(side,"",MUTED,13,False,True)
        self.turn_off = button(side,"Test without this head",lambda:self.request(True))
        self.sweep = button(side,"Compare all heads",lambda:self.request(sweep=True))
        self.baseline = button(side,"Restore baseline",self.request)
        self.effect = caption(side,"",GOLD,13,True,True)
        side.addSpacing(6)
        self.ranking = caption(side,"",TEAL,12,True)
        self.bars = []
        for _ in range(5):
            container = QWidget()
            items = QHBoxLayout(container)
            items.setContentsMargins(0,0,0,0)
            name = caption(items,"",TEXT,13)
            name.setFixedWidth(94)
            bar = QProgressBar()
            bar.setTextVisible(False)
            bar.setRange(0,10000)
            items.addWidget(bar,1)
            pct = caption(items,"",TEXT,13,True)
            pct.setFixedWidth(67)
            pct.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            side.addWidget(container)
            self.bars.append((container,name,bar,pct))
        self.note = caption(side,wrap=True)
        side.addStretch()
        self.bound = caption(side,"",MUTED,12,False,True)
        self.weights = choices(side,"Bound tensor")
        self.weights.currentTextChanged.connect(self.weights.setToolTip)
        links = row(side)
        self.open = button(links,"Open tensor",lambda:self.tensor.emit(self.weights.currentText()))
        self.detail = button(links,"Architecture",self.show_architecture)
        self.load({})

    def load(self, info):
        self.info = info
        self.scene.load(info)
        cfg = self.scene.cfg
        ready = bool(self.scene.parts)
        self.data = self.jid = None
        self.focus.setChecked(False)
        self.chart.focused = False
        self.chart.display("attention",None,0,0,0)
        self.message.hide()
        self.title.setText(cfg.get("family","Model explorer").upper() if ready else "Model explorer")
        self.meta.setText((f"{info['parameters']:,} parameters    /    {cfg['layers']} layers    /    "
                           f"{cfg['heads']} heads per layer    /    {cfg['width']:,} dimensions") if ready else "")
        self.revision.setText(info.get("revision","")[:10])
        self.text_mode = info.get("capabilities",{}).get("text",False)
        self.prompt_label.setText("Prompt" if self.text_mode else "Token IDs")
        self.prompt.setText(("The cat sat on the mat and the dog sat on the" if self.text_mode else
                            " ".join(str(n%cfg["vocab"]) for n in [1,3,7,3,9,5,3,7][:cfg["max_positions"]])) if ready else "")
        self.prompt.setToolTip("One to 24 tokens. "+("Enter text." if self.text_mode else
            f"Enter numbers from 0 to {cfg.get('vocab',1)-1}, separated by spaces."))
        for box,values in ((self.position,[]),(self.layer,[f"Layer {i+1}" for i in range(cfg["layers"] if ready else 0)]),
                    (self.head,[f"Head {i+1}" for i in range(cfg["heads"] if ready else 0)]),
                    (self.stage,[("Layer "+str(p["layer"]+1)+"   /   " if p["layer"] is not None else "")+p["name"]
                                 for p in self.scene.parts])):
            with QSignalBlocker(box):
                box.clear()
                box.addItems(values)
        for control in [self.stage,self.layer,self.head,self.buttons.button(0)]:
            control.setEnabled(ready)
        self.hooks = ready and info["capabilities"].get("hooks", False)
        for control in [self.run, self.prompt, *(self.buttons.button(i) for i in range(1,len(self.modes)))]:
            control.setEnabled(self.hooks)
        self.select_stage(0)
        self.switch(0)

    def part(self):
        return self.scene.parts[self.stage.currentIndex()]

    def select_stage(self,index):
        if self.scene.parts and index>=0:
            self.scene.selected = index
            self.scene.update()
            part = self.part()
            if part["layer"] is not None:
                self.layer.setCurrentIndex(part["layer"])
            self.weights.clear()
            self.weights.addItems(part["bindings"])
            self.bound.setText(f"{part['size']:,} bound parameters   ·   {len(part['bindings'])} tensors")
            self.redraw()

    def choose_layer(self,i):
        if i>=0 and self.scene.parts and self.part()["layer"]!=i:
            self.stage.setCurrentIndex(1+i*2)
        self.redraw()

    def choose_head(self,layer,head):
        self.layer.setCurrentIndex(layer)
        self.head.setCurrentIndex(head)

    def show_architecture(self):
        if self.mode=="map":
            self.inspect.emit(self.part()["path"] if self.scene.parts else "")
        else:
            layer = self.layer.currentIndex()
            if self.mode=="changes" and self.data:
                pos = self.position.currentIndex()
                layer = max(range(len(self.data["layers"])),key=lambda i:self.data["layers"][i]["change"][pos])
            self.inspect.emit(f"blocks.{layer}."+("attention" if self.mode in ("attention","flow","effects") else "output"))

    def zoom_points(self):
        self.chart.focused = self.focus.isChecked()
        self.chart.update()

    def invalidate(self):
        self.data = self.jid = None
        self.message.hide()
        self.position.clear()
        self.switch(0)

    def request(self, ablate=False, sweep=False):
        if not self.scene.parts or not self.run.isEnabled():
            return
        params = dict(model=self.info.get("model",""),revision=self.info["revision"])
        if self.text_mode:
            params["text"] = self.prompt.text()
        else:
            try:
                params["ids"] = [int(t) for t in self.prompt.text().replace(","," ").split()]
            except ValueError:
                self.notice(self.prompt.toolTip())
                return
        if ablate:
            params["ablate"] = [self.layer.currentIndex(),self.head.currentIndex()]
        if sweep:
            params["sweep"] = True
        self.analyze.emit(params)

    def notice(self,text):
        self.message.setText(text)
        self.message.setVisible(bool(text))

    def busy(self, active):
        self.prompt.setReadOnly(active)
        self.run.setEnabled(not active and self.hooks)
        self.turn_off.setEnabled(not active)
        self.sweep.setEnabled(not active)
        self.baseline.setEnabled(not active)
        self.run.setText("Measuring…" if active else "Analyze prompt")
        self.notice("Use Run → Predict with token IDs. Prompt analysis is unavailable for this architecture."
                    if self.scene.parts and not self.hooks else "")

    def measured(self,job):
        result = job["result"]
        if result["revision"]!=self.info.get("revision"):
            return
        pos = self.position.currentIndex() if self.data and result["ids"]==self.data["ids"] else -1
        self.data, self.jid = result, job["id"]
        self.text_mode = "text" in job["params"]
        self.prompt_label.setText("Prompt" if self.text_mode else "Token IDs")
        self.prompt.setText(job["params"].get("text"," ".join(map(str,result["ids"]))))
        with QSignalBlocker(self.position):
            self.position.clear()
            for i,(label,key) in enumerate(zip(result["labels"],result["ids"])):
                self.position.addItem(f"After {i+1}   ·   {token(label)}")
                self.position.setItemData(i, f"Position {i+1} · Token ID {key}",Qt.ItemDataRole.ToolTipRole)
            self.position.setCurrentIndex(pos if pos>=0 else len(result["ids"])-1)
        if result["ablate"]:
            layer,head = result["ablate"]
            self.stage.setCurrentIndex(1+2*layer)
            self.head.setCurrentIndex(head)
        self.redraw()

    def switch(self,index):
        self.mode = self.modes[index]
        self.buttons.button(index).setChecked(True)
        self.redraw()
        if index and not self.data:
            self.request()

    def rank(self,title,rows,note):
        self.ranking.setText(title)
        self.note.setText(note)
        high = max((r[1] for r in rows),default=1)
        for i,(box,name,bar,pct) in enumerate(self.bars):
            box.setVisible(i<len(rows))
            if i<len(rows):
                label,p,c,details = rows[i]
                name.setText(name.fontMetrics().elidedText(label,Qt.TextElideMode.ElideRight,93))
                box.setToolTip(details)
                bar.setValue(round(10000*p/high) if high else 0)
                bar.setStyleSheet(f"QProgressBar::chunk {{background:{c}; border-radius:2px}}")
                pct.setText(f"{100*p:.1e}%" if 0 < p < .00005 else f"{p:.2%}")

    def redraw(self):
        if not hasattr(self,"bars"):
            return
        ready = bool(self.scene.parts)
        visual = self.mode=="map"
        attention = self.mode=="attention"
        head_view = self.mode in ("attention","flow","effects")
        depth_view = self.mode in LensChart.views
        legacy = self.data and self.mode in ("lens","effects") and "effects" not in self.data
        self.home.setVisible(visual)
        self.focus.setVisible(self.mode=="similarity")
        self.position.setVisible(bool(self.data))
        self.head.setVisible(head_view or (visual and ready and self.part()["kind"]=="attention"))
        self.layer.setVisible(depth_view or self.mode in ("attention","similarity"))
        self.turn_off.setVisible(head_view and bool(self.data))
        self.values.setVisible(depth_view and bool(self.data) and not legacy)
        self.sweep.setVisible(self.mode=="effects" and bool(self.data))
        self.baseline.setVisible(head_view and bool(self.data and (self.data.get("effects") or self.data["ablate"])))
        self.effect.hide()
        for control in (self.stage,self.weights,self.bound,self.open):
            control.setVisible(ready and visual)
        self.stack.setCurrentWidget(self.scene if visual else self.chart)
        self.kicker.setText("FOLLOW THE MODEL" if visual else "WHAT TO LOOK FOR")
        self.tip.setText("Drag to rotate   /   Scroll to zoom   /   Select a block to inspect it" if visual else
                         "Select a position in the chart or use the token menu to follow its prediction.")
        if not ready:
            self.story.setText(" ".join(self.info.get("diagnostics",[])) or "Waiting for a model.")
            self.subtitle.setText("Use the workbench to inspect available tensors." if self.info else "")
            self.rank("",[],"")
            return
        cfg = self.scene.cfg
        p = self.part()
        self.scene.head = self.head.currentIndex()
        self.scene.changes = [layer["change"][self.position.currentIndex()] for layer in self.data["layers"]] if self.data else []
        self.scene.update()
        if visual:
            self.story.setText({
                "tokens":f"Each token becomes a list of {cfg['width']:,} numbers. The layers below refine that list using the surrounding context.",
                "attention":f"Each of the {cfg['heads']} heads mixes information from this token and earlier tokens."
                            + (" Open Attention to see the mix for one head." if self.hooks else ""),
                "hidden":f"Each position expands to {cfg['mlp_width']:,} features. The model filters them and folds them back into {cfg['width']:,} numbers.",
                "logits":f"The final layer scores all {cfg['vocab']:,} possible next tokens. Softmax converts these scores to probabilities."
            }[p["kind"]])
            lines = "Attention and feed-forward read the same input in parallel." if cfg.get("parallel") else "Attention runs before feed-forward in each layer."
            if cfg["layers"]>7:
                lines += " The map shows seven layers around the selected stage."
            if self.scene.changes:
                self.tip.setText("Drag to rotate   /   Scroll to zoom   /   Gold bars show relative change across each layer for this token.")
                if p["layer"] is not None:
                    lines += f" Layer {p['layer']+1} changes this token by {self.scene.changes[p['layer']]:.4g} RMS."
            self.subtitle.setText(lines)
        else:
            self.chart.display(self.mode,None if legacy else self.data,self.layer.currentIndex(),
                               self.head.currentIndex(),self.position.currentIndex())
            if legacy:
                self.story.setText("This older analysis does not include these measurements.")
                self.subtitle.setText("Choose Analyze prompt to make a new recording.")
                self.rank("", [], "")
                return
            if not self.data:
                self.story.setText("Analyze a prompt to measure this model.")
                self.subtitle.setText("")
        if not self.data:
            sizes = dict.fromkeys(KINDS,0)
            seen = set()
            for part in self.scene.parts:
                for key in part["bindings"]:
                    if key not in seen:
                        sizes[part["kind"]] += self.info["tensors"][key]["elements"]
                        seen.add(key)
            self.rank("WHERE PARAMETERS LIVE",[(KINDS[k][0],n/self.info["parameters"],KINDS[k][1],f"{n:,} parameters")
                      for k,n in sizes.items()], "Shared weights count once, at embedding." if cfg.get("tied_output") else "Each parameter is counted once.")
            if visual:
                self.note.setText(self.note.text()+"\n\nAnalyze a prompt to see the five most likely next tokens.")
            return
        pos = self.position.currentIndex()
        if pos<0:
            return
        layer,head = self.layer.currentIndex(), self.head.currentIndex()
        block = self.data["layers"][layer]
        pred = self.data["predictions"][pos]
        labels = self.data["labels"]
        def at(i):
            return f"“{token(labels[i])}” (position {i+1})"
        if self.mode=="lens":
            readout = block["lens"][pos]
            self.kicker.setText(f"READOUT    /    LAYER {layer+1}")
            self.story.setText(f"At {at(pos)}, the leading guess here is “{token(readout['label'])}” "
                               f"at {readout['p']:.3%}.")
            self.subtitle.setText("Each layer is read using the final normalization and output weights. "
                                  "Intermediate guesses are projections. Only the last layer gives the model’s answer.")
            self.tip.setText("Select a layer or use ← →. The labels beneath the lines include guesses outside the final five.")
            self.rank(f"FINAL PICKS    /    AT LAYER {layer+1}",
                [(token(t["label"]),v,COLORS[i],f"Token {t['id']}   ·   {v:.6%}")
                 for i,(t,v) in enumerate(zip(pred["top"],readout["candidates"]))],
                "Shown in final ranking order. Bars scale to the largest displayed probability at this layer.")
            return
        if self.mode=="effects":
            winner = pred["top"][0]
            self.kicker.setText(f"LAYER {layer+1}    /    HEAD {head+1}")
            self.story.setText(f"At {at(pos)}, “{token(winner['label'])}” leads at {winner['p']:.3%} with all heads.")
            count = cfg["layers"] * cfg["heads"]
            self.sweep.setVisible(count<=64)
            self.sweep.setText(f"Compare all {count} heads")
            self.subtitle.setText("Each test removes one head at all positions. "
                + ("Compare runs a separate prediction for every head." if count<=64 else
                   "Over 64 heads. Select one head per run."))
            measured = next((r for r in self.data["effects"] if (r["layer"],r["head"])==(layer,head)),None)
            self.turn_off.setVisible(measured is None)
            self.tip.setText("Select a cell or use arrow keys. Color intensity scales with absolute change.")
            if measured:
                after = measured["p"][pos]
                self.effect.setText(f"After removal   {after:.4%}   ({100*(after-winner['p']):+.4g} pp)\n"
                                    f"New top ID   {measured['winner'][pos]}   /   Total variation   {measured['tv'][pos]:.4g}")
                self.effect.show()
        elif attention or self.mode=="flow":
            row = block["attention"][head][pos]
            i = max(range(pos+1),key=row.__getitem__)
            if self.mode=="flow":
                self.tip.setText("Select a context token to trace its inputs. Use ← → to move along the prompt.")
            self.story.setText(f"At {at(pos)}, this head gives its highest weight to {at(i)} at {row[i]:.1%}.")
            self.subtitle.setText("Attention shows the mix of information. Test this head’s effect by zeroing its output at every position in a second run.")
            comparison = next((r for r in self.data.get("effects",[]) if (r["layer"],r["head"])==(layer,head)),None)
            if self.data["ablate"]==[layer,head] or comparison:
                winner = pred["top"][0]
                after = comparison["p"][pos] if comparison else pred["ablated_p"]
                self.effect.setText(f"Without this head, “{token(winner['label'])}” goes from {winner['p']:.3%} to {after:.3%} ({100*(after-winner['p']):+.4g} percentage points).")
                self.effect.show()
        elif self.mode=="similarity":
            match = block["nearest"][pos]
            self.story.setText((f"The closest direction to {at(pos)} is {at(match['index'])}. Cosine similarity is {match['cosine']:.3f}.") if match else "No other nonzero vector is available for comparison.")
            self.subtitle.setText(f"The two axes show {block['explained']:.1%} of the variation. Colors group tokens with similar values across all {cfg['width']:,} dimensions. Groups are local to this layer.")
        elif self.mode=="changes":
            changes = [b["change"][pos] for b in self.data["layers"]]
            peak = changes.index(max(changes))
            self.story.setText(f"Layer {peak+1} changes {at(pos)} most. Its root mean square change is {changes[peak]:.4g}.")
            self.subtitle.setText("This measures how far the numbers moved across each layer. A large change alone cannot tell us how much it affected the final prediction.")
        self.rank(f"NEXT TOKEN   /   AFTER POSITION {pos+1}",
            [(token(t["label"]),t["p"],GOLD if i==0 else TEAL,f"Token {t['id']}   ·   {t['p']:.6%}") for i,t in enumerate(pred["top"])],
            f"Uncertainty is {pred['entropy']:.2f} bits. Higher means the model spreads its guesses more widely. Bars scale to the top guess.")
