"""Compare exact and approximate placements with an explicit transition to deployment."""
from pathlib import Path

from PySide6.QtCore import Qt,Signal,QRectF
from PySide6.QtGui import QColor,QPainter,QPen
from PySide6.QtWidgets import (QDialog,QWidget,QVBoxLayout,QHBoxLayout,QFormLayout,QCheckBox,
    QSpinBox,QDoubleSpinBox,QPlainTextEdit,QAbstractItemView,QHeaderView,QSplitter,QLineEdit)
from .explorer import button,caption,row
from .model_map import TEXT,TEAL,GOLD,MUTED
from .split import CALIBRATION,VALIDATION,TEXT_CALIBRATION,TEXT_VALIDATION
from .views import table,populate


def size(n):
    if n>=1<<30:
        return f"{n/2**30:.2f} GiB"
    if n>=1<<20:
        return f"{n/2**20:.2f} MiB"
    if n>=1024:
        return f"{n/1024:.2f} KiB"
    return f"{n} B"


class Placement(QWidget):
    """Resident weight fractions and cross-computer data path for the selected row."""
    def __init__(self):
        super().__init__()
        self.candidate = None
        self.setMinimumHeight(105)
        self.setAccessibleName("Selected placement. Bars show the fraction of original weights on each computer.")

    def paintEvent(self,event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(),QColor("#0d1622"))
        if not self.candidate:
            p.setPen(QColor(MUTED))
            p.drawText(self.rect(),Qt.AlignmentFlag.AlignCenter,"Compare splits to see how the model would run on each computer.")
            return
        c = self.candidate
        n = len(c["sizes"])
        width = (self.width()-12)/n
        for i,amount in enumerate(c["sizes"]):
            a = 6+i*width
            color = QColor(TEAL if amount<=self.report["limit"] else GOLD)
            rect = QRectF(a+8,10,width-16,68)
            p.setBrush(QColor("#16283a"))
            p.setPen(QPen(color,1))
            p.drawRoundedRect(rect,6,6)
            p.setPen(color)
            font = self.font()
            font.setPixelSize(12)
            font.setBold(True)
            p.setFont(font)
            center = Qt.AlignmentFlag.AlignCenter
            p.drawText(QRectF(a,14,width,18),center,f"PC {i+1}")
            p.setPen(QColor(TEXT))
            font.setBold(False)
            p.setFont(font)
            if c["id"]=="pipeline":
                stage = self.report["plan"]["stages"][i]
                label = f"L{stage['start']+1} – {stage['stop']}"
            elif c["id"]=="sync":
                label = "All layers"
            else:
                label = f"{1-sum(c['dependencies'][i]):.0%} local"
            p.drawText(QRectF(a,33,width,18),center,label)
            bar = QRectF(a+17,58,width-34,6)
            p.fillRect(bar,QColor("#314559"))
            bar.setWidth(bar.width()*amount/self.report["model_bytes"])
            p.fillRect(bar,color)
            if i<n-1:
                p.setPen(QColor(GOLD))
                p.drawText(QRectF(a+width-10,25,20,26),center,{"pipeline":"→","sync":"↔"}.get(c["id"],""))
        p.setPen(QColor(MUTED))
        p.drawText(QRectF(0,80,self.width(),23),Qt.AlignmentFlag.AlignCenter,
                   "Bars show the fraction of the original weights stored on each computer.")


class SplitWindow(QDialog):
    submit = Signal(dict)
    network = Signal(str)
    folder = Signal(str)
    cancel = Signal()

    def __init__(self,parent=None):
        super().__init__(parent)
        self.setWindowTitle("DeepTrainer  /  Split planner")
        self.resize(1210,809)
        self.setMinimumSize(960,640)
        self.job_id = self.report = self.source = None
        self.opts = {}
        outer = QVBoxLayout(self)
        outer.setContentsMargins(18,15,18,16)
        outer.setSpacing(10)
        top = row(outer)
        caption(top,"Split planner",TEXT,22,True)
        self.meta = caption(top)
        top.addStretch()
        self.open = button(top,"Run folder",lambda:self.folder.emit(self.job_id))
        self.pair = button(top,"Network inference…",lambda:self.network.emit(self.manifest))
        body = QSplitter()
        outer.addWidget(body,1)
        self.controls = controls = QWidget()
        left = QVBoxLayout(controls)
        left.setContentsMargins(0,5,14,0)
        left.setSpacing(7)
        caption(left,"COMPUTERS & LINK",TEAL,12,True)
        settings = QFormLayout()
        left.addLayout(settings)
        for k,text,low,high,value in (
                ("nodes","Computers",2,8,2),("memory_mib","Weights per PC (MiB)",1,1048576,2048),
                ("tokens","Prefill tokens",1,128,12),("mbps","Bandwidth (Mbit/s)",1,1000000,1000),
                ("latency_ms","One-way delay (ms)",0,10000,1),
                ("overlap","Extra units (%)",0,90,50),("max_tv","Max drift (%)",0,100,5)):
            v = QDoubleSpinBox() if k in ("latency_ms","max_tv") else QSpinBox()
            v.setRange(low,high)
            v.setValue(value)
            v.setAccessibleName(text)
            v.valueChanged.connect(self.invalidate)
            settings.addRow(text,v)
            self.opts[k] = v
        self.profile = QCheckBox("Measure prompt dependencies")
        self.profile.setChecked(True)
        self.profile.toggled.connect(self.invalidate)
        left.addWidget(self.profile)
        self.sweep = QCheckBox("Sweep 0, 25, 50, 75 and 90% overlap")
        self.sweep.setToolTip("Also test your Extra units setting. Each layout uses the same held-out examples.")
        self.profile.toggled.connect(self.sweep.setEnabled)
        self.sweep.toggled.connect(self.invalidate)
        left.addWidget(self.sweep)
        self.compare_ids = QLineEdit()
        self.compare_ids.setAccessibleName("Token IDs for local and split comparison on export")
        self.compare_ids.setPlaceholderText("Optional IDs to verify on export, e.g. 1 3 7")
        self.compare_ids.setToolTip("Compare every exported logit with the original model. "
                                    "Leave blank if the full model does not fit locally.")
        self.compare_ids.textChanged.connect(self.invalidate)
        left.addWidget(self.compare_ids)
        self.help = caption(left,"",MUTED,12,False,True)
        self.train,self.test = QPlainTextEdit(),QPlainTextEdit()
        for name,field in (("CALIBRATION",self.train),("HELD-OUT CHECKS",self.test)):
            caption(left,name,TEAL,11,True)
            field.setAccessibleName(name)
            field.setMinimumHeight(56)
            field.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
            field.textChanged.connect(self.invalidate)
            self.profile.toggled.connect(field.setEnabled)
            left.addWidget(field,1)
        self.compare = button(left,"Compare splits",lambda:self.request(False))
        self.compare.setObjectName("primary")
        body.addWidget(controls)
        pane = QWidget()
        right = QVBoxLayout(pane)
        right.setContentsMargins(12,4,0,0)
        right.setSpacing(9)
        self.title = caption(right,"",TEXT,17,True,True)
        self.reason = caption(right,"",MUTED,13,False,True)
        self.diagram = Placement()
        right.addWidget(self.diagram)
        self.grid = table("Compare placement strategies")
        self.grid.verticalHeader().hide()
        self.grid.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.grid.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.grid.currentCellChanged.connect(self.show_candidate)
        self.grid.setMinimumHeight(125)
        right.addWidget(self.grid,3)
        self.description = caption(right,"",TEXT,14,False,True)
        self.pieces = table("Assignment per computer")
        self.pieces.verticalHeader().hide()
        self.pieces.setMinimumHeight(104)
        right.addWidget(self.pieces,1)
        self.notes = caption(right,"",MUTED,13,False,True)
        self.hint = caption(right,"",GOLD,13,False,True)
        self.preview = QWidget()
        line = QHBoxLayout(self.preview)
        line.setContentsMargins(0,0,0,0)
        self.prompt = QLineEdit()
        self.prompt.setMaxLength(4096)
        self.prompt.setAccessibleName("Fresh prompt for the exported compact decoders")
        line.addWidget(self.prompt,1)
        self.run_saved = button(line,"Check saved decoders",self.check_saved)
        self.prompt.returnPressed.connect(self.check_saved)
        right.addWidget(self.preview)
        actions = row(right)
        self.stop = button(actions,"Cancel",self.cancel.emit)
        actions.addStretch()
        self.compact = button(actions,"Export selected subsets",self.export_selected)
        self.compact.setToolTip("Revalidate the selected approximate layout and write local SafeTensors decoders.")
        self.export = button(actions,"Export exact pipeline",lambda:self.request(True))
        body.addWidget(pane)
        body.setSizes([302,875])
        body.setChildrenCollapsible(False)
        self.invalidate()

    def load(self,info):
        self.job_id = None
        self.source = info
        cfg = info.get("config",{})
        capabilities = info.get("capabilities",{})
        ready = capabilities.get("partition", capabilities.get("run", False) and cfg.get("layers",0)>=2)
        routing = capabilities.get("hooks", False)
        self.profile.setEnabled(routing)
        self.profile.setChecked(routing)
        self.opts["overlap"].setEnabled(routing)
        self.opts["max_tv"].setEnabled(routing)
        self.compare_ids.clear()
        self.opts["nodes"].setMaximum(min(8,max(2,cfg["layers"])) if ready else 2)
        self.opts["tokens"].setMaximum(min(128,cfg["max_positions"]) if ready else 128)
        text = info.get("capabilities",{}).get("text")
        self.prompt.clear()
        self.prompt.setPlaceholderText("Fresh text prompt" if text else "Fresh token IDs")
        self.train.setPlainText("\n".join(TEXT_CALIBRATION if text else CALIBRATION))
        self.test.setPlainText("\n".join(TEXT_VALIDATION if text else VALIDATION))
        self.meta.setText(f"{cfg.get('family','').upper()}   /   {cfg.get('layers',0)} layers   /   "
                          f"{size(info.get('parameters',0)*4)} FP32   /   {info.get('revision','')[:10]}")
        self.help.setText(("One text prompt per line." if text else "One sequence of token IDs per line.")+
                          " Use distinct examples. Disable measurements for a structure-only plan.")
        if ready and not routing:
            self.help.setText("Exact layer splits only. Enter token IDs above to check logits during export.")
        self.invalidate()
        self.controls.setEnabled(ready)
        if not ready:
            self.hint.setText("Select a mapped model with two or more layers.")

    def invalidate(self):
        self.report = None
        self.diagram.candidate = None
        self.diagram.update()
        self.manifest = ""
        self.pair.setEnabled(False)
        self.open.setEnabled(False)
        self.export.setEnabled(False)
        self.compact.hide()
        self.preview.hide()
        self.saved = None
        self.stop.hide()
        self.title.setText("Which parts need each other?")
        self.reason.setText("Compare sending one signal between groups of layers, sharing work inside each layer, "
                            "and giving each computer its own subset of heads and features.")
        self.grid.clear()
        self.grid.setRowCount(0)
        self.grid.setColumnCount(0)
        self.pieces.clear()
        self.pieces.setRowCount(0)
        self.pieces.setColumnCount(0)
        self.description.setText("Extra units let a computer keep some of the features assigned to other computers. "
                                 "50% copies half of each missing set, rounded down.")
        self.notes.setText("We group prompts by the model’s internal responses. Each group gets a smaller decoder. "
                           "Separate examples test whether its next-token predictions still agree with the full model.")
        self.hint.setText("Planning runs locally. Export writes weight files. Deployment is a separate action.")
        if self.source and not self.source.get("capabilities",{}).get("hooks"):
            self.title.setText("Exact layer pipeline")
            self.reason.setText("Compare layer boundaries and estimate memory and link costs.")
            self.description.clear()
            self.notes.clear()

    def check_saved(self):
        if not self.saved or not self.controls.isEnabled():
            return
        if not self.prompt.text().strip():
            self.hint.setText("Enter a prompt to compare the saved subset with the full model.")
            return
        self.submit.emit(dict(model=self.source.get("model",""),revision=self.source["revision"],
                              probe=dict(self.saved, prompt=self.prompt.text())))

    def export_selected(self):
        i = self.grid.currentRow()
        if self.report and i >= 0:
            self.request(False,self.report["candidates"][i]["id"])

    def request(self,export,compact=""):
        if self.job_id and not self.controls.isEnabled():
            return
        params = {key:box.value() for key,box in self.opts.items()}
        params["max_tv"] /= 100
        if export and self.compare_ids.text().strip():
            try:
                params["compare_ids"] = [int(x) for x in self.compare_ids.text().replace(",", " ").split()]
                if not params["compare_ids"]:
                    raise ValueError
            except ValueError:
                self.hint.setText("Enter space-separated integer IDs for the export comparison.")
                return
        params.update(model=self.source.get("model",""),revision=self.source["revision"],
                      profile=self.profile.isChecked(),export=export,compact=compact,
                      sweep=self.sweep.isChecked() and self.profile.isChecked(),
                      calibration=self.train.toPlainText().splitlines(),validation=self.test.toPlainText().splitlines())
        self.submit.emit(params)

    def started(self,jid):
        self.job_id = jid
        self.controls.setEnabled(False)
        self.pair.setEnabled(False)
        self.open.setEnabled(False)
        self.export.setEnabled(False)
        self.compact.setEnabled(False)
        self.preview.setEnabled(False)
        self.grid.setEnabled(False)
        self.stop.show()
        self.hint.setText("Queued…")

    def finish(self,job,folder):
        self.controls.setEnabled(True)
        self.grid.setEnabled(True)
        self.preview.setEnabled(True)
        self.stop.hide()
        self.job_id = job["id"]
        if "probe" in job.get("params",{}):
            spec = job["params"]["probe"]
            if self.saved and self.saved["digest"] == spec.get("digest"):
                self.job_id = self.export_job
                self.open.setEnabled(True)
                self.export.setEnabled(self.report["candidates"][0]["fits"])
                self.show_candidate(self.grid.currentRow())
            else:
                self.invalidate()
            if job["state"]!="succeeded":
                self.hint.setText(job.get("error") or job["state"].capitalize())
                return
            probe = job["result"]
            self.prompt.setText(spec["prompt"])
            self.hint.setText(f"{probe['decision'].capitalize()}   /   “{probe['label']}” at {probe['p']:.3%}   /   "
                              f"Route {probe['route']+1} chose ID {probe['compact_id']}, full chose {probe['exact_id']}. "
                              f"Drift {probe['tv']:.3%} against {probe['threshold']:.3%} allowed.")
            return
        if job["state"]!="succeeded":
            self.invalidate()
            self.hint.setText(job.get("error") or job["state"].capitalize())
            return
        params = job["params"]
        for k,v in self.opts.items():
            if k in params:
                v.setValue(params[k]*(100 if k=="max_tv" else 1))
        self.profile.setChecked(params.get("profile",True))
        self.sweep.setChecked(params.get("sweep",False))
        for key,w in (("calibration",self.train),("validation",self.test)):
            if key in params:
                w.setPlainText("\n".join(params[key]))
        self.report = r = job["result"]
        compact = r.get("compact")
        self.saved = (dict(path=str(Path(folder)/compact["manifest"]), digest=compact["digest"])
                      if compact else None)
        self.export_job = self.job_id
        self.preview.setVisible(bool(compact))
        self.manifest = str(Path(folder)/r["manifest"]) if r["manifest"] else ""
        self.pair.setEnabled(bool(self.manifest))
        self.open.setEnabled(True)
        self.export.setEnabled(r["candidates"][0]["fits"] and not self.manifest)
        best = next((c for c in r["candidates"] if c["id"]==r["recommended"]),None)
        self.title.setText("Suggested layout   /   "+best["name"] if best else "No suitable split at this capacity")
        self.reason.setText((f"Lowest estimated traffic within your limits. {best['messages']} internal message{'s' if best['messages']!=1 else ''} "
                             f"and {size(best['peak'])} on the largest computer. " if best else "")+" ".join(r["notes"]))
        self.grid.blockSignals(True)
        populate(self.grid,["Strategy","Peak","Copies","Internal","Link ms","Missing","Drift","Fidelity"],
                 [[c["name"],size(c["peak"]),size(c["extra"]),size(c["payload"]),f"{c['link_ms']:.3g}",
                   f"{c['missing']:.1%}" if "missing" in c else "—",
                   f"{c['max_tv']:.2%}" if "max_tv" in c else "—",c["grade"] if c["fits"] else "Over budget"]
                  for c in r["candidates"]])
        self.grid.blockSignals(False)
        self.grid.horizontalHeader().setStretchLastSection(True)
        idx = r["candidates"].index(best) if best else 0
        self.grid.item(idx,0).setForeground(QColor(TEAL if best else GOLD))
        if compact:
            idx = next(i for i,c in enumerate(r["candidates"]) if c["id"] == compact["candidate"])
        self.grid.selectRow(idx)
        self.show_candidate(idx)
        if compact:
            self.hint.setText(f"Saved {r['candidates'][idx]['name']} locally. Check a fresh prompt against the full model. "
                              "The exact result is used if the top choice changes or drift exceeds your limit.")
        elif self.manifest:
            self.hint.setText("Exact pipeline exported. Open Network inference to pair one client per stage.")
        elif not any("routes" in c for c in r["candidates"]):
            self.hint.setText("Export the pipeline to verify scores or deploy over the network.")
        else:
            self.hint.setText("Deploy the exact pipeline over the network. Select a qualifying routed row to export local decoders.")

    def show_candidate(self,i,*_):
        if not self.report or i<0:
            return
        r = self.report
        c = r["candidates"][i]
        self.compact.setVisible("routes" in c)
        self.compact.setEnabled(c["fits"] and c["grade"]=="Within sample limit" and
                                self.controls.isEnabled() and not self.saved)
        self.diagram.report = r
        self.diagram.candidate = c
        self.diagram.update()
        if c["id"]=="pipeline":
            self.description.setText("Each computer hands the next one a full sequence of hidden vectors. "
                "The cut positions minimize the largest set of weights. Shared input and output weights are copied when needed.")
            populate(self.pieces,["Computer","Layers","Receives","Produces","Weights"],
                [[i+1,f"{s['start']+1} – {s['stop']}","Token IDs" if not i else "Hidden vectors",
                  "Scores" if i==r["nodes"]-1 else "Hidden vectors",size(s["bytes"])] for i,s in enumerate(r["plan"]["stages"])])
            note = f"The controller relays about {size(r['controller_base64_bytes'])} of encoded tensors including the final scores. "
            alts = r["plan"]["alternatives"]
            if alts:
                note += f"Another cut after layer(s) {', '.join(map(str,alts[0]['cuts']))} peaks at {size(alts[0]['peak_bytes'])}."
        elif c["id"]=="sync":
            self.description.setText(f"All computers handle every prompt. They combine partial outputs {c['reductions']} times. "
                "This can preserve the computation but repeatedly waits for network replies.")
            populate(self.pieces,["Computer","Shared weights","Local part","Resident weights"],
                     [[j+1,size(c["shared"]),size(b-c["shared"]),size(b)] for j,b in enumerate(c["sizes"])])
            note = "Each reduction gathers contributions on one computer, then sends the sum back to the others."
        else:
            self.description.setText(f"Top guess matched on {c['matches']} of {c['test_count']} checks. "
                f"Worst distribution shift {c['max_tv']:.2%} (total variation). "
                f"Missing demand {c['missing']:.1%} estimates the share of activity outside each group’s assigned features.")
            stats = c.get("route_stats")
            populate(self.pieces,["Computer","Calibration","Test rows","Heads / layer","Units / layer","Missing","Drift","Weights"],
                [[j+1,", ".join(str(k+1) for k in c["groups"][j]),
                  ", ".join(str(k+1) for k,x in enumerate(c["routes"]) if x==j) or "None",
                  c["heads"][j],c["neurons"][j],f"{sum(c['dependencies'][j]):.1%}",
                  f"{stats[j]['max_tv']:.2%}" if stats and stats[j]["count"] else "—",size(b)]
                 for j,b in enumerate(c["sizes"])])
            note = "Routes use input embedding similarity. Missing demand is a proxy. Even perfect agreement on these examples cannot prove independent knowledge."
            if not c["fits"] or c["grade"]!="Within sample limit":
                note = "Compact export blocked. Every route must be tested, fit and match every top guess within the drift limit. Use the exact pipeline if it fits."
        self.pieces.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.notes.setText(note+f"\n\nCosts assume one {r['tokens']}-token FP32 prefill. Link time counts serialized internal transfers only. "
                           "Weight limits exclude runtime memory. Copies count duplicate weight bytes.")
