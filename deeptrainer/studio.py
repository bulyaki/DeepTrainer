"""Shared desktop and scoped figure controls for committed research measurements."""
import base64
from importlib import import_module
import json
from pathlib import Path

from PySide6.QtCore import QBuffer, QIODevice, Qt
from PySide6.QtWidgets import (QComboBox,QDialog,QFileDialog,QFormLayout,QHBoxLayout,
    QLineEdit,QPlainTextEdit,QProgressBar,QScrollArea,QStackedWidget,QVBoxLayout,QWidget)

from .common import atomic_json, file_sha
from .jepa_ui import button, label, row
from .model_map import MUTED, TEAL, TEXT
from .workspace import TERMINAL, owned


TOOLS = {
    "cloud":("Embedding cloud","Explore which tokens or patches are neighbors. Compare depth and projection quality."),
    "attribution":("Causal attribution","Remove heads and MLP outputs. Measure changes to one target versus foil logit margin."),
    "hypothesis_search":("Hypothesis search","Rank interventions on discovery inputs. Test their directions on separate examples."),
    "device_trace":("Device timeline","Capture a forward pass, import a Chrome trace or replay two live TINY stages. Use Network inference for paired machines."),
    "jepa_train":("I-JEPA training","Train a predictor and adapt the final encoder blocks. Check validation loss and patch diversity together."),
    "video_study":("Video tracking","Sample a clip, drag a region on the first frame and run again. Inspect tracking confidence before sending frames to JEPA Lab."),
    "action_world":("Action planning","Compare candidate actions against a stationary control. Predictions are in latent space. This tool never controls hardware."),
}
_HELP = {
    "cloud":"Choose language for TINY or Pythia, a JEPA checkpoint for patches, or matrix for rows of numbers. Text overrides IDs. Set clusters to 0 to skip clustering. Annotate with [{\"id\":0,\"text\":\"Start\"}].",
    "attribution":"Blank model uses TINY. −1 chooses the last prediction, all source positions or the two top tokens. Components such as L0H0 and L1M select a subset.",
    "hypothesis_search":"Use arrays of token sequences or Pythia prompts. −1 locks the contrast on the first discovery example. Use a larger budget for Pythia.",
    "device_trace":"CPU and CUDA use TINY with a blank model. CUDA requires kernel tracing. Choose recording to reopen an exported stage trace.",
    "video_study":"Blank video generates a test clip. Region uses [x, y, width, height] as fractions of the frame.",
    "jepa_train":"Blank inputs use generated images. Supply separate training and validation images together. Step limit is cumulative on resume.",
    "action_world":"Blank files run a moving-dot example. For V-JEPA 2-AC choose prepared weights and both images. Each action has seven values. Start with horizon 1.",
}
_NAMES = {"ids":"Token IDs","target":"Target token","foil":"Foil token","position":"Prediction position",
          "source_position":"Source position","pairs":"Joint tests","budget":"Forward budget","top":"Shortlist",
          "steps":"Forward steps","lr":"Learning rate","ema":"Teacher EMA","roi":"Region","min_dist":"Minimum distance",
          "start":"Start","count":"Frame count","train_layers":"Trainable final blocks","max_steps":"Step limit",
          "max_seconds":"Time limit (s)","validation":"Validation","images":"Input images","depths":"Layer depths",
          "model":"Model folder","resume":"Resume folder","seed":"Random seed","checkpoint":"Checkpoint folder"}
_OPTIONS = {"method":["pca","umap","tsne"],"normalization":["none","center","zscore"],"metric":["euclidean","cosine"],"optimizer":["adamw","sgd"],
            "intervention":["zero","identity"]}
_FOLDERS = {"model","checkpoint","resume"}
_FILES = {"video","goal_image","observation","trace_file"}


def module(op):
    name = "search" if op=="hypothesis_search" else op
    return import_module("."+name+"_ui",__package__)


def example(op):
    name = "mechanisms" if op in ("hypothesis_search","attribution") else op
    return dict(import_module("."+name,__package__).EXAMPLES[op])


def followup(project,jid,selected=None,step=None):
    job = project.jobs[jid]
    data = project.result(jid)
    root = project.work(jid)
    if step is not None:
        if (job["operation"]!="jepa_train" or type(step)!=int or
                not data["resumed_from"]<step<=data["steps"] or step>=256):
            raise ValueError("Choose a resumable step saved in this run")
        return dict(job["params"],resume=str(owned(root,data["history"][step-1]["checkpoint"])),
                    max_steps=min(256,step*2))
    if job["operation"]=="jepa_train":
        return dict(family="ijepa",checkpoint=str(owned(root,data["model"])),
                    images=job["params"].get("validation",[])[:1])
    if job["operation"]!="video_study":
        raise ValueError("Choose training or sampled frames")
    names = data["frames_for_lab"]
    if (not isinstance(selected,list) or len(selected)<2 or len(selected)%2 or
            any(type(i)!=int or not 0<=i<len(names) for i in selected) or sorted(set(selected))!=selected):
        raise ValueError("Select an even number of frames in time order")
    images = []
    for i in selected:
        path = owned(root,names[i])
        if file_sha(path)!=data["frame_sha256"][i]:
            raise ValueError("Saved frame has changed")
        images.append(str(path))
    return dict(family="vjepa2",images=images,checkpoint="")


class Studio(QDialog):
    def __init__(self,window,op):
        super().__init__(window)
        self.window,self.op = window,op
        self.jid = self.displayed_job = self.data = None
        self.setWindowTitle("DeepTrainer   /   "+TOOLS[op][0])
        self.resize(1260,790)
        layout = QHBoxLayout(self)
        left = QWidget()
        left.setFixedWidth(290)
        layout.addWidget(left)
        box = QVBoxLayout(left)
        box.setContentsMargins(2,3,5,3)
        label(box,"RESEARCH    /    "+str(list(TOOLS).index(op)+1).zfill(2),TEAL,11,True)
        label(box,TOOLS[op][0],TEXT,21,True)
        label(box,TOOLS[op][1],MUTED,13,False,True)
        self.inputs = QWidget()
        self.form = QFormLayout(self.inputs)
        self.form.setContentsMargins(1,6,10,6)
        self.form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        self.form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.inputs)
        box.addWidget(scroll,1)
        self.defaults = example(op)
        self.fields = {}
        self.multi = {"images","validation"} if op=="jepa_train" else {"images"}
        templates = dict(self.defaults)
        if op=="cloud":
            templates.update(text="",checkpoint="",images=[],matrix=[],labels=[],groups=[],positions=[])
        elif op=="attribution":
            templates.update(text="")
        for key,value in templates.items():
            name = _NAMES.get(key,key.replace("_"," ").capitalize())
            opts = _OPTIONS.get(key)
            if key=="source":
                opts = (["language","ijepa","vjepa2","matrix"] if op=="cloud"
                        else ["cpu","cuda","chrome","pipeline","recording"])
            line = QHBoxLayout()
            if opts:
                field = QComboBox()
                field.addItems(opts)
            elif key in ("discovery","validation","matrix","actions") and key not in self.multi:
                field = QPlainTextEdit()
                field.setFixedHeight(74)
                field.setTabChangesFocus(True)
            else:
                field = QLineEdit()
                field.setClearButtonEnabled(True)
                field.setMaxLength(262144)
                if isinstance(value,list):
                    field.setPlaceholderText("JSON array")
            field.setAccessibleName(name)
            line.addWidget(field,1)
            if key in _FOLDERS|_FILES|self.multi:
                choose = button(line,"…",lambda k=key:self.browse(k))
                choose.setFixedWidth(34)
                choose.setAccessibleName("Browse for "+name)
            self.fields[key] = field
            self.form.addRow(name,line)
        if "source" in self.fields:
            self.fields["source"].currentTextChanged.connect(self.visibility)
        opts = row(box)
        self.reset = button(opts,"Example",lambda:self.configure({}))
        if "model" in self.fields and op!="action_world":
            self.use = button(opts,"Use active model",lambda:self.fill("model",window.info.get("model","")))
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setRange(0,100)
        box.addWidget(self.progress)
        self.status = label(box,"Ready",MUTED,12,False,True)
        controls = row(box)
        self.run = button(controls,"Run study",lambda:self.safe(self.start))
        self.run.setStyleSheet("background:#196455;color:white;font-weight:650;padding:8px;border-radius:5px")
        self.cancel = button(controls,"Cancel",lambda:window.cancel_job(self.jid))
        right = QVBoxLayout()
        layout.addLayout(right,1)
        bar = row(right)
        self.title = label(bar,"No measurement yet",TEAL,13,True)
        bar.addStretch()
        self.outputs = []
        if op in ("jepa_train","video_study"):
            self.outputs.append(button(bar,"Open in JEPA Lab",lambda:self.safe(self.lab)))
        if op=="jepa_train":
            self.outputs.append(button(bar,"Resume…",lambda:self.safe(self.resume)))
        self.outputs.extend(button(bar,title,lambda f=fmt:self.safe(lambda:self.export(f)))
                            for title,fmt in (("Save figure","png"),("Export data","json")))
        self.stack = QStackedWidget()
        right.addWidget(self.stack,1)
        intro = QWidget()
        inner = QVBoxLayout(intro)
        inner.setContentsMargins(44,25,44,25)
        inner.addStretch()
        label(inner,"01    /    Choose inputs",TEAL,18,True)
        hint = _HELP[op]
        if op=="video_study":
            from .video_study import decoder
            hint += "  "+("FFmpeg detected." if decoder() else "Install FFmpeg and ffprobe for local video.")
        label(inner,hint,TEXT,15,False,True)
        inner.addSpacing(28)
        label(inner,"02    /    Run and inspect",TEAL,18,True)
        label(inner,"Run the example or edit the inputs. Saved studies can be reopened from the Workbench job list.",TEXT,15,False,True)
        inner.addStretch()
        self.stack.addWidget(intro)
        self.plot = module(op).Plot()
        if op=="video_study":
            self.plot.configure.connect(lambda patch:self.fill("roi",patch["roi"]))
        self.stack.addWidget(self.plot)
        self.note = label(right,hint,MUTED,12,False,True)
        self.configure({})
        self.busy(False)

    def safe(self,fn):
        try:
            fn()
        except Exception as exc:
            self.status.setText(str(exc)[:320])

    def visibility(self,*_):
        src = self.fields["source"].currentText()
        for key,visible in {"model":src in ("language","cpu","cuda"),"ids":src in ("language","cpu","cuda","pipeline"),
                            "text":src=="language","images":src in ("ijepa","vjepa2"),"checkpoint":src in ("ijepa","vjepa2"),
                            "matrix":src=="matrix","depths":src!="matrix","steps":src not in ("chrome","recording"),"trace_file":src in ("chrome","recording")}.items():
            if key in self.fields:
                self.form.setRowVisible(list(self.fields).index(key),visible)

    def browse(self,key):
        if key in _FOLDERS:
            value = QFileDialog.getExistingDirectory(self,"Choose folder")
        elif key in self.multi:
            value = QFileDialog.getOpenFileNames(self,"Choose images in order")[0]
        else:
            value = QFileDialog.getOpenFileName(self,"Choose file")[0]
        if value:
            self.fill(key,value)

    def fill(self,key,value):
        w = self.fields[key]
        text = value if isinstance(value,str) else json.dumps(value,ensure_ascii=False)
        if isinstance(w,QComboBox):
            w.setCurrentText(text)
        elif isinstance(w,QPlainTextEdit):
            w.setPlainText(text)
        else:
            w.setText(text)
            w.setCursorPosition(0)

    def configure(self,params):
        if self.jid:
            raise ValueError("Wait for the running study")
        self.source_record = params.get("provenance")
        self.source_digest = None
        if self.source_record:
            from .common import digest
            self.source_digest = digest(params.get("matrix"))
        for key in self.fields:
            value = params.get(key,self.defaults.get(key,"" if key in ("text","checkpoint") else []))
            if key=="depths" and "depth" in params:
                value = [params["depth"]]
            self.fill(key,value)
        if "source" in self.fields:
            self.visibility()

    def params(self):
        result = {}
        for key,w in self.fields.items():
            if not self.form.isRowVisible(list(self.fields).index(key)):
                continue
            if isinstance(w,QComboBox):
                value = w.currentText()
            else:
                raw = w.toPlainText() if isinstance(w,QPlainTextEdit) else w.text()
                if key in _FOLDERS|_FILES|{"text"}:
                    value = raw if key=="text" else raw.strip()
                else:
                    try:
                        value = json.loads(raw)
                    except ValueError:
                        raise ValueError(f"Check {key}. Use a number or a JSON array.") from None
            if key in self.defaults or value:
                result[key] = value
        if self.op=="device_trace":
            result.setdefault("trace_file","")
        if self.source_record and result.get("source")=="matrix":
            from .common import digest
            if digest(result.get("matrix")) == self.source_digest:
                result["provenance"] = self.source_record
        if result.get("text"):
            result.pop("ids",None)
        return result

    def busy(self,busy):
        for w in (self.inputs,self.run,self.reset,getattr(self,"use",None)):
            if w:
                w.setEnabled(not busy)
        self.cancel.setEnabled(busy)
        for w in self.outputs:
            w.setEnabled(self.data is not None and not busy)

    def start(self):
        self.jid = self.window.submit(self.op,self.params())
        if self.jid:
            self.busy(True)
            self.status.setText("Queued")
            self.progress.setValue(0)

    def update_job(self,job):
        if self.jid!=job["id"]:
            return
        done = job["state"] in TERMINAL
        self.progress.setValue(100 if job["state"]=="succeeded" else int(100*job.get("fraction",0)))
        self.status.setText((job.get("error") or (job["state"] if done else job.get("message") or job["state"]))[:320])
        if done:
            self.jid = None
            self.busy(False)

    def display(self,jid):
        if self.jid:
            raise ValueError("Wait for the running study")
        data = self.window.project.result(jid)
        job = self.window.project.jobs[jid]
        if job["operation"]!=self.op:
            raise ValueError("Mismatched study")
        self.configure(job["params"])
        self.present(data,jid)

    def display_external(self,data):
        if self.op!="device_trace" or self.jid:
            raise ValueError("Device timeline is busy")
        self.configure(dict(source="recording"))
        self.present(data,None)

    def present(self,data,jid):
        self.plot.load(data)
        self.data,self.displayed_job = data,jid
        self.stack.setCurrentWidget(self.plot)
        self.title.setText("Run   /   "+jid[:10] if jid else "Paired trace   /   session only")
        self.note.setText("   ·   ".join(data.get("notes",[])[:2]))
        if self.op=="cloud" and data.get("provenance"):
            source=data["provenance"]
            self.title.setText(f"Source   /   {source['operation']}   {source['job'][:10]}   /   {source['field']}")
        self.progress.setValue(100)
        self.status.setText("Measurement complete")
        self.busy(False)

    def lab(self):
        args = followup(self.window.project,self.displayed_job,getattr(self.plot,"selected",None))
        self.window.open_jepa(args)

    def resume(self):
        project = self.window.project

        step = self.plot.control({})["step"]
        if step<=self.data["resumed_from"]:
            raise ValueError("Reopen the earlier run to resume from that checkpoint")
        if step>=256:
            raise ValueError("Reached the 256-step limit")
        self.configure(followup(project,self.displayed_job,step=step))
        self.status.setText(f"Ready to continue from step {step}. Adjust the limit and run.")

    def capture(self):
        buffer = QBuffer()
        buffer.open(QIODevice.OpenModeFlag.WriteOnly)
        if not self.plot.grab().save(buffer,"PNG"):
            raise ValueError("Figure capture failed")
        return bytes(buffer.data())

    def export(self,fmt):
        filename = QFileDialog.getSaveFileName(self,"Save measurement",self.op+"."+fmt)[0]
        if filename:
            if fmt=="json":
                atomic_json(Path(filename),self.data)
            else:
                Path(filename).write_bytes(self.capture())
            self.status.setText("Saved "+Path(filename).name)


def render(window,jid,settings=None,capture=False,external=None):
    if type(capture)!=bool or (settings is not None and not isinstance(settings,dict)):
        raise ValueError("Invalid figure settings")
    op = "device_trace" if external is not None else window.project.jobs[jid]["operation"]
    dialog = window.open_studio(op)
    if external is None:
        dialog.display(jid)
    else:
        dialog.display_external(external)
    result = dict(view=dialog.plot.control({} if settings is None else settings))
    if capture:
        result["png"] = base64.b64encode(dialog.capture()).decode("ascii")
    return result
