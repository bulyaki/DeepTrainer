"""Guided operations on the existing project worker, with verified result handoffs."""
import json
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QFileDialog,
    QFormLayout, QHBoxLayout, QLineEdit, QListWidget, QListWidgetItem, QPlainTextEdit,
    QProgressBar, QScrollArea, QSplitter, QVBoxLayout, QWidget)

from .lab_results import Result, action, plain
from .workspace import TERMINAL

ACTIONS = {
    "graph_inspect": ("3D architecture", "Explore the active checkpoint or choose a file. Double-click a group to see its contents. FX traces the built-in decoder only."),
    "graph_compare": ("Compare architectures", "Select two files or folders. Compare nodes by their stable IDs and inspect the fields that changed."),
    "repository_search": ("Search other repositories", "Send these filters to ModelScope or Civitai. Task is a tag on Civitai. Select a result to inspect its files."),
    "repository_files": ("Repository files", "Request file metadata from the selected service. Revisions may refer to a mutable branch."),
    "library_plan": ("Plan Hub download", "Request an immutable file plan from Hugging Face. Check license, revision, size and dependencies before transfer. Credentials come from the operator environment."),
    "library_download": ("Download verified snapshot", "Download the reviewed plan into the local library. An interrupted transfer can resume with the same ID."),
    "library_inventory": ("Local model library", "Leave the folder blank for managed revisions. Verification rereads the files and checks their digests."),
    "framework_capabilities": ("Framework availability", "Check the installed research packages, supported model families, execution devices and providers."),
    "framework_generate": ("Generate text", "Choose a local Transformers folder with SafeTensors, tokenizer and configuration. No repository scripts are loaded."),
    "framework_diffuse": ("Generate image", "Choose a local Diffusers pipeline root containing model_index.json and its components."),
    "framework_onnx": ("ONNX Runtime", "Inspect the file first. To execute, enter named input arrays and clear Inspect only."),
    "comfy_run": ("ComfyUI workflow", "Run submits this API workflow to the configured ComfyUI server. Review every node before sending."),
    "feature_study": ("Feature interventions", "Compare two token sequences on TINY or Pythia. Positive effects increase the target margin. A single pair cannot establish generality."),
    "separation_study": ("Functional partitioning", "Enter device weight limits in bytes and overlap percentages. Compare held-out drift and predicted communication before exporting a compact route."),
    "serving_profiles": ("Connected services", "Inspect configured server addresses and capabilities without contacting the servers."),
    "serving_inventory": ("Service inventory", "Request available models, placement and topology from the selected service."),
    "serving_generate": ("Remote generation", "Send the prompt to the configured service. Check the model name against its inventory first."),
    "study_compare": ("Compare experiments", "Select completed runs to compare their metrics. Unavailable observations remain missing."),
    "study_export": ("Export study and notebook", "Create a local portable study, notebook and trace in a new run folder."),
    "study_verify": ("Verify study", "Check a project-relative bundle against its manifest and source records."),
    "study_track": ("Track experiments", "Offline mode prepares local records. Online sends selected metrics to the exact destination configured by the operator."),
}


def choices(op, key):
    if key in ("format","other_format"):
        return ["auto","safetensors","gguf","onnx","fx","export"]
    if key=="provider":
        if op.startswith("repository"):
            return ["modelscope","civitai"]
        if op.startswith("serving"):
            return ["vllm","sglang","exo","gpustack"]
    if key=="backend":
        return ["native","transformer_lens","nnsight"] if op=="feature_study" else ["mlflow","wandb","otlp"]
    if key=="site":
        return ["output","hidden"]
    if key=="device":
        return ["cpu","mps","cuda"]
    return []


class ModelLab(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.setWindowTitle("DeepTrainer · Model Lab")
        self.resize(1220,800)
        self.jid = self.result = None
        layout = QVBoxLayout(self)
        head = QHBoxLayout()
        layout.addLayout(head)
        self.operation = QComboBox()
        self.operation.setAccessibleName("Model Lab operation")
        for op,(title,_) in ACTIONS.items():
            self.operation.addItem(title, op)
        self.operation.activated.connect(lambda:self.configure(self.operation.currentData()))
        head.addWidget(self.operation)
        action(head,"Hugging Face…", window.open_hub)
        action(head,"Split planner…", window.open_planner)
        self.history = QComboBox()
        self.history.setAccessibleName("Reopen a completed Model Lab run")
        self.history.activated.connect(self.reopen)
        head.addWidget(self.history,1)
        self.folder = action(head,"Run folder",lambda:window.folder(self.result.jid))
        self.folder.setEnabled(False)
        split = QSplitter()
        layout.addWidget(split,1)
        left = QWidget()
        controls = QVBoxLayout(left)
        controls.setContentsMargins(0,4,6,0)
        self.note = plain()
        controls.addWidget(self.note)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setMinimumWidth(275)
        controls.addWidget(self.scroll,1)
        row = QHBoxLayout()
        controls.addLayout(row)
        self.run = action(row, "Run", self.start)
        self.run.setObjectName("primary")
        self.stop = action(row,"Cancel",lambda:window.cancel_job(self.jid))
        self.stop.setEnabled(False)
        split.addWidget(left)
        right = QWidget()
        self.output = QVBoxLayout(right)
        self.output.setContentsMargins(4,0,0,0)
        self.title = plain("Choose an operation and run it, or reopen a completed run above.")
        self.output.addWidget(self.title)
        self.placeholder = plain("The result will appear here. You can continue working while the job runs.")
        self.placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.output.addWidget(self.placeholder,1)
        self.next_actions = QHBoxLayout()
        self.output.addLayout(self.next_actions)
        split.addWidget(right)
        split.setSizes([330,850])
        self.status = plain()
        layout.addWidget(self.status)
        self.progress = QProgressBar()
        self.progress.hide()
        layout.addWidget(self.progress)
        self.refresh_history()

    def refresh_history(self):
        self.history.clear()
        self.history.addItem("Reopen run…",None)
        for job in reversed(self.window.project.jobs.values()):
            if job["operation"] in ACTIONS and job["state"]=="succeeded":
                self.history.addItem(self.describe(job),job["id"])

    @staticmethod
    def describe(job):
        return f"{job['created'][:19].replace('T',' ')}   ·   {job['operation'].replace('_',' ')}   ·   {job['id'][:8]}"

    def reopen(self, i):
        jid = self.history.itemData(i)
        if jid:
            self.window.safe(self.display,jid)

    def configure(self, op, params=None):
        examples = (self.window.project.hello or {}).get("examples",{})
        self.operation.setCurrentIndex(self.operation.findData(op))
        note = ACTIONS[op][1]
        if op.startswith("library_"):
            from .library_preferences import root
            try:
                note += f"\nLibrary · {root()}"
            except (OSError, ValueError) as exc:
                note += f"\n{exc}"
            note += "\nChoose the library folder in Hugging Face…"
        self.note.setText(note)
        self.op = op
        self.fields = {}
        form = QWidget()
        self.scroll.setWidget(form)
        grid = QFormLayout(form)
        grid.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        grid.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        if op not in examples:
            grid.addRow(plain("Operation unavailable. Reconnect the project worker and select again."))
            self.run.setEnabled(False)
            return
        self.run.setEnabled(not self.jid)
        defaults = dict(examples[op])
        if "model" in defaults and op not in ("framework_diffuse","framework_onnx","serving_generate"):
            model = (self.window.info or {}).get("model","")
            defaults["model"] = str(Path(model).parent) if op=="framework_generate" and model and Path(model).is_file() else model
        if op=="study_track":
            defaults.setdefault("destination","")
        if "jobs" in defaults:
            defaults["jobs"] = []
        if op=="study_verify":
            defaults["bundle"] = ""
        defaults.update(params or {})
        for key,value in defaults.items():
            title = key.replace("_"," ").capitalize()
            options = choices(op,key)
            if key=="jobs":
                edit = QListWidget()
                edit.setSelectionMode(QAbstractItemView.SelectionMode.MultiSelection)
                edit.setMinimumHeight(205)
                for job in reversed(self.window.project.jobs.values()):
                    if job["state"]=="succeeded":
                        item = QListWidgetItem(self.describe(job),edit)
                        item.setData(Qt.ItemDataRole.UserRole,job["id"])
                        item.setToolTip(job["id"])
                        item.setSelected(job["id"] in value)
            elif options:
                edit = QComboBox()
                edit.addItems(options)
                edit.setCurrentText(value)
            elif isinstance(value,bool):
                edit = QCheckBox(title)
                edit.setChecked(value)
            elif isinstance(value,(dict,list)):
                edit = QPlainTextEdit(json.dumps(value, ensure_ascii=False))
                edit.setFixedHeight(175 if key=="workflow" else 67)
                title += " · JSON"
            else:
                edit = QLineEdit(str(value))
                if key=="model" and not value and op in ("graph_inspect","graph_compare","feature_study","separation_study"):
                    edit.setPlaceholderText("Built-in TINY")
            edit.setAccessibleName(title)
            self.fields[key] = (edit,type(value))
            if isinstance(edit,QCheckBox):
                grid.addRow(edit)
            else:
                grid.addRow(title,edit)
            if key in ("model","other","root") and op!="serving_generate":
                row = QHBoxLayout()
                if key!="root" and op not in ("framework_generate","framework_diffuse"):
                    action(row,"File…",lambda e=edit:self.browse(e,False))
                if op!="framework_onnx":
                    action(row,"Folder…",lambda e=edit:self.browse(e,True))
                grid.addRow(row)
            if key=="workflow":
                grid_row = QHBoxLayout()
                action(grid_row, "Load API workflow…",lambda e=edit:self.workflow(e))
                grid.addRow(grid_row)

    def workflow(self, edit):
        path = QFileDialog.getOpenFileName(self,"Choose ComfyUI API workflow","","JSON (*.json)")[0]
        if path:
            try:
                with open(path,encoding="utf-8") as f:
                    text = f.read(256*1024+1)
                if len(text)>256*1024:
                    raise ValueError("Workflow too large")
                edit.setPlainText(json.dumps(json.loads(text),ensure_ascii=False,indent=2))
            except (OSError,ValueError) as exc:
                self.status.setText(str(exc))

    def browse(self, edit, directory):
        path = (QFileDialog.getExistingDirectory(self,"Choose local folder") if directory else
                QFileDialog.getOpenFileName(self,"Choose model","","Model files (*.safetensors *.index.json *.onnx *.gguf *.pt2);;All files (*)")[0])
        if path:
            edit.setText(path)

    def params(self):
        result = {}
        for key,(edit,kind) in self.fields.items():
            try:
                if isinstance(edit,QListWidget):
                    value = [item.data(Qt.ItemDataRole.UserRole) for item in edit.selectedItems()]
                elif isinstance(edit,QCheckBox):
                    value = edit.isChecked()
                elif isinstance(edit,QComboBox):
                    value = edit.currentText()
                elif isinstance(edit,QPlainTextEdit):
                    value = json.loads(edit.toPlainText())
                else:
                    value = kind(edit.text())
            except ValueError:
                raise ValueError(f"Check the value of {key.replace('_',' ')}") from None
            result[key] = value
        return result

    def start(self):
        if self.jid:
            return
        try:
            params = self.params()
            self.jid = self.window.submit(self.op,params)
        except ValueError as exc:
            self.status.setText(str(exc))
            return
        if self.jid:
            self.update_job(self.window.project.jobs[self.jid])

    def update_job(self, job):
        if self.jid!=job["id"]:
            return
        terminal = job["state"] in TERMINAL
        self.progress.setVisible(not terminal)
        self.run.setEnabled(terminal)
        self.stop.setEnabled(not terminal)
        self.status.setText(job.get("error") or (job["state"].capitalize() if terminal else job.get("message",job["state"])))
        self.progress.setRange(0,100 if "fraction" in job else 0)
        self.progress.setValue(int(job.get("fraction",0)*100))
        if terminal:
            self.jid = None
            if job["state"]=="succeeded":
                self.window.safe(self.display,job["id"])

    def display(self,jid):
        panel = Result(self.window.project,jid)
        job = self.window.project.jobs[jid]
        self.configure(panel.op,job["params"])
        self.refresh_history()
        self.history.setCurrentIndex(self.history.findData(jid))
        self.title.setText(self.describe(job))
        self.folder.setEnabled(True)
        if self.result:
            self.output.removeWidget(self.result)
            self.result.deleteLater()
        self.result = panel
        self.placeholder.hide()
        self.output.insertWidget(1,panel,1)
        while self.next_actions.count():
            self.next_actions.takeAt(0).widget().deleteLater()
        op, data = panel.op, panel.data
        def next_step(text, callback):
            return action(self.next_actions,text,callback)
        def selected():
            return panel.records[panel.grid.currentRow()] if panel.grid and panel.grid.currentRow()>=0 else {}
        if op=="repository_search" and panel.records:
            next_step("Inspect selected files…", lambda:self.configure("repository_files",
                      {k:selected()[k] for k in ("provider","repo","revision")}))
        if op=="library_plan":
            def review():
                from .library_preferences import root
                try:
                    folder = str(root())
                    if data.get("root", folder) != folder:
                        self.status.setText("Library changed. Select the original folder or create another plan.")
                        return
                except (OSError, ValueError) as exc:
                    self.status.setText(str(exc))
                    return
                self.configure("library_download", dict(plan=data["plan"]))
                self.note.setText(f"{data['repo']} · {data['revision']}\n{data.get('access', 'Check Hub access')}\n"
                                  f"License {data.get('license') or 'unknown'} · {data['bytes']:,} bytes\n"
                                  f"Destination · {folder}\nRun to download or resume this revision.")
            next_step("Review transfer…", review)
        if op in ("library_download","library_inventory"):
            def current():
                return data if op=="library_download" else selected()

            def route(what):
                name = current().get("model")
                if not name or current().get("status")=="invalid":
                    self.status.setText("Select an intact local checkpoint.")
                elif what=="import_model":
                    self.window.submit(what,dict(model=name))
                elif what in ("framework_diffuse", "framework_generate"):
                    self.configure(what,dict(model=str(Path(name).parent)))
                else:
                    self.configure(what,dict(model=name))

            graph = next_step("View architecture…",lambda:route("graph_inspect"))
            checkpoint = next_step("Import checkpoint",lambda:route("import_model"))
            generate = next_step("Prepare text generation…",lambda:route("framework_generate"))
            onnx = next_step("Inspect ONNX inputs…",lambda:route("framework_onnx"))
            pipeline = next_step("Prepare image generation…",lambda:route("framework_diffuse"))

            def update_actions():
                entry = current()
                name = entry.get("model","") if entry.get("status")!="invalid" else ""
                is_pipeline = Path(name).name=="model_index.json"
                graph.setVisible(bool(name) and not is_pipeline)
                checkpoint.setVisible(name.endswith((".safetensors",".safetensors.index.json")))
                generate.setVisible(Path(name).name in ("model.safetensors", "model.safetensors.index.json"))
                onnx.setVisible(name.endswith(".onnx"))
                pipeline.setVisible(is_pipeline)

            if panel.grid:
                panel.grid.itemSelectionChanged.connect(update_actions)
            update_actions()
        if op=="serving_inventory" and panel.records:
            next_step("Prepare generation…",lambda:self.configure("serving_generate",
                      dict(provider=job["params"]["provider"],model=selected().get("id") or selected().get("name",""))))
        if op=="study_export":
            next_step("Verify bundle…",lambda:self.configure("study_verify",dict(bundle=data["bundle"])))
        if op=="study_compare":
            next_step("Prepare export…",lambda:self.configure("study_export",dict(jobs=job["params"]["jobs"])))
