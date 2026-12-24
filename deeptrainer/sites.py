"""Customer-scoped controls for the network window."""
import json
from uuid import uuid4
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QInputDialog, QLineEdit, QMenu, QMessageBox, QPushButton
from .common import canonical
from .store import store_profile


class SiteControls:
    def site_controls(self, line, button, label):
        self.retries = 0
        self.bound = None
        self.tools = []
        self.dialogs = set()
        self.sites = QComboBox()
        self.sites.setAccessibleName("Customer site")
        self.sites.setMaximumWidth(205)
        self.sites.addItem("Local network","local")
        for key in self.settings.value("sites/index","").split(","):
            if len(key)==32 and key.isalnum():
                name = self.settings.value(f"sites/{key}/name","")
                if name:
                    self.sites.addItem(name,key)
        line.addWidget(self.sites)
        self.sites.currentIndexChanged.connect(self.change_site)
        site = QPushButton("Site")
        menu = QMenu(site)
        menu.addAction("Create site…",lambda:self.edit_site(True))
        menu.addAction("Rename site…",lambda:self.edit_site(False))
        menu.addAction("Report branding…",self.brand)
        menu.addAction("Measurements and upgrades…",lambda:self.tool("report"))
        site.setMenu(menu)
        line.addWidget(site)
        self.tools.extend([self.sites,site])
        line.addStretch()
        for name,key in [("Discover","discover"),("Inventory","inventory"),("Engines","engines"),
                         ("Benchmark & plan","placement"),("Experts","moe"),("Local API","api")]:
            if key != "engines" or not store_profile():
                self.tools.append(button(line,name,lambda k=key:self.tool(k)))
        self.sites.setItemText(0,self.settings.value("sites/local/name","Local network"))

    def site_key(self,key):
        return f"sites/{self.sites.currentData()}/{key}"

    def profile_key(self):
        return "pipeline/clients-v1" if self.sites.currentData()=="local" else self.site_key("profiles")

    def edit_site(self,new):
        text,ok = QInputDialog.getText(self,"Customer site","Name",text="" if new else self.sites.currentText())
        text = text.strip()
        if not ok or not text:
            return
        if len(text)>80 or not text.isprintable() or any(self.sites.itemText(i).casefold()==text.casefold()
                                                        for i in range(self.sites.count())):
            self._notice("Choose a distinct site name of at most 80 printable characters.",True)
            return
        if new:
            self.sites.addItem(text,uuid4().hex)
            self.settings.setValue("sites/index",",".join(self.sites.itemData(i) for i in range(1,self.sites.count())))
            self.sites.setCurrentIndex(self.sites.count()-1)
        self.sites.setItemText(self.sites.currentIndex(),text)
        self.settings.setValue(self.site_key("name"),text)
        self.settings.sync()

    def brand(self):
        name,ok = QInputDialog.getText(self,"Report branding","Prepared by",text=self.settings.value(self.site_key("brand"),""))
        if ok:
            self.settings.setValue(self.site_key("brand"),name.strip()[:120])

    def change_site(self,*_):
        self.monitor.setChecked(False)
        self.recovery.setChecked(False)
        self.clients.setRowCount(0)
        self.status_table.setRowCount(0)
        self.ids.clear()
        self.path.clear()
        self.text.setChecked(False)
        self.text.hide()
        self._edited_path()
        self.restore_addresses()
        self._notice("Site changed. Check each address and enter fresh pairing tokens.")

    def restore_addresses(self):
        try:
            profiles = json.loads(self.settings.value(self.profile_key(),"[]"))
            for profile in profiles[:8]:
                self.add_client(profile["url"],profile["fingerprint"])
        except (ValueError,KeyError,TypeError):
            self._notice("Could not read the saved client addresses. Enter them again.",True)
        self._layout()

    def pair_invitation(self):
        from .pairing import parse_invitation
        text,ok = QInputDialog.getText(self,"Pair invitation","Paste a private invitation from the client",
                                       QLineEdit.EchoMode.Password)
        if not ok:
            return
        try:
            entry = parse_invitation(text)
            message = (f"Trust {entry['url']}?\n\nCertificate SHA-256\n{entry['fingerprint']}\n\n"
                       "Check the address and fingerprint on the host. This computer may receive model weights.")
            if QMessageBox.question(self,"Trust this client",message,
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
                return
            # The confirmation may have outlived the invitation.
            entry = parse_invitation(text)
            self.discovered(entry["url"],entry["fingerprint"],entry["token"])
        except ValueError as exc:
            self._notice(str(exc),True)

    def discovered(self,url,pin,token=""):
        notice = ("Invitation accepted. Refresh to check the paired client." if token else
                  "Verify the fingerprint on the client before entering its token.")
        for i in range(self.clients.rowCount()):
            field = self.clients.cellWidget(i,0)
            if field.text()==url:
                if self.clients.cellWidget(i,1).text()!=pin:
                    self._notice("Certificate changed. Verify on the host before replacing that row.",True)
                elif token:
                    self.clients.cellWidget(i,2).setText(token)
                    self._reset()
                    self._notice(notice)
                self.clients.selectRow(i)
                return
        for i in range(self.clients.rowCount()):
            if not any(self.clients.cellWidget(i,j).text() for j in range(3)):
                self.clients.cellWidget(i,0).setText(url)
                self.clients.cellWidget(i,1).setText(pin)
                self.clients.cellWidget(i,2).setText(token)
                self._reset()
                break
        else:
            if self.clients.rowCount()>=8:
                return self._notice("Remove a computer before adding another.",True)
            self.add_client(url,pin,token)
        self._notice(notice)

    def use_plan(self,endpoints,path):
        self.clients.setRowCount(0)
        for entry in endpoints:
            self.add_client(**entry)
        self.set_manifest(path)
        self._notice("Optimized order loaded. Review the stage assignments, then deploy.")

    def save_measurement(self,data):
        # Keep only fields needed to replay the placement solver and cost model.
        record = {k:data["problem"][k] for k in ("sizes","width","vocab","tokens","steps","tied","scratch","final_scratch")}
        record["profiles"] = [dict(machine=f"Node {i+1}",**{k:p[k] for k in (
            "memory","reserve","mbps","latency_ms","ms_per_layer_token")}) for i,p in enumerate(data["profiles"])]
        record.update(model="FP32 · "+data["revision"][:12],date=data["created"],
                      measured_ms=(data.get("active") or data.get("baseline") or {}).get("p50_ms"))
        record.update({k:data.get(k) for k in ("workload","repeats","engine","revision")})
        for key in ("baseline","active"):
            record[key] = {k:(data.get(key) or {}).get(k) for k in (
                "first_ms","p50_ms","p95_ms","decode_tps","wire_bytes","failures","runs","mismatches")}
        history = json.loads(self.settings.value(self.site_key("measurements"),"[]"))
        self.settings.setValue(self.site_key("measurements"),canonical([record]+history[:19]).decode())
        self.settings.sync()
        self._notice("Measurement saved. See Site → Measurements and upgrades.")

    def report_dialog(self):
        from .economics import EconomicsDialog
        history = json.loads(self.settings.value(self.site_key("measurements"),"[]"))
        if not history:
            raise ValueError("Use Benchmark & plan first to record a workload for this site.")
        idx = 0
        if len(history)>1:
            labels = [f"{i+1}. {r['date']}    {r['model']}   ·   {r['tokens']} tokens" for i,r in enumerate(history)]
            selected,ok = QInputDialog.getItem(self,"Workload history","Compare upgrades for",labels,0,False)
            if not ok:
                return None
            idx = labels.index(selected)
        site = dict(name=self.sites.currentText(),brand=self.settings.value(self.site_key("brand"),""))
        return EconomicsDialog(history[idx],site,self)

    def tool(self,kind):
        if self.busy or self.dialogs:
            return
        try:
            if kind=="discover":
                from .discovery_ui import DiscoveryDialog
                dialog = DiscoveryDialog(self)
                dialog.selected.connect(self.discovered)
            elif kind=="report":
                dialog = self.report_dialog()
                if not dialog:
                    return
            else:
                path = self.path.text().strip()
                endpoints = [] if not any(self.clients.cellWidget(i,0).text() for i in range(self.clients.rowCount())) else self._endpoints()
                if kind=="inventory":
                    from .discovery_ui import InventoryDialog
                    if not endpoints:
                        raise ValueError("Pair at least one computer to inspect its hardware.")
                    dialog = InventoryDialog(endpoints,self)
                elif kind=="placement":
                    from .placement_ui import PlacementDialog
                    if not endpoints:
                        raise ValueError("Pair a client to benchmark its connection.")
                    dialog = PlacementDialog(endpoints,path,self)
                    dialog.ready.connect(self.use_plan)
                    dialog.measured.connect(self.save_measurement)
                elif kind=="engines":
                    from .engines import EngineDialog
                    dialog = EngineDialog(endpoints,self)
                elif kind=="moe":
                    from .moe_ui import MoeDialog
                    dialog = MoeDialog(endpoints,self)
                else:
                    from .gateway import GatewayDialog
                    dialog = GatewayDialog(endpoints,path,self)
            if kind!="api":
                self.poll.stop()
            self.dialogs.add(dialog)
            dialog.finished.connect(lambda *_:self.tool_closed(dialog))
            dialog.setWindowModality(Qt.WindowModality.WindowModal)
            dialog.open()
        except (OSError,ValueError,RuntimeError,KeyError,TypeError) as exc:
            self._notice(str(exc),True)

    def tool_closed(self,dialog):
        self.dialogs.discard(dialog)
        dialog.deleteLater()
        if self.monitor.isChecked() and self.isVisible():
            self.poll.start(5000)
