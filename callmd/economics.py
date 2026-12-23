from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from html import escape
from pathlib import Path
import math
import re
from typing import Any

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QDialog, QDoubleSpinBox, QFileDialog,
    QFormLayout, QFrame, QGroupBox, QHBoxLayout, QHeaderView, QLabel,
    QLineEdit, QMessageBox, QPushButton, QScrollArea, QSplitter,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from .placement import solve

MIB = 1024 * 1024
DAYS_PER_MONTH = 30.0
TEAL, GOLD = "#70e3ca", "#ffc175"

_SECRET_RE = re.compile(
    r"(?:sk-[A-Za-z0-9_-]{8,}|ghp_[A-Za-z0-9]{8,}|AKIA[0-9A-Z]{8,}|"
    r"(?:api[_-]?key|token|secret|password|passwd|bearer)\s*[:=]?\s*\S+)",
    re.IGNORECASE,
)
_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_PATH_RE = re.compile(r"(?:(?:/[A-Za-z0-9._-]+){2,}|[A-Za-z]:\\[^\s]+)")
_IP_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_HOST_RE = re.compile(r"\b[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")

_QSS = f"""
QDialog, QWidget {{ background: #181a1f; color: #edf1f5; font-size: 13px; }}
QGroupBox {{
    background: #22252c; border: 1px solid #343944; border-radius: 8px;
    margin-top: 14px; padding: 14px 12px 12px 12px; font-weight: 600; color: {TEAL};
}}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 6px; }}
QFrame#banner, QFrame#summary {{
    background: #22252c; border: 1px solid #343944; border-radius: 8px; padding: 10px;
}}
QFrame#summary {{ border-left: 4px solid {GOLD}; }}
QLabel#title {{ font-size: 18px; font-weight: 700; color: {TEAL}; background: transparent; }}
QLabel#help {{ color: #b6beca; background: transparent; }}
QLabel#summaryText {{ color: #edf1f5; background: transparent; }}
QLineEdit, QComboBox, QDoubleSpinBox {{
    background: #1c1f25; color: #edf1f5; border: 1px solid #3c4250;
    border-radius: 6px; padding: 6px 8px; min-height: 22px;
}}
QLineEdit:focus, QComboBox:focus, QDoubleSpinBox:focus {{ border-color: {TEAL}; }}
QPushButton {{
    background: #2a2f3a; color: #edf1f5; border: 1px solid #404756;
    border-radius: 6px; padding: 8px 14px; min-height: 20px; font-weight: 600;
}}
QPushButton:hover {{ border-color: {TEAL}; }}
QPushButton#primary {{ background: {TEAL}; color: #12151a; border: none; }}
QPushButton#primary:hover {{ background: #8beed8; }}
QPushButton#export {{ background: {GOLD}; color: #181a1f; border: none; }}
QPushButton#export:hover {{ background: #ffd094; }}
QTableWidget {{
    background: #1c1f25; alternate-background-color: #21252d; color: #edf1f5;
    gridline-color: #303540; border: 1px solid #343944; border-radius: 6px;
    selection-background-color: #2d4444; selection-color: #ffffff;
}}
QHeaderView::section {{
    background: #262a33; color: {TEAL}; border: none; border-bottom: 1px solid #3a404d;
    padding: 8px; font-weight: 600;
}}
QScrollArea {{ border: none; background: transparent; }}
"""


@dataclass(frozen=True)
class Scenario:
    name: str
    machine_index: int = 0
    speed_factor: float = 1.0
    usable_mib: float = 0.0
    mbps: float = 1000.0
    delay_ms: float = 0.5
    power_w: float = 150.0
    capital_gbp: float = 0.0
    is_baseline: bool = False


@dataclass(frozen=True)
class EnergyAssumptions:
    hours_per_day: float = 8.0
    tariff_gbp_per_kwh: float = 0.28
    months: float = 12.0
    target_latency_ms: float = 500.0


@dataclass(frozen=True)
class ScenarioResult:
    scenario: Scenario
    feasible: bool
    latency_ms: float | None
    throughput_tps: float | None
    wire_bytes: int | None
    bottleneck_index: int | None
    stage_count: int
    energy_kwh: float
    energy_cost_gbp: float
    total_cost_gbp: float
    meets_target: bool
    pareto: bool
    shortfall_bytes: int
    note: str


def sanitize_public_text(value: Any, fallback: str = "N/A", max_len: int = 96) -> str:
    text = re.sub(r"[\x00-\x1f\x7f]+", " ", str(value or "")).strip()
    if not text or (text.startswith("{") and text.endswith("}")):
        return fallback
    for pat in (_SECRET_RE, _URL_RE, _PATH_RE, _IP_RE, _HOST_RE):
        text = pat.sub("[redacted]", text)
    text = re.sub(r"\s+", " ", text).strip()
    return (text[:max_len] + "...") if len(text) > max_len else (text or fallback)


def profile_usable_mib(profile: Mapping[str, Any]) -> float:
    usable = max(0, int(profile.get("memory", 0)) - int(profile.get("reserve", 0)))
    return usable / MIB


def make_baseline_scenario(
    record: Mapping[str, Any], machine_index: int = 0, power_w: float = 150.0
) -> Scenario:
    profiles = record.get("profiles") or ()
    if not profiles:
        return Scenario(name="Keep current", machine_index=0, power_w=max(0.0, power_w), is_baseline=True)
    idx = max(0, min(machine_index, len(profiles) - 1))
    p = profiles[idx]
    return Scenario(
        name="Keep current",
        machine_index=idx,
        speed_factor=1.0,
        usable_mib=round(profile_usable_mib(p), 1),
        mbps=max(0.1, float(p.get("mbps", 1000.0))),
        delay_ms=max(0.0, float(p.get("latency_ms", 0.5))),
        power_w=max(0.0, float(power_w)),
        capital_gbp=0.0,
        is_baseline=True,
    )


def apply_scenario(profiles: Sequence[Mapping[str, Any]], scenario: Scenario) -> list[dict[str, Any]]:
    copied = [dict(p) for p in profiles]
    if scenario.is_baseline or not (0 <= scenario.machine_index < len(copied)):
        return copied
    target = copied[scenario.machine_index]
    reserve = max(0, int(target.get("reserve", 0)))
    target["memory"] = reserve + max(0, int(round(max(0.0, scenario.usable_mib) * MIB)))
    target["reserve"] = reserve
    target["mbps"] = max(0.01, float(scenario.mbps))
    target["latency_ms"] = max(0.0, float(scenario.delay_ms))
    base_ms = max(1e-6, float(target.get("ms_per_layer_token", 1.0)))
    target["ms_per_layer_token"] = max(1e-6, base_ms / max(0.01, float(scenario.speed_factor)))
    return copied


def energy_cost(power_w: float, hours_per_day: float, tariff_gbp_per_kwh: float, months: float) -> tuple[float, float]:
    kwh = (max(0.0, power_w) / 1000.0) * max(0.0, hours_per_day) * DAYS_PER_MONTH * max(0.0, months)
    return kwh, kwh * max(0.0, tariff_gbp_per_kwh)


def memory_shortfall(record: Mapping[str, Any], profiles: Sequence[Mapping[str, Any]]) -> tuple[int, str]:
    sizes = [max(0, int(x)) for x in (record.get("sizes") or ())]
    if not profiles:
        return sum(sizes), "No machines available in record"
    usables = [max(0, int(p.get("memory", 0)) - int(p.get("reserve", 0))) for p in profiles]
    scratch, final_s = max(0, int(record.get("scratch", 0))), max(0, int(record.get("final_scratch", 0)))
    peak_scratch = max(scratch, final_s)
    total_gap = max(0, sum(sizes) + peak_scratch - sum(usables))
    layer_gap = max(0, (max(sizes, default=0) + peak_scratch) - max(usables, default=0))
    if total_gap > 0:
        return total_gap, f"Shortfall: ~{total_gap / MIB:,.0f} MiB total usable memory"
    if layer_gap > 0:
        return layer_gap, f"Shortfall: ~{layer_gap / MIB:,.0f} MiB on largest machine"
    extra = max(0, sum(sizes) + scratch * max(1, len(profiles)) + final_s - sum(usables))
    return extra, "No valid split fits (layer packing, scratch, or tied-embedding overhead)"


def evaluate_scenario(
    record: Mapping[str, Any], scenario: Scenario, assumptions: EnergyAssumptions
) -> ScenarioResult:
    kwh, e_cost = energy_cost(
        scenario.power_w, assumptions.hours_per_day, assumptions.tariff_gbp_per_kwh, assumptions.months
    )
    cap = 0.0 if scenario.is_baseline else max(0.0, float(scenario.capital_gbp))
    total_cost = cap + e_cost
    sim_profiles = apply_scenario(record.get("profiles") or (), scenario)
    sizes = [int(x) for x in (record.get("sizes") or ())]
    if not sim_profiles or not sizes:
        gap, note = memory_shortfall(record, sim_profiles)
        return ScenarioResult(scenario, False, None, None, None, None, 0, kwh, e_cost, total_cost, False, False, gap, note)
    plans = solve(
        sizes,
        sim_profiles,
        int(record.get("width", 0)),
        int(record.get("vocab", 0)),
        int(record.get("tokens", 1)),
        int(record.get("steps", 1)),
        tied=int(record.get("tied", 0)),
        scratch=int(record.get("scratch", 0)),
        final_scratch=int(record.get("final_scratch", 0)),
    )
    if not plans:
        gap, note = memory_shortfall(record, sim_profiles)
        return ScenarioResult(scenario, False, None, None, None, None, 0, kwh, e_cost, total_cost, False, False, gap, note)
    best = plans[0]
    lat = float(best["latency_ms"])
    tps = float(best["throughput_tps"])
    if not (math.isfinite(lat) and math.isfinite(tps)):
        return ScenarioResult(scenario, False, None, None, None, None, 0, kwh, e_cost, total_cost, False, False, 0, "Invalid solver output")
    meets = lat <= assumptions.target_latency_ms
    b_idx = int(best["bottleneck"])
    note = f"Est. fits ({len(best.get('stages', ()))} stages, bottleneck Node {b_idx + 1})"
    return ScenarioResult(
        scenario, True, lat, tps, int(best["wire_bytes"]), b_idx, len(best.get("stages", ())),
        kwh, e_cost, total_cost, meets, False, 0, note,
    )


def mark_pareto(results: Sequence[ScenarioResult]) -> list[ScenarioResult]:
    feasible = [r for r in results if r.feasible and r.latency_ms is not None]
    marked: list[ScenarioResult] = []
    for r in results:
        if not r.feasible or r.latency_ms is None:
            marked.append(replace(r, pareto=False))
            continue
        dominated = any(
            o is not r and o.latency_ms is not None
            and o.total_cost_gbp <= r.total_cost_gbp and o.latency_ms <= r.latency_ms
            and (o.total_cost_gbp < r.total_cost_gbp or o.latency_ms < r.latency_ms)
            for o in feasible
        )
        marked.append(replace(r, pareto=not dominated))
    return marked


def cheapest_feasible(results: Sequence[ScenarioResult], target_latency_ms: float) -> ScenarioResult | None:
    eligible = [r for r in results if r.feasible and r.latency_ms is not None and r.latency_ms <= target_latency_ms]
    if not eligible:
        return None
    return min(eligible, key=lambda r: (r.total_cost_gbp, r.latency_ms or math.inf, 0 if r.scenario.is_baseline else 1, r.scenario.name))


def evaluate_all(
    record: Mapping[str, Any], scenarios: Sequence[Scenario], assumptions: EnergyAssumptions
) -> tuple[list[ScenarioResult], ScenarioResult | None]:
    raw = [evaluate_scenario(record, s, assumptions) for s in scenarios]
    marked = mark_pareto(raw)
    return marked, cheapest_feasible(marked, assumptions.target_latency_ms)


def build_recommendation_text(
    results: Sequence[ScenarioResult], best: ScenarioResult | None, assumptions: EnergyAssumptions
) -> str:
    pareto_names = [r.scenario.name for r in results if r.pareto]
    if best is not None and best.latency_ms is not None:
        head = (
            f"Cheapest option meeting <= {assumptions.target_latency_ms:,.1f} ms: "
            f"{best.scenario.name} (Est. {best.latency_ms:,.1f} ms | "
            f"Total £{best.total_cost_gbp:,.2f}: £{best.scenario.capital_gbp:,.2f} capital + "
            f"£{best.energy_cost_gbp:,.2f} energy)."
        )
    else:
        feasible = [r for r in results if r.feasible and r.latency_ms is not None]
        if feasible:
            fastest = min(feasible, key=lambda r: r.latency_ms or math.inf)
            head = (
                f"No option meets <= {assumptions.target_latency_ms:,.1f} ms. "
                f"Fastest feasible estimate is {fastest.scenario.name} at {fastest.latency_ms:,.1f} ms."
            )
        else:
            gaps = [r.note for r in results if r.note]
            head = f"No scenario fits in available memory. {gaps[0] if gaps else 'Add usable memory.'}"
    p_text = ", ".join(pareto_names) if pareto_names else "None"
    return f"{head}\nPareto best trade-offs (cheaper or faster): {p_text}."


def render_report_html(
    record: Mapping[str, Any],
    site: Mapping[str, Any],
    results: Sequence[ScenarioResult],
    assumptions: EnergyAssumptions,
    selected_name: str | None = None,
) -> str:
    def e(v, fb="N/A", limit=96):
        return escape(sanitize_public_text(v, fb, limit), quote=True)
    brand, site_name = e(site.get("brand"), "DeepTrainer"), e(site.get("name"), "Site")
    model, date_s = e(record.get("model"), "Unspecified model"), e(record.get("date"), "Undated")
    meas = record.get("measured_ms")
    meas_s = f"{float(meas):,.1f} ms" if isinstance(meas, (int, float)) and math.isfinite(float(meas)) else "Not recorded"
    best = cheapest_feasible(results, assumptions.target_latency_ms)
    chosen = next((r for r in results if selected_name and r.scenario.name == selected_name), best or (results[0] if results else None))
    rec_text = escape(sanitize_public_text(build_recommendation_text(results, best, assumptions), "No scenarios", 400), quote=True)
    rows: list[str] = []
    for r in results:
        status = "Meets target" if r.meets_target else ("Feasible (above target)" if r.feasible else "No fit")
        lat_s = f"{r.latency_ms:,.1f} ms" if r.latency_ms is not None else "—"
        tps_s = f"{r.throughput_tps:,.2f}" if r.throughput_tps is not None else "—"
        cap = 0.0 if r.scenario.is_baseline else r.scenario.capital_gbp
        p_badge = '<span class="pill teal">Pareto</span>' if r.pareto else "—"
        is_best = best is not None and r.scenario.name == best.scenario.name
        cls = ' class="best"' if is_best else ""
        rows.append(
            f"<tr{cls}><td>{e(r.scenario.name, 'Scenario')}</td><td>Node {r.scenario.machine_index + 1}</td>"
            f"<td>{escape(status)}</td><td>{lat_s}</td><td>{tps_s}</td><td>£{cap:,.2f}</td>"
            f"<td>£{r.energy_cost_gbp:,.2f}</td><td><strong>£{r.total_cost_gbp:,.2f}</strong></td>"
            f"<td>{p_badge}</td><td>{e(r.note, '—', 120)}</td></tr>"
        )
    sel_html = "<p>No configuration selected.</p>"
    if chosen is not None:
        sc = chosen.scenario
        cap = 0.0 if sc.is_baseline else sc.capital_gbp
        lat_s = f"{chosen.latency_ms:,.1f} ms" if chosen.latency_ms is not None else "Does not fit"
        sel_html = (
            f"<div class='grid'>"
            f"<div><span>Configuration</span><strong>{e(sc.name, 'Scenario')}</strong></div>"
            f"<div><span>Target Node</span><strong>Node {sc.machine_index + 1}</strong></div>"
            f"<div><span>Modeled Changes</span><strong>{sc.speed_factor:.2f}× speed | {sc.usable_mib:,.0f} MiB | {sc.mbps:,.0f} Mbps | {sc.delay_ms:.2f} ms</strong></div>"
            f"<div><span>Estimated Latency</span><strong>{lat_s}</strong></div>"
            f"<div><span>Power &amp; Energy</span><strong>{sc.power_w:,.0f} W ({chosen.energy_kwh:,.1f} kWh / £{chosen.energy_cost_gbp:,.2f})</strong></div>"
            f"<div><span>Capital / Total Cost</span><strong>£{cap:,.2f} / £{chosen.total_cost_gbp:,.2f}</strong></div>"
            f"</div>"
        )
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{brand} — Cost Simulation Report</title>
<style>
body{{margin:0;padding:28px;background:#181a1f;color:#edf1f5;font:14px/1.5 -apple-system,Segoe UI,sans-serif;}}
.wrap{{max-width:1040px;margin:0 auto;}}
header{{background:#22252c;border:1px solid #343944;border-top:4px solid {TEAL};border-radius:10px;padding:18px 22px;margin-bottom:18px;}}
h1{{margin:0 0 6px;font-size:22px;color:{TEAL};}} h2{{font-size:15px;color:{GOLD};margin:20px 0 8px;}}
.meta{{color:#b6beca;font-size:13px;}}
.card{{background:#22252c;border:1px solid #343944;border-radius:10px;padding:16px 18px;margin-bottom:16px;}}
.rec{{border:1px solid {GOLD};white-space:pre-line;}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px;}}
.grid span{{display:block;font-size:12px;color:#b6beca;}}
table{{width:100%;border-collapse:collapse;font-size:13px;}}
th,td{{padding:9px 8px;border-bottom:1px solid #323742;text-align:left;}}
th{{color:{TEAL};background:#262a33;}} tr.best{{background:#2c2a22;}}
.pill{{display:inline-block;padding:2px 8px;border-radius:999px;font-size:11px;font-weight:700;}}
.teal{{background:{TEAL};color:#12151a;}}
.note{{color:#b6beca;font-size:12px;}}
@media print{{
body{{background:#fff;color:#111;padding:12px;}}
header,.card{{background:#fff;border-color:#ccc;}} h1,th{{color:#0b6b59;background:#f4f7f6;}}
h2{{color:#8a5a00;}} .meta,.grid span,.note{{color:#444;}} tr.best{{background:#fff8e6;}}
}}
</style></head><body><div class="wrap">
<header><h1>{brand} — Upgrade Economics Report</h1>
<div class="meta">Site: {site_name} &bull; Model: {model} &bull; Measurement date: {date_s} &bull; Recorded latency: {escape(meas_s)} &bull; Nodes: {len(record.get("profiles") or ())}</div>
</header>
<div class="card rec"><h2>Recommendation &amp; Pareto Summary</h2>{rec_text}</div>
<div class="card"><h2>Selected Configuration</h2>{sel_html}</div>
<div class="card"><h2>Scenario Comparison</h2>
<table><thead><tr><th>Scenario</th><th>Node</th><th>Status</th><th>Est. Latency</th><th>Est. tok/s</th><th>Capital</th><th>Energy</th><th>Total</th><th>Pareto</th><th>Notes</th></tr></thead>
<tbody>{"".join(rows) or "<tr><td colspan='10'>No scenarios evaluated.</td></tr>"}</tbody></table></div>
<div class="card"><h2>Assumptions &amp; Estimate Notice</h2>
<p>Usage: {assumptions.hours_per_day:.1f} hours/day &bull; Tariff: £{assumptions.tariff_gbp_per_kwh:.3f}/kWh &bull; Horizon: {assumptions.months:.1f} months ({DAYS_PER_MONTH:.0f} days/month) &bull; Target latency: &le; {assumptions.target_latency_ms:,.1f} ms &bull; Workload: {int(record.get("tokens", 1))} tokens, {int(record.get("steps", 1))} steps.</p>
<p class="note">Estimates use recorded profiles and the placement model. Throughput is an ideal ceiling. Power is the assumed total for each scenario.</p>
</div></div></body></html>"""


class _EvalSignals(QObject):
    finished = Signal(int, object, object)
    failed = Signal(int, str)


class _EvalWorker(QRunnable):
    def __init__(self, job_id: int, record: dict[str, Any], scenarios: list[Scenario], assumptions: EnergyAssumptions) -> None:
        super().__init__()
        self.setAutoDelete(False)
        self.job_id, self.record, self.scenarios, self.assumptions = job_id, record, scenarios, assumptions
        self.signals = _EvalSignals()

    def run(self) -> None:
        try:
            results, best = evaluate_all(self.record, self.scenarios, self.assumptions)
            self.signals.finished.emit(self.job_id, results, best)
        except Exception as exc:
            self.signals.failed.emit(self.job_id, str(exc) or exc.__class__.__name__)


def _plain_label(text: str, name: str = "", wrap: bool = True) -> QLabel:
    lbl = QLabel(text)
    lbl.setTextFormat(Qt.TextFormat.PlainText)
    lbl.setWordWrap(wrap)
    if name:
        lbl.setObjectName(name)
    return lbl


def _spin(lo: float, hi: float, val: float, dec: int = 1, step: float = 1.0, prefix: str = "", suffix: str = "") -> QDoubleSpinBox:
    box = QDoubleSpinBox()
    box.setRange(lo, hi)
    box.setDecimals(dec)
    box.setSingleStep(step)
    box.setValue(val)
    if prefix:
        box.setPrefix(prefix)
    if suffix:
        box.setSuffix(suffix)
    return box


class EconomicsDialog(QDialog):
    def __init__(self, record: Mapping[str, Any], site: Mapping[str, Any], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._record: dict[str, Any] = {
            **dict(record),
            "sizes": list(record.get("sizes") or ()),
            "profiles": [dict(p) for p in (record.get("profiles") or ())],
        }
        self._site: dict[str, str] = {"name": str(site.get("name", "Site")), "brand": str(site.get("brand", "DeepTrainer"))}
        self._scenarios: list[Scenario] = [make_baseline_scenario(self._record)]
        self._results: list[ScenarioResult] = []
        self._best: ScenarioResult | None = None
        self._job_id = 0
        self._workers: dict[int, _EvalWorker] = {}

        self.setWindowTitle(f"{self._site['brand']} — Cost & Upgrade Simulator")
        self.setSizeGripEnabled(True)
        self.setMinimumSize(1040, 720)
        self.resize(1240, 820)
        self.setStyleSheet(_QSS)
        self._build_ui()
        self._load_machine_defaults()
        self._schedule_eval()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(12)

        banner = QFrame(objectName="banner")
        bl = QVBoxLayout(banner)
        meas = self._record.get("measured_ms")
        m_txt = f"{float(meas):,.1f} ms" if isinstance(meas, (int, float)) and math.isfinite(float(meas)) else "n/a"
        bl.addWidget(_plain_label(f"{self._site['brand']}  |  {self._site['name']} — Hardware upgrade comparison", "title"))
        bl.addWidget(_plain_label(
            f"Model: {self._record.get('model', 'Unknown')}   •   Measured: {self._record.get('date', 'Undated')} ({m_txt})   •   "
            f"Compare keeping current hardware against upgrades on any existing machine. All simulated speeds and costs are estimates.",
            "help",
        ))
        root.addWidget(banner)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_host = QWidget()
        left = QVBoxLayout(left_host)
        left.setSpacing(10)

        goal_box = QGroupBox("Usage & Target Goals")
        gf = QFormLayout(goal_box)
        init_target = float(meas) if isinstance(meas, (int, float)) and float(meas) > 0 else 500.0
        self._target_ms = _spin(1.0, 1_000_000.0, round(init_target, 1), 1, 25.0, suffix=" ms")
        self._hours_day = _spin(0.0, 24.0, 8.0, 1, 1.0, suffix=" h/day")
        self._tariff = _spin(0.0, 5.0, 0.28, 3, 0.02, prefix="£", suffix="/kWh")
        self._months = _spin(1.0, 120.0, 12.0, 1, 1.0, suffix=" mo")
        gf.addRow("Desired max latency:", self._target_ms)
        gf.addRow("Daily operation:", self._hours_day)
        gf.addRow("Electricity tariff:", self._tariff)
        gf.addRow("Evaluation period:", self._months)
        gf.addRow(_plain_label("Energy estimate uses 30 days/month: (Power W / 1000) × hours/day × 30 × months × tariff.", "help"))
        for w in (self._target_ms, self._hours_day, self._tariff, self._months):
            w.valueChanged.connect(self._schedule_eval)
        left.addWidget(goal_box)

        up_box = QGroupBox("Upgrade Scenario on Existing Machine")
        uf = QFormLayout(up_box)
        self._sc_name = QLineEdit("Upgrade 1")
        self._machine_cb = QComboBox()
        for i, p in enumerate(self._record["profiles"]):
            self._machine_cb.addItem(f"Node {i + 1}: {p.get('machine', f'Machine {i + 1}')} ({profile_usable_mib(p):,.0f} MiB)")
        if self._machine_cb.count() == 0:
            self._machine_cb.addItem("Node 1 (none)")
        self._speed = _spin(0.1, 50.0, 1.5, 2, 0.25, suffix="×")
        self._mem_mib = _spin(0.0, 16_777_216.0, 16384.0, 0, 1024.0, suffix=" MiB")
        self._mbps = _spin(1.0, 1_000_000.0, 1000.0, 1, 100.0, suffix=" Mbps")
        self._delay = _spin(0.0, 10_000.0, 0.5, 2, 0.1, suffix=" ms")
        self._power_w = _spin(0.0, 50_000.0, 220.0, 0, 25.0, suffix=" W")
        self._capital = _spin(0.0, 10_000_000.0, 1200.0, 2, 100.0, prefix="£")
        uf.addRow("Scenario name:", self._sc_name)
        uf.addRow("Existing machine:", self._machine_cb)
        uf.addRow("Speed factor:", self._speed)
        uf.addRow("Total usable memory:", self._mem_mib)
        uf.addRow("Link bandwidth:", self._mbps)
        uf.addRow("One-way link delay:", self._delay)
        uf.addRow("System power draw:", self._power_w)
        uf.addRow("Capital price:", self._capital)
        uf.addRow(_plain_label("Tip: 2.0× speed halves compute time per layer. Set name to 'Keep current' to adjust baseline power.", "help"))

        btn_row = QHBoxLayout()
        save_btn = QPushButton("Add / Update", objectName="primary")
        load_btn = QPushButton("Load Current")
        del_btn = QPushButton("Remove")
        save_btn.clicked.connect(self._add_or_update)
        load_btn.clicked.connect(self._load_machine_defaults)
        del_btn.clicked.connect(self._remove_selected)
        for b in (save_btn, load_btn, del_btn):
            btn_row.addWidget(b)
        uf.addRow(btn_row)
        left.addWidget(up_box)
        left.addStretch(1)
        left_scroll.setWidget(left_host)

        right_host = QWidget()
        right = QVBoxLayout(right_host)
        right.setSpacing(10)
        summary_frame = QFrame(objectName="summary")
        sl = QVBoxLayout(summary_frame)
        self._summary_lbl = _plain_label("Calculating estimates...", "summaryText")
        sl.addWidget(self._summary_lbl)
        right.addWidget(summary_frame)

        cols = ["Scenario", "Node", "Status", "Est. Latency", "Est. tok/s", "Capital", "Energy", "Total Cost", "Pareto", "Notes / Shortfall"]
        self._table = QTableWidget(0, len(cols))
        self._table.setHorizontalHeaderLabels(cols)
        self._table.setAlternatingRowColors(True)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._table.verticalHeader().setVisible(False)
        self._table.verticalHeader().setDefaultSectionSize(34)
        self._table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self._table.horizontalHeader().setStretchLastSection(True)
        self._table.itemSelectionChanged.connect(self._on_row_selected)
        right.addWidget(self._table, 1)

        splitter.addWidget(left_scroll)
        splitter.addWidget(right_host)
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 7)
        root.addWidget(splitter, 1)

        footer = QHBoxLayout()
        self._status_lbl = _plain_label("Estimates only — modeled with placement solver.", "help")
        recalc_btn = QPushButton("Recalculate")
        self._export = export_btn = QPushButton("Export HTML Report...", objectName="export")
        close_btn = QPushButton("Close")
        recalc_btn.clicked.connect(self._schedule_eval)
        export_btn.clicked.connect(self._export_html)
        close_btn.clicked.connect(self.accept)
        footer.addWidget(self._status_lbl, 1)
        for b in (recalc_btn, export_btn, close_btn):
            footer.addWidget(b)
        root.addLayout(footer)

    def _assumptions(self) -> EnergyAssumptions:
        return EnergyAssumptions(
            self._hours_day.value(), self._tariff.value(), self._months.value(), self._target_ms.value()
        )

    def _load_machine_defaults(self) -> None:
        idx = self._machine_cb.currentIndex()
        base = make_baseline_scenario(self._record, idx, self._power_w.value())
        self._speed.setValue(1.0)
        self._mem_mib.setValue(base.usable_mib)
        self._mbps.setValue(base.mbps)
        self._delay.setValue(base.delay_ms)

    def _add_or_update(self) -> None:
        name = self._sc_name.text().strip() or f"Upgrade {len(self._scenarios)}"
        if name.lower() == "keep current":
            sc = make_baseline_scenario(self._record, 0, self._power_w.value())
        else:
            sc = Scenario(
                name=name,
                machine_index=max(0, self._machine_cb.currentIndex()),
                speed_factor=self._speed.value(),
                usable_mib=self._mem_mib.value(),
                mbps=self._mbps.value(),
                delay_ms=self._delay.value(),
                power_w=self._power_w.value(),
                capital_gbp=self._capital.value(),
                is_baseline=False,
            )
        for i, existing in enumerate(self._scenarios):
            if existing.name.lower() == sc.name.lower():
                self._scenarios[i] = sc
                break
        else:
            self._scenarios.append(sc)
        self._schedule_eval()

    def _remove_selected(self) -> None:
        row = self._table.currentRow()
        if 0 <= row < len(self._results):
            target = self._results[row].scenario
            if target.is_baseline:
                self._status_lbl.setText("Keep current baseline cannot be removed.")
                return
            self._scenarios = [s for s in self._scenarios if s.name != target.name]
            self._schedule_eval()

    def _on_row_selected(self) -> None:
        row = self._table.currentRow()
        if not (0 <= row < len(self._results)):
            return
        sc = self._results[row].scenario
        self._sc_name.setText(sc.name)
        if 0 <= sc.machine_index < self._machine_cb.count():
            self._machine_cb.setCurrentIndex(sc.machine_index)
        self._speed.setValue(sc.speed_factor)
        self._mem_mib.setValue(sc.usable_mib)
        self._mbps.setValue(sc.mbps)
        self._delay.setValue(sc.delay_ms)
        self._power_w.setValue(sc.power_w)
        self._capital.setValue(0.0 if sc.is_baseline else sc.capital_gbp)

    def _schedule_eval(self) -> None:
        self._job_id += 1
        jid = self._job_id
        self._export.setEnabled(False)
        self._status_lbl.setText("Comparing placements…")
        worker = _EvalWorker(jid, self._record, list(self._scenarios), self._assumptions())
        self._workers[jid] = worker
        worker.signals.finished.connect(self._on_eval_done)
        worker.signals.failed.connect(self._on_eval_failed)
        QThreadPool.globalInstance().start(worker)

    def _on_eval_done(self, job_id: int, results: list[ScenarioResult], best: ScenarioResult | None) -> None:
        self._workers.pop(job_id, None)
        if job_id != self._job_id:
            return
        self._results, self._best = results, best
        self._export.setEnabled(True)
        self._render_table()
        self._summary_lbl.setText(build_recommendation_text(results, best, self._assumptions()))
        self._status_lbl.setText(f"Evaluated {len(results)} scenario(s). Values are modeled estimates.")

    def _on_eval_failed(self, job_id: int, message: str) -> None:
        self._workers.pop(job_id, None)
        if job_id != self._job_id:
            return
        self._summary_lbl.setText(f"Simulation error: {message}")
        self._status_lbl.setText("Check the hardware measurements and try again.")

    def _render_table(self) -> None:
        self._table.setRowCount(len(self._results))
        for r_idx, res in enumerate(self._results):
            sc = res.scenario
            cap = 0.0 if sc.is_baseline else sc.capital_gbp
            status = "Meets target" if res.meets_target else ("Feasible" if res.feasible else "No fit")
            vals = [
                sc.name, f"Node {sc.machine_index + 1}", status,
                f"{res.latency_ms:,.1f} ms" if res.latency_ms is not None else "—",
                f"{res.throughput_tps:,.2f}" if res.throughput_tps is not None else "—",
                f"£{cap:,.2f}", f"£{res.energy_cost_gbp:,.2f}", f"£{res.total_cost_gbp:,.2f}",
                "Pareto" if res.pareto else "—", res.note,
            ]
            is_best = self._best is not None and sc.name == self._best.scenario.name
            for c_idx, txt in enumerate(vals):
                item = QTableWidgetItem(txt)
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                if c_idx in (3, 4, 5, 6, 7):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                if is_best:
                    item.setForeground(QColor(GOLD))
                elif res.pareto and c_idx in (0, 8):
                    item.setForeground(QColor(TEAL))
                elif not res.feasible and c_idx == 2:
                    item.setForeground(QColor("#ff8f8f"))
                self._table.setItem(r_idx, c_idx, item)

    def _export_html(self) -> None:
        path_str, _ = QFileDialog.getSaveFileName(self, "Export Economics Report", "economics-report.html", "HTML Files (*.html)")
        if not path_str:
            return
        row = self._table.currentRow()
        sel_name = self._results[row].scenario.name if 0 <= row < len(self._results) else None
        doc = render_report_html(self._record, self._site, self._results, self._assumptions(), sel_name)
        try:
            Path(path_str).write_text(doc, encoding="utf-8")
        except OSError as exc:
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Warning)
            box.setTextFormat(Qt.TextFormat.PlainText)
            box.setWindowTitle("Export Failed")
            box.setText(f"Could not save report: {exc.strerror or exc}")
            box.exec()
            return
        self._status_lbl.setText("HTML report exported safely.")

    def closeEvent(self, event: Any) -> None:
        self._job_id += 1
        super().closeEvent(event)
