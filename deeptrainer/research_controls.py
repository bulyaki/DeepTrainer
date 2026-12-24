"""Fixed controller actions for an exact-plan, host-authorized research session.

The caller owns authorization, deadline, audit and result disclosure. No request
selects a module, a callable, a URL path, a program or a serializer. A session
never approves engine profiles. Only the local operator can do that.
"""
from contextlib import ExitStack
from dataclasses import asdict, replace
import ipaddress
import json
from pathlib import Path
import re
import threading
from uuid import uuid4

from .store import permitted
from .common import canonical, file_sha, guard

_ENDPOINT = {"url": "https://client.invalid:8751", "fingerprint": "<certificate SHA-256>",
             "token": "<provided by host>"}
_PIPELINE = dict(endpoints=[_ENDPOINT], manifest="pipeline/manifest.json", deployment="<manifest SHA-256>")
_ENGINE = dict(endpoint=None, name="approved-model")
_CHAT = dict(**_ENGINE, messages=[{"role": "user", "content": "Hello"}], max_tokens=16)
_PROFILE = dict(machine="Node 1", memory=1 << 30, reserve=0, mbps=1000.0,
                ms_per_layer_token=0.6, latency_ms=0.5)
_PROBLEM = dict(sizes=[65536, 32768], width=64, vocab=128, tokens=8, steps=2,
                scratch=0, final_scratch=0, tied=0)
_ACTIONS = {}


def _action(name, example):
    def register(fn):
        _ACTIONS[name] = (fn, example)
        return fn
    return register


def catalog():
    """Return independent public templates. Never inspect the active session."""
    return json.loads(canonical({name: dict(description=fn.__doc__, example=example)
                                 for name, (fn, example) in _ACTIONS.items() if permitted(name)}))


def _credentials(data):
    if isinstance(data, dict):
        for key, value in data.items():
            if re.sub(r"[^a-z]", "", str(key).lower()) in {
                    "token", "password", "authorization", "secret", "apikey", "accesstoken",
                    "pairingtoken", "gatewaytoken", "refreshtoken", "bearer", "privatekey"}:
                yield value if isinstance(value, str) else None
            yield from _credentials(value)
    elif isinstance(data, (tuple, list)):
        for value in data:
            yield from _credentials(value)


def _public(data, secrets):
    """Reject echoed credentials even under unexpected keys in a server reply."""
    encoded = canonical(data)
    guard(len(encoded), 32 << 20)
    if any(True for _ in _credentials(data)) or any(s and s.encode() in encoded for s in secrets):
        raise ValueError("Private response")
    return json.loads(encoded)


def _site_settings():
    from PySide6.QtCore import QSettings
    return QSettings("DeepTrainer", "Network")


def _site_keys(settings):
    return ["local"] + [k for k in settings.value("sites/index", "").split(",")
                        if re.fullmatch("[a-f0-9]{32}", k)]


def _sync(settings):
    from PySide6.QtCore import QSettings
    settings.sync()
    if settings.status() != QSettings.Status.NoError:
        raise ValueError("Could not persist site settings")


def _check_pipeline(endpoints, manifest, deployment):
    from . import fleet
    if not deployment or fleet._manifest(manifest, len(endpoints))[2] != deployment:
        raise ValueError("Changed manifest")


class Services:
    """One serialized controller with private, session-owned listeners."""

    def __init__(self):
        self._lock = threading.Lock()
        self._closed = threading.Event()
        self._cancel = threading.Event()
        self._gateway = None
        self._host = None
        self._host_cleanup = ExitStack()
        self.progress = ""

    @property
    def gateway_token(self):
        """For the host's local UI only. Never expose through the action registry."""
        return self._gateway.token if self._gateway else None

    def cancel(self):
        self._cancel.set()

    def _check(self):
        if self._cancel.is_set() or self._closed.is_set():
            raise InterruptedError("Stopped between operations")

    def _stage(self, index, message):
        self._check()
        self.progress = f"Computer {index + 1} · {message}"

    def _message(self, message):
        self._check()
        self.progress = message

    def close(self):
        self._closed.set()
        self.cancel()
        with self._lock:
            try:
                self._gateway_stop()
            finally:
                self._host_stop()

    def run(self, action_name, params):
        """Consume a trusted host plan only. Exceptions must not disclose plan values."""
        if self._closed.is_set() or not self._lock.acquire(False):
            raise RuntimeError("Controller unavailable")
        try:
            self._cancel.clear()
            self._check()
            if not permitted(action_name):
                raise ValueError("Unavailable in this distribution")
            fn, example = _ACTIONS[action_name]
            if not isinstance(params, dict) or not params.keys() <= example.keys():
                raise ValueError("Unexpected parameter")
            encoded = canonical(params)
            guard(len(encoded), 2 << 20)
            args = json.loads(encoded)
            self.progress = fn.__doc__
            from . import fleet
            endpoints = args.get("endpoints", [])
            if not isinstance(endpoints, list) or len(endpoints) > 8:
                raise ValueError("Invalid computer list")
            if args.get("endpoint") is not None:
                endpoints = endpoints + [args["endpoint"]]
            for endpoint in endpoints:
                fleet.validate_endpoint(endpoint)
            secrets = list(_credentials(args))
            if self._gateway:
                secrets.append(self._gateway.token)
            if self._host:
                secrets.append(self._host.host.token)
            result = fn(self, **args)
            if self._gateway:
                secrets.append(self._gateway.token)
            if self._host:
                secrets.append(self._host.host.token)
            return _public(result, secrets)
        except InterruptedError:
            raise InterruptedError("Stopped between operations") from None
        except Exception:
            raise ValueError("Controller action refused or unavailable. Check the approved inputs and service state.") from None
        finally:
            self.progress = ""
            self._lock.release()

    @_action("hub.search", dict(query="Qwen", architecture="", author="", task="text-generation", library="",
                                format="safetensors", license="", tag="", minimum="6B", maximum="9B",
                                sort="downloads", limit=25, ungated=False))
    def _hub_search(self, **filters):
        """Send approved filters to Hugging Face. Read models and limit. No weights are fetched."""
        from . import hub
        return hub.search(**filters, check=self._check)

    @_action("hub.files", dict(repo="EleutherAI/pythia-410m", revision="9879c9b5f8bea9051dcb0e68dff21493d67e9d4f"))
    def _hub_files(self, repo, revision):
        """List public Hugging Face files at an exact commit. Read files, total, repo, revision and url."""
        from . import hub
        return hub.files(repo, revision, self._check)

    @_action("fleet.discover", dict(bind="127.0.0.1", timeout=1.2))
    def _discover(self, bind, timeout=1.2):
        """Find opt-in clients on the specified interface. Discovery never pairs a client."""
        from .discovery import discover
        return discover(timeout=timeout, bind=bind)

    @_action("fleet.status", dict(endpoints=[_ENDPOINT]))
    def _status(self, endpoints):
        """Read authenticated inventory, active stages, serving limits, counts and timings."""
        from .fleet import status
        return status(endpoints)

    @_action("fleet.probe", dict(endpoint=_ENDPOINT))
    def _probe(self, endpoint):
        """Measure one client link and its FP32 compute rate."""
        from .discovery import probe
        return probe(endpoint)

    @_action("fleet.deploy", _PIPELINE)
    def _deploy(self, endpoints, manifest, deployment):
        """Deploy verified stages in host-approved order, pinned to a manifest digest."""
        from .fleet import deploy
        _check_pipeline(endpoints, manifest, deployment)
        result = deploy(endpoints, manifest, self._stage)
        if result["deployment"] != deployment:
            raise ValueError("Changed deployment")
        return result

    @_action("fleet.recover", _PIPELINE)
    def _recover(self, endpoints, manifest, deployment):
        """Repair only idle stages of the approved deployment."""
        from .fleet import deploy
        _check_pipeline(endpoints, manifest, deployment)
        return deploy(endpoints, manifest, self._stage, recover=deployment)

    @_action("fleet.stop", dict(endpoints=[_ENDPOINT], deployment="<manifest SHA-256>"))
    def _unload(self, endpoints, deployment):
        """Unload only matching stages and verify the resulting state."""
        from .fleet import stop
        return stop(endpoints, deployment)

    @_action("fleet.trace", {**_PIPELINE, "endpoints":[_ENDPOINT, _ENDPOINT], "ids":[1,3,7], "steps":3})
    def _trace(self, endpoints, manifest, deployment, ids, steps=3):
        """Trace 1–16 token steps on the approved deployment. Return timings and byte counts without payloads."""
        from .device_trace import paired
        _check_pipeline(endpoints, manifest, deployment)
        return paired(dict(endpoints=endpoints, manifest=manifest, deployment=deployment,
                           ids=ids, steps=steps), self._stage)

    @_action("fleet.infer", dict(**_PIPELINE, ids=[1, 3, 7], count=1))
    def _infer(self, endpoints, manifest, deployment, ids, count=1):
        """Generate up to 32 greedy tokens from IDs or text. Include top five and stage telemetry."""
        from .fleet_ui import _work
        if type(count) is not int or not 1 <= count <= 32 or not isinstance(ids, (str, list)) or len(ids)>65536:
            raise ValueError("Invalid token budget")
        traces = []
        result = {"steps": traces, "deployment": deployment}
        class Events:
            def put(_, event):
                key, value = event
                if key == "progress":
                    self.progress = value
                elif key == "token":
                    generated, ranked, stages, elapsed, text = value
                    traces.append(dict(top=ranked, stages=stages, elapsed_ms=elapsed))
                    result.update(generated=generated, text=text)
                elif key == "error":
                    self._check()
                    raise ValueError("Generation failed")
                elif key == "status":
                    result["machines"] = value
        _work(Events(), self._cancel, "infer", endpoints, manifest, deployment, ids, count)
        return result

    @_action("placement.solve", dict(**_PROBLEM, profiles=[_PROFILE]))
    def _solve(self, **problem):
        """Rank ordered stage cuts under measured memory, compute and link constraints."""
        from .placement import solve
        return solve(**problem, check=self._check)

    @_action("placement.measure", dict(endpoints=[_ENDPOINT], manifest="", deployment="", model="",
                                       ids=[1, 3, 7], steps=2, repeats=3, reserve=0))
    def _measure(self, endpoints, ids, model="", manifest="", deployment="", steps=2, repeats=3, reserve=0):
        """Benchmark local and paired inference. Optionally verify an active manifest and digest."""
        from .placement import measure
        if manifest or deployment:
            _check_pipeline(endpoints, manifest, deployment)
        return measure(endpoints, manifest, model, ids, steps, repeats, reserve,
                       check=self._check, progress=self._message)

    @_action("placement.publish", dict(directory="chosen-layout", model="", endpoints=[_ENDPOINT],
                                       report={}, index=0))
    def _publish(self, directory, model, endpoints, report, index=0):
        """Revalidate a measured candidate and export it under the approved empty directory."""
        from .placement import publish
        if type(index) is not int or index < 0 or any(Path(directory).iterdir()):
            raise ValueError("Invalid destination or candidate")
        _, path = publish(directory, model, endpoints, report, index, check=self._check)
        return dict(order=report["candidates"][index]["order"], deployment=file_sha(path),
                    revision=report["revision"])

    @_action("experts.study", dict(path="", calibration=None, validation=None, nodes=2, replicas=2,
                                  endpoints=[], capacity=None, map_path=""))
    def _experts(self, **params):
        """Compare co-activation placement and replicas locally or on paired idle clients."""
        from .moe import study
        return study(cancel=self._cancel, **params)

    @_action("engines.discover", {})
    def _engine_discover(self):
        """Check local native server availability without revealing executable paths."""
        from .engines import discover
        return {name:bool(path) for name, path in discover().items()}

    @_action("engines.inspect", dict(source="model.gguf"))
    def _engine_inspect(self, source):
        """Inspect the metadata and identity of one approved GGUF file or checkpoint directory."""
        from .engines_models import inspect_model
        return inspect_model(source)

    @_action("engines.catalog", dict(engine="ollama", port=11434))
    def _catalog(self, engine, port):
        """List local model identifiers from a selected native runtime on loopback."""
        from .engines import catalog
        return catalog(engine, port)

    @_action("engines.profiles", dict(endpoint=None))
    def _profiles(self, endpoint=None):
        """List approved profiles on one client. A null endpoint selects the local registry."""
        from .engines import profiles
        return profiles(endpoint)

    @_action("engines.control", dict(**_ENGINE, action="status"))
    def _engine_control(self, name, action, endpoint=None):
        """Start, stop or check status of an already approved native profile."""
        from .engines import control
        if action not in ("status", "start", "stop"):
            raise ValueError("Unsupported profile action")
        return control(endpoint, action, name)

    @_action("engines.generate", dict(**_CHAT, temperature=0.0))
    def _generate(self, name, messages, endpoint=None, max_tokens=16, temperature=0.0):
        """Generate a bounded native completion using an approved profile."""
        from .engines import generate
        return generate(endpoint, name, messages, max_tokens, temperature)

    @_action("engines.benchmark", dict(**_CHAT, repeats=3))
    def _benchmark(self, name, messages, endpoint=None, max_tokens=16, repeats=3):
        """Measure repeated calls to an approved profile after warm-up."""
        from .engines import benchmark
        return benchmark(endpoint, name, messages, max_tokens, repeats, cancel=self._cancel)

    @_action("sites.list", {})
    def _sites(self):
        """List customer site IDs and names without addresses or credentials."""
        settings = _site_settings()
        return [dict(site=key, name=settings.value(f"sites/{key}/name", "Local network"),
                     brand=settings.value(f"sites/{key}/brand", ""))
                for key in _site_keys(settings)]

    @_action("sites.configure", dict(site="", name="New site", brand="DeepTrainer"))
    def _configure_site(self, site, name, brand=None):
        """Create a site with an empty ID or rename an existing ID. Optionally set its branding."""
        settings = _site_settings()
        keys = _site_keys(settings)
        name = name.strip()
        if (site != "" and site not in keys or not name or len(name) > 80 or not name.isprintable()
                or brand is not None and (len(brand) > 120 or not brand.isprintable())
                or any(settings.value(f"sites/{key}/name", "Local network").casefold() == name.casefold()
                       for key in keys if key != site)):
            raise ValueError("Invalid site ID, duplicate name or invalid branding")
        create = site == ""
        if create:
            site = uuid4().hex
        settings.setValue(f"sites/{site}/name", name)
        if brand is not None:
            settings.setValue(f"sites/{site}/brand", brand.strip())
        if create:
            settings.setValue("sites/index", ",".join(keys[1:] + [site]))
        _sync(settings)
        return dict(site=site, created=create)

    @_action("sites.record", dict(site="local", report={}))
    def _record_site(self, site, report):
        """Store a placement measurement under one site using the desktop's filtered history."""
        from .sites import SiteControls
        settings = _site_settings()
        if (site not in _site_keys(settings) or report["schema"] != "DEEPTRAINER.placement/1"
                or not 1 <= len(report["profiles"]) <= 8
                or any(True for _ in _credentials(report))):
            raise ValueError("Invalid site measurement")
        class History:
            def site_key(_, key):
                return f"sites/{site}/{key}"

            def _notice(_, message):
                pass
        history = History()
        history.settings = settings
        SiteControls.save_measurement(history, report)
        _sync(settings)
        return dict(site=site, revision=report["revision"], recorded=True)

    @_action("sites.history", dict(site="local"))
    def _history(self, site):
        """Read saved measurement summaries for a single named site."""
        settings = _site_settings()
        if site not in _site_keys(settings):
            raise ValueError("Unknown site")
        return json.loads(settings.value(f"sites/{site}/measurements", "[]"))

    @_action("economics.evaluate", dict(record=dict(**_PROBLEM, profiles=[_PROFILE]),
                                        scenarios=[dict(name="Faster", speed_factor=2, capital_gbp=500)],
                                        assumptions=dict(target_latency_ms=200), power_w=150,
                                        site={"name":"Local network","brand":"DeepTrainer"}, html=False))
    def _economics(self, record, scenarios, assumptions=None, power_w=150, site=None, html=False):
        """Compare upgrades with keeping current hardware, optionally returning printable HTML."""
        from . import economics as e
        if "problem" in record:
            record = dict(**record["problem"], profiles=record["profiles"], model=record["revision"][:12],
                          date=record["created"], measured_ms=(record.get("active") or record.get("baseline") or {}).get("p50_ms"))
        if not 1 <= len(record["profiles"]) <= 8 or len(scenarios)>32 or type(html) is not bool:
            raise ValueError("Invalid comparison")
        options = [e.make_baseline_scenario(record, power_w=power_w)]
        for scenario in scenarios:
            i = scenario.get("machine_index", 0)
            if type(i) is not int or not 0 <= i < len(record["profiles"]) or "is_baseline" in scenario:
                raise ValueError("Invalid upgrade")
            options.append(replace(e.make_baseline_scenario(record, i, power_w), is_baseline=False, **scenario))
        a = e.EnergyAssumptions(**(assumptions or {}))
        rows, best = e.evaluate_all(record, options, a)
        result = dict(rows=[asdict(row) for row in rows], best=asdict(best) if best else None,
                      recommendation=e.build_recommendation_text(rows, best, a))
        if html:
            result["html"] = e.render_report_html(record, site or {}, rows, a)
        return result

    @_action("gateway.start", dict(mode="engine", model_name="approved-model", port=0, endpoint=None,
                                   endpoints=[], manifest="", deployment="", token="", timeout_s=30.0))
    def _gateway_start(self, mode, deployment="", **options):
        """Start one authenticated loopback API. Its token is reserved for the local host."""
        from .gateway import GatewayConfig, GatewayServer
        if self._gateway or (options.get("token") and not re.fullmatch(r"[A-Za-z0-9_-]{32,128}", options["token"])):
            raise ValueError("Gateway already active or invalid token")
        if mode == "pipeline":
            _check_pipeline(options["endpoints"], options["manifest"], deployment)
        self._gateway = GatewayServer(GatewayConfig(mode, **options)).start()
        return self._gateway_status()

    @_action("gateway.status", {})
    def _gateway_status(self):
        """Get the local API address, configuration and availability."""
        g = self._gateway
        return dict(running=g.is_running, base_url=g.base_url, mode=g.mode, model=g.model_id) if g else {"running":False}

    @_action("gateway.stop", {})
    def _gateway_stop(self):
        """Stop this session's loopback API."""
        if self._gateway:
            self._gateway.stop()
            self._gateway = None
        return self._gateway_status()

    @_action("host.start", dict(root="InferenceClient", bind="127.0.0.1", port=0, memory=1<<30,
                                disk=2<<30, discoverable=False))
    def _host_start(self, root, bind="127.0.0.1", port=0, memory=1<<30, disk=2<<30, discoverable=False):
        """Start a session-owned HTTPS stage client. Pairing stays in the private host folder."""
        from .host import ClientHost, Server
        from .discovery import Responder
        addr = ipaddress.IPv4Address(bind)
        if (self._host or not (addr.is_loopback or any(addr in ipaddress.ip_network(n)
                for n in ("10.0.0.0/8","172.16.0.0/12","192.168.0.0/16")))
                or type(discoverable) is not bool or type(port) is not int or not 0 <= port <= 65535
                or any(type(v) is not int or not 1 <= v < 2**63 for v in (memory, disk))):
            raise ValueError("Invalid host configuration")
        with ExitStack() as tools:
            host = ClientHost(root, memory, disk)
            server = tools.enter_context(Server(host, bind, port))
            if discoverable:
                tools.callback(Responder(bind, server.server_port, host.fingerprint).start().close)
            thread = threading.Thread(target=server.serve_forever, args=(.1,), daemon=True)
            thread.start()
            tools.callback(thread.join, 2)
            tools.callback(server.shutdown)
            self._host = server
            self._host_cleanup = tools.pop_all()
        return self._host_status()

    @_action("host.status", {})
    def _host_status(self):
        """Read this session's client address, certificate fingerprint and serving state."""
        if not self._host:
            return dict(running=False)
        addr, port = self._host.server_address
        return dict(running=True, url=f"https://{addr}:{port}", fingerprint=self._host.host.fingerprint,
                    status=self._host.host.status())

    @_action("host.stop", {})
    def _host_stop(self):
        """Stop the session's HTTPS stage client and discovery responder."""
        self._host_cleanup.close()
        self._host = None
        return dict(running=False)

    @_action("installer.verify", dict(destination="DeepTrainer-clients", developer=False))
    def _verify(self, destination, developer=False):
        """Check the active installation against its trusted digest and publisher."""
        return self._install_result("current", destination, developer)

    @_action("installer.install", dict(destination="DeepTrainer-clients", developer=False,
                                       manifest="build.json", expected_digest="<manifest SHA-256>"))
    def _install(self, destination, manifest, expected_digest, developer=False):
        """Verify an explicitly pinned package and select it as the active client."""
        return self._install_result("install", destination, developer, manifest=manifest, expected_digest=expected_digest)

    @_action("installer.rollback", dict(destination="DeepTrainer-clients", developer=False))
    def _rollback(self, destination, developer=False):
        """Restore the previous verified installation without launching any executable."""
        return self._install_result("rollback", destination, developer)

    @staticmethod
    def _install_result(op, destination, developer, **options):
        from . import installer
        if type(developer) is not bool:
            raise ValueError("Developer opt-in must be a boolean")
        result = {"current":installer.current,"install":installer.install,"rollback":installer.rollback}[op](
            destination=destination, developer=developer, **options)
        return {k:v for k,v in result.items() if k != "launch"}
