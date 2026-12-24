"""Project-scoped MCP requests, approval and result disclosure on the desktop thread."""
import base64
import json
import secrets
import time
from concurrent.futures import ThreadPoolExecutor

from .common import canonical, digest, guard, VERSION
from .native import core
from .research_controls import Services
from .workspace import TERMINAL
from . import research_policy as policy

LOCAL = {
    "figure_from_result": ("Project a granted vector or matrix. Use * once to select a column of records. Display with studio_view.",
                           dict(job="$job",field="steps",path=["*","logits"],method="pca",clusters=0,annotations=[])),
    "lab_view": ("Render a completed Model Lab result. View and PNG can disclose the visible job data.",
                 dict(job="$job", settings={}, capture=False)),
    "studio_view": ("Inspect a research figure. See controls in catalog. Capture includes visible data and images.",
                    dict(job="$job",settings={},capture=False)),
    "studio_inputs": ("Resolve verified video frames or a trained model as JEPA Lab inputs. With step, return resume parameters. Discloses local paths and inputs.",
                      dict(job="$job",selected=[0,1,2,3])),
    "jepa_view": ("Inspect a completed JEPA job. Optional capture returns the input and figure as PNG.",
                  dict(job="$job",mode="rollout",layer=1,frame=0,patch=0,opacity=80,capture=False)),
    "observatory": ("View timing, step curves and comparisons for permitted jobs.",
                    dict(job="$job", reference="", metric="runs:elapsed_s", state="all", text="")),
    "examine": ("Grant read access to an existing completed project job and selected result fields.",dict(job="job ID")),
    "jepa_trend": ("Compare 2–64 JEPA jobs on the same input and grid in the specified order.",
                   dict(jobs=["first job","second job"],layer=1)),
    "project_history": ("List job IDs, state and operation without parameters, text or results.",dict(offset=0,limit=50)),
    "project_diagnostics": ("Inspect build, project schema and job counts.",{}),
    "project_title": ("Rename this project.",dict(title="Research")),
    "project_clear_cache": ("Remove only the project's derived cache.",{}),
    "project_reconnect": ("Reconnect the project worker if disconnected.",{}),
}
PROTOCOLS = ("2025-11-25","2025-06-18","2025-03-26","2024-11-05")
_TYPES = dict(params="object",variation="object",fields="array",offset="integer",limit="integer",path="array")
_TOOLS = {
    "catalog": ("Discover actions. Pass an operation to see its input example. Examples never confer permission.",(),("operation",)),
    "propose": ("Request local approval for exact parameters and result fields. Nothing runs until approved and submitted. Do not send credentials.",("operation","params"),("fields",)),
    "permissions": ("Inspect pending requests and host-approved plans, expiry, remaining uses and accessible results.",(),()),
    "submit": ("Run an approved plan. Supply job for a $job binding. Use one exact approved variation or, with vary=true, a JEPA patch variation.",("plan",),("job","variation")),
    "audit": ("Page through this session’s decisions and job handles. No inputs or tokens.",(),("offset","limit")),
    "status": ("Read progress, state and pause identity for a granted job.",("job",),()),
    "read": ("Read an approved top-level field. Optional nested path uses array indices or object keys. Page arrays or strings with offset and limit.",("job","field"),("path","offset","limit")),
    "resume": ("Continue a live breakpoint using its current pause ID and an authorized mode.",("job","pause","mode"),()),
    "cancel": ("Request cancellation of an authorized job.",("job",),()),
}


def tools():
    result = []
    for name,(doc,required,optional) in _TOOLS.items():
        props = {k:dict(type=_TYPES.get(k,"string")) for k in required+optional}
        if "fields" in props:
            props["fields"]["items"] = {"type":"string"}
        if "path" in props:
            props["path"]["items"] = {"anyOf":[{"type":"string"},{"type":"integer"}]}
        result.append(dict(name=name,description=doc,inputSchema=dict(type="object",additionalProperties=False,
                                                                   required=list(required),properties=props)))
    return result


def _fields(values):
    if not isinstance(values,list) or len(values)>128 or not all(isinstance(s,str) and 0<len(s)<=128 for s in values):
        raise ValueError("Choose output names explicitly")
    return sorted(set(values))


class Session:
    def __init__(self, window, seconds=900, *, role="Exact approvals", runs=1000, downloads=0, memory=None):
        from . import research_views, research_controls
        if type(seconds)!=int or not 1<=seconds<=86400:
            raise ValueError("Invalid lifetime")
        self.window = window
        self.project = window.project
        self.end = time.monotonic()+seconds
        self.limits = (self.project.manifest["memory"], self.project.manifest["disk"])
        self.memory = self.limits[0] if memory is None else memory
        if (role not in policy.ROLES or type(runs) is not int or not 1 <= runs <= 10000
                or type(downloads) is not int or not 0 <= downloads <= 1 << 50
                or type(self.memory) is not int or not 0 < self.memory <= self.limits[0]):
            raise ValueError("Invalid session limits")
        self.role, self.runs, self.downloads = role, runs, downloads
        self._seals = {}
        self.plans, self.pending, self.jobs, self.audit = {}, {}, {}, []
        self.revoked = False
        self._ids = {}
        self.services = Services()
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.background = None
        self.views = research_views.catalog()
        self.actions = research_controls.catalog()
        self.screen = {name:dict(description=d,example=p) for name,(d,p) in LOCAL.items()}
        from .studio import TOOLS,module
        self.screen["lab_view"]["controls"] = dict(tab=0, group="", query="", offset=0, selected="",
            metric="bytes", camera=dict(yaw=-34, pitch=24, zoom=1))
        self.screen["studio_view"]["controls"] = {op:module(op).control_example() for op in TOOLS}

    def active(self):
        current = (self.project.manifest["memory"],self.project.manifest["disk"])
        return core.grant_active(self.revoked,time.monotonic(),self.end,
                                 self.window.project is self.project,self.project.closed,self.limits==current)

    def close(self):
        if self.revoked:
            return
        self.revoked = True
        self.services.cancel()
        self.executor.submit(self.services.close)
        self.executor.shutdown(wait=False)
        self.plans.clear()
        self._ids.clear()
        self._seals.clear()
        self.pending.clear()
        self.jobs.clear()

    def catalog(self):
        hello = self.project.hello or {}
        worker = {op:dict(description="Project worker · "+group, example=hello["examples"].get(op,{}))
                  for op,group in hello.get("groups",{}).items()}
        entries = {**worker, **self.views, **self.actions, **self.screen}
        scope = policy.SCOPES.get(self.role, entries)
        return {op:dict(item, output_examples=policy.OUTPUTS.get(op, []),
                        variation_keys=list(policy.VARIATIONS.get(op, ())),
                        execution="worker" if op in worker or op=="figure_from_result" else "service" if op in self.actions else "desktop")
                for op,item in entries.items() if op in scope}

    def _record(self, name, outcome, ref=""):
        self.audit.append(dict(time=time.time(),action=name,outcome=outcome,id=ref))
        del self.audit[:-1000]

    def _plan(self, operation, params, fields):
        if operation not in self.catalog() or not isinstance(params,dict):
            raise ValueError("Unknown operation or invalid parameters")
        if operation == "cloud" and "provenance" in params:
            raise ValueError("Use figure_from_result to bind a project source")
        if operation == "library_inventory" and params.get("root"):
            raise ValueError("Only the managed library is available remotely")
        raw = canonical(params)
        guard(len(raw), 256<<10)
        return dict(operation=operation,params=json.loads(raw),fields=_fields(fields))

    def approve(self, operation, params, fields=(), count=1, cancel=False, resume=False, vary=False, alternatives=None):
        """Local operator only. No protocol handler can invoke this method."""
        if not self.active() or type(count)!=int or not 1<=count<=1000 or type(cancel)!=bool or type(resume)!=bool:
            raise ValueError("Inactive session or invalid grant")
        p = self._plan(operation,params,list(fields) if isinstance(fields,tuple) else fields)
        alternatives = policy.validate_choices(operation, alternatives)
        if alternatives and vary:
            raise ValueError("Choose either exact alternatives or JEPA patch variations")
        if operation == "library_download" and policy.download_cost(p["params"], self.memory) > self.downloads:
            raise ValueError("Download exceeds the session budget")
        if type(vary)!=bool or (vary and operation!="jepa_analyze"):
            raise ValueError("Only JEPA analysis supports patch variations")
        if operation=="examine":
            jid=params["job"]
            if self.project.jobs[jid]["state"]!="succeeded" or cancel or resume:
                raise ValueError("Choose a completed job")
        dynamic = params.get("job")=="$job" and (operation in self.views or operation in self.screen)
        if dynamic and operation=="examine":
            raise ValueError("Choose a specific result")
        key = self._id(p)
        self.pending.pop(key,None)
        self.plans[key]=dict(**p,remaining=count,cancel=cancel,resume=resume,bind=dynamic,vary=vary,alternatives=alternatives)
        self._seals[key] = self._seal(self.plans[key])
        self._record(operation,"approved",key)
        return key

    @staticmethod
    def _seal(plan):
        return digest({k:v for k,v in plan.items() if k != "remaining"})

    def _id(self, data):
        # Random handles avoid publishing an offline digest of private plan parameters.
        return self._ids.setdefault(digest(data),secrets.token_hex(16))

    def _public(self):
        return dict(seconds=int(self.end-time.monotonic()),role=self.role,
                    limits=dict(memory=self.memory,disk=self.limits[1],runs=self.runs,download_bytes=self.downloads),
                    plans={k:{n:p[n] for n in ("operation","fields","remaining","cancel","resume","bind","vary","alternatives")}
                           for k,p in self.plans.items()},pending=list(self.pending),
                    jobs={j:v["fields"] for j,v in self.jobs.items()})

    def _screen(self, op, params):
        from . import research_views
        if op in self.views:
            return research_views.run(self.window,op,params)
        opts = dict(params)
        if op=="project_history":
            offset,limit=opts.get("offset",0),opts.get("limit",50)
            if not (type(offset)==type(limit)==int and offset>=0 and 1<=limit<=250):
                raise ValueError("Invalid page")
            jobs=list(reversed(self.project.jobs.values()))
            return dict(total=len(jobs),runs=[{k:r[k] for k in ("id","operation","state","created")}
                                              for r in jobs[offset:offset+limit]])
        if op=="project_diagnostics":
            return self.project.diagnostics()
        if op=="project_title":
            title=opts["title"]
            if not isinstance(title,str) or not 1<=len(title.strip())<=128:
                raise ValueError("Invalid title")
            self.project.save(title=title)
            self.window.setWindowTitle(f"{title}   —   DeepTrainer  {VERSION}")
            return {"updated":True}
        if op=="project_clear_cache":
            self.project.clear_cache()
            return {"cleared":True}
        if op=="project_reconnect":
            self.project.start()
            return {"started":bool(self.project.worker)}
        if op=="jepa_trend":
            from .jepa_trend import _compare, _summary
            jobs=opts.pop("jobs")
            if (not isinstance(jobs,list) or not 2<=len(jobs)<=64 or len(set(jobs))!=len(jobs)
                    or any(self.project.jobs[i]["operation"]!="jepa_analyze" for i in jobs)):
                raise ValueError("Expected distinct JEPA results")
            return _compare({i:_summary(self.project.result(i)) for i in jobs}, **opts)
        jid = opts.pop("job")
        if op=="lab_view":
            from .lab_results import render
            return render(self.window,jid,**opts)
        if op=="studio_view":
            from .studio import render
            if opts.keys()-{"settings","capture"}:
                raise ValueError("Unknown figure option")
            external = None
            if self.jobs.get(jid,{}).get("operation")=="fleet.trace":
                if self._status(jid)["state"]!="succeeded":
                    raise ValueError("Wait for a successful trace")
                external = self.jobs[jid]["future"].result()
            return render(self.window,jid,external=external,**opts)
        if op=="studio_inputs":
            from .studio import followup
            return followup(self.project,jid,**opts)
        if op=="jepa_view":
            if self.project.jobs[jid]["operation"]!="jepa_analyze":
                raise ValueError("Expected a JEPA run")
            lab = self.window.open_jepa()
            if lab.jid:
                raise ValueError("Busy")
            lab.configure(self.project.jobs[jid]["params"])
            lab.display(self.project.result(jid))
            lab.displayed_job = jid
            capture = opts.pop("capture",False)
            if type(capture)!=bool:
                raise ValueError("Invalid image request")
            lab.set_view(**opts)
            result = lab.view_state()
            if capture:
                result["png"] = base64.b64encode(lab.capture()).decode("ascii")
            return result
        if op=="observatory":
            dialog = self.window.open_observatory()
            dialog.set_filter(text=opts.pop("text",""),state=opts.pop("state","all"))
            ref = opts.pop("reference",None) or None
            if opts.keys()-{"metric"}:
                raise ValueError("Unknown option")
            dialog.select_job(jid)
            dialog.compare_to(ref)
            if opts.get("metric"):
                dialog.set_metric(opts["metric"])
            return dialog.snapshot(allowed={jid,ref} - {None})
        raise ValueError("Unknown view")

    def _submit(self,plan,job=None,variation=None):
        p = self.plans[plan]
        if self.runs <= 0 or self._seals[plan] != self._seal(p):
            raise PermissionError
        exact = variation is not None and any(canonical(variation) == canonical(x) for x in p["alternatives"])
        # Recheck the immutable approval, including disclosure fields, before
        # applying permitted patch changes or binding a session-owned result.
        approved = self._ids.get(digest({k:p[k] for k in ("operation","params","fields")}),"")
        source = None
        if job is not None:
            record = self.jobs[job]
            source = (record.get("worker",False),record["operation"])
        remaining = core.grant_dispatch(self.active(),(plan,approved),
                                        (p["remaining"],p["bind"],p["vary"]),
                                        p["operation"],source,None if exact else variation)
        op,params = p["operation"],dict(p["params"])
        if variation is not None:
            params.update(variation)
        if job is not None:
            params["job"] = job
        if op in self.actions and self.background and not self.background.done():
            raise ValueError("Controller busy")
        if op == "figure_from_result":
            from .figures import from_result
            parent,field = params.pop("job"),params.pop("field")
            if not self.jobs[parent].get("worker") or field not in self.jobs[parent]["fields"]:
                raise PermissionError
            params = from_result(self.project,parent,field,params.pop("path",[]),params)
        cost = policy.download_cost(params,self.memory) if op == "library_download" else 0
        if cost > self.downloads:
            raise PermissionError
        if op == "host.start" and params.get("memory", 1 << 30) > self.memory:
            raise PermissionError
        p["remaining"] = remaining
        self.runs -= 1
        self.downloads -= cost
        self._record(op,"dispatch",plan)
        jid = secrets.token_hex(16)
        rec = dict(fields=p["fields"],cancel=p["cancel"],resume=p["resume"],operation=op)
        if op=="examine":
            jid = params["job"]
            rec.update(worker=True)
        elif op == "figure_from_result":
            jid = self.project.submit("cloud",params,parent=parent,memory_limit=self.memory)
            rec.update(worker=True)
        elif op in self.actions:
            self.background = self.executor.submit(self.services.run,op,params)
            rec.update(future=self.background)
        elif op in self.views or op in self.screen:
            rec.update(result=self._screen(op,params))
        else:
            jid = self.project.submit(op,params,memory_limit=self.memory)
            rec.update(worker=True)
        rec["plan"] = plan
        self.jobs[jid] = rec
        return self._status(jid)

    def _status(self,jid):
        rec = self.jobs[jid]
        out = dict(job=jid,operation=rec["operation"],fields=rec["fields"],plan=rec["plan"],build=VERSION)
        if rec.get("worker"):
            job = self.project.jobs[jid]
            out.update(state=job["state"])
            if "fraction" in job:
                out["fraction"] = 1 if job["state"]=="succeeded" else job["fraction"]
            if rec["resume"] and job["state"]=="paused":
                out["pause"] = job["pause_id"]
        elif "future" in rec:
            f = rec["future"]
            if f.done():
                if f.cancelled() or isinstance(f.exception(),InterruptedError):
                    out["state"]="cancelled"
                else:
                    out["state"]="failed" if f.exception() else "succeeded"
            else:
                out["state"]="running"
        else:
            out["state"]="succeeded"
        return out

    def _read(self,job,field,path=None,offset=0,limit=128):
        rec = self.jobs[job]
        if not core.grant_read(self.active(),rec["fields"],field,self._status(job)["state"],
                               offset,limit,len(path or [])):
            raise PermissionError
        if rec.get("worker"):
            result = self.project.result(job)
        elif "future" in rec:
            result = rec["future"].result()
        else:
            result = rec["result"]
        if not isinstance(result,dict):
            result={"value":result}
        value = result[field]
        for step in path or []:
            if not ((type(step)==int and step>=0 and isinstance(value,list)) or
                    (isinstance(step,str) and isinstance(value,dict))):
                raise ValueError("Invalid selection")
            value=value[step]
        page = {}
        if isinstance(value,(list,str)):
            page.update(total=len(value),offset=offset)
            value=value[offset:offset+limit]
        if len(canonical(value))>2<<20:
            raise ValueError("Select a smaller field or page")
        return dict(job=job,field=field,value=value,**page)

    def call(self,name,args):
        try:
            if not self.active():
                raise PermissionError
            _,req,opt=_TOOLS[name]
            if not isinstance(args,dict) or not set(req)<=args.keys()<=set(req+opt):
                raise ValueError("Invalid arguments")
            types = {"object":dict,"integer":int,"array":list,"string":str}
            if any(type(v)!=types[_TYPES.get(k,"string")] for k,v in args.items()):
                raise ValueError("Invalid argument type")
            if name=="catalog":
                catalog=self.catalog()
                if "operation" in args:
                    return catalog[args["operation"]]
                return dict(operations=sorted(catalog),ready=bool(self.project.hello))
            if name=="audit":
                offset, limit = args.get("offset",0), args.get("limit",100)
                if offset < 0 or not 1 <= limit <= 250:
                    raise ValueError("Invalid audit page")
                return dict(total=len(self.audit),events=self.audit[offset:offset+limit])
            if name=="permissions":
                return self._public()
            if name=="propose":
                p=self._plan(args["operation"],args["params"],args.get("fields",[]))
                if len(self.pending)>=20 or len(self._ids)>=512:
                    raise ValueError("Review pending proposals")
                key=self._id(p)
                if key not in self.plans:
                    self.pending[key]=p
                self._record(name,"requested",key)
                return dict(plan=key,approved=key in self.plans and self.plans[key]["remaining"]>0)
            if name=="submit":
                result=self._submit(**args)
            elif name=="read":
                result=self._read(**args)
            else:
                jid=args["job"]
                rec=self.jobs[jid]
                worker=rec.get("worker",False)
                running="future" in rec and not rec["future"].done()
                if not core.grant_control(name,worker,running,rec["cancel"],rec["resume"],args.get("mode","")):
                    raise PermissionError
                if name=="cancel":
                    if worker:
                        self.project.cancel(jid)
                    else:
                        self.services.cancel()
                if name=="resume":
                    self.project.resume(jid,args["mode"],pause_id=args["pause"])
                result=self._status(jid)
            if name!="status":
                self._record(name,"ok",result.get("job",""))
            return result
        except Exception as e:
            self._record(name if name in _TOOLS else "unknown","refused")
            raise PermissionError("Outside grant, invalid input or result unavailable") from e

    def rpc(self,request):
        if not self.active() or not isinstance(request,dict) or request.get("jsonrpc")!="2.0":
            raise ValueError("Invalid request")
        if "id" not in request:
            return None
        if type(request["id"]) not in (int,str):
            raise ValueError("Invalid id")
        response=dict(id=request["id"],jsonrpc="2.0")
        method,p=request.get("method"),request.get("params",{})
        try:
            if method=="initialize":
                v=p.get("protocolVersion")
                result=dict(protocolVersion=v if v in PROTOCOLS else PROTOCOLS[0],
                            serverInfo=dict(name="DeepTrainer Research",version=VERSION),capabilities={"tools":{}})
            elif method=="tools/list":
                result={"tools":tools()}
            elif method=="tools/call":
                if p.keys()-{"name","arguments","_meta"}:
                    raise ValueError
                value=self.call(p["name"],p.get("arguments",{}))
                result=dict(content=[dict(type="text",text=canonical(value).decode())],structuredContent=value)
            elif method=="ping":
                result={}
            else:
                return dict(response,error=dict(code=-32601,message="Unknown method"))
            return dict(response,result=result)
        except Exception:
            return dict(response,error=dict(code=-32602,message="Outside grant, invalid arguments or unavailable result"))
