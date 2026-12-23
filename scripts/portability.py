"""S17-T02 and P3. Reopen the other desktop's --verify project, relink and execute."""
import argparse
import json
from pathlib import Path
import platform
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deeptrainer.common import atomic_json, file_sha
from deeptrainer.sdk import Client
from deeptrainer.workspace import Project


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("exercise", type=Path)
    cli.add_argument("model", type=Path)
    cli.add_argument("report", type=Path)
    args = cli.parse_args()
    source = json.loads((args.exercise / "exercise.json").read_bytes())
    assert source["complete"] and source["platform"] != platform.platform()
    project = Project.open(args.exercise / "Étude 01.deeptrainer")
    with Client(project) as client:
        jobs = list(project.jobs.values())
        original = {j["id"]: project.result(j["id"]) for j in jobs if j["state"]=="succeeded"}
        baseline = next(r for r in original.values() if "logits" in r)
        imported = next(j for j in jobs if j["operation"] == "import_model" and
                        original[j["id"]]["config"].get("family") == "pythia")
        revision = original[imported["id"]]["revision"]
        linked = client.run("relink_model", {"revision":revision,"model":str(args.model.resolve())})
        assert linked["revision"] == revision
        export = next(j for j in jobs if j["operation"]=="export_variant")
        bundle = project.work(export["id"]) / "variant"
        sha = file_sha(bundle/"model.safetensors")
        assert sha == original[export["id"]]["sha256"]
        imported_variant = client.run("import_model",{"model":str(bundle)})
        assert imported_variant["parameters"] == 1576 and not imported_variant["aliases"]
        predicted = client.run("infer",{"model":str(bundle),"ids":[1,3,7]})
        errors = [abs(x-y) for a,b in zip(predicted["logits"],baseline["logits"],strict=True)
                  for x,y in zip(a,b,strict=True)]
        assert len(errors)==48 and max(errors)<=1e-5
        resumed = next(j for j in jobs if j["operation"]=="train" and "resume" in j["params"])
        training = client.run("import_model",{"model":str(project.work(resumed["id"])/"revision")})
        assert training["parameters"] == 1576
        atomic_json(args.report,dict(source=source["platform"],destination=platform.platform(),project=project.id,
            original_results_verified=len(original),relinked=revision,variant_sha256=sha,logits=len(errors),
            max_error=max(errors),trained_revision=training["revision"]))


if __name__ == "__main__":
    main()
