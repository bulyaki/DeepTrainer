"""Local session ceilings. Every operation still needs its own reviewed inputs."""
import json
from types import SimpleNamespace

from .common import canonical, guard

ROLES = ("Exact approvals", "Observer", "Analyst", "Researcher", "Experimenter",
         "Distributed researcher")

# Positive lists keep future operations out of the named roles until classified.
_OBSERVE = set("""
project_history project_diagnostics examine observatory studio_view lab_view jepa_view
view_job view_operation view_explore view_camera view_graph view_matrix view_split
view_capture view_state
""".split())
_ANALYZE = _OBSERVE | set("""
import_model graph_inspect graph_compare architecture capabilities gguf onnx
check_compatibility compare_arrays compare_models compare_profiles tensor_slice
tensor_stats tensor_svd library_inventory plan_capture estimate_budget estimate_parameters
jepa_describe jepa_trend study_compare study_verify plugin_run
figure_from_result placement.solve economics.evaluate
""".split())
_RESEARCH = _ANALYZE | set("""
hub.search hub.files library_plan library_download repository_search repository_files
infer debug profile profile_forward explore context_retention_study context_study_report
device_trace device_parity attribution inspect_attention trace_cache jepa_analyze
video_study action_world studio_inputs cloud fit_pca fit_probe compare_behavior
index_activations query_activations search_context channel framework_capabilities
framework_generate framework_onnx feature_study model_circuit_study alignment_study
grounded_answer_study knowledge_timeline_study reasoning_error_study alternative_design_study
create_notebook update_notebook export_report replay_report study_export
""".split())
_EXPERIMENT = _RESEARCH | set("""
train jepa_train preview_training experiment experiment_preview replay_experiment
split_model separation_study hypothesis_search path_intervention sweep_interventions
apply_vector_intervention direction_experiment save_direction create_tiny patch_model
fork_trace fit_sae evaluate_sae compare_variants validate_design build_candidate_graph
view_design search_circuits export_circuit validate_circuit replay_circuit
""".split())
_DISTRIBUTED = _EXPERIMENT | set("""
fleet.discover fleet.status fleet.probe fleet.deploy fleet.stop fleet.recover fleet.trace
fleet.infer placement.measure placement.publish experts.study engines.profiles
engines.benchmark engines.generate serving_inspect serving_generate host.status
gateway.status sites.list sites.history
""".split())
SCOPES = dict(zip(ROLES[1:], (_OBSERVE, _ANALYZE, _RESEARCH, _EXPERIMENT, _DISTRIBUTED)))

# Each alternative is one complete substitution. No cartesian product and no
# endpoint, model, file, service, credential or output path substitutions.
VARIATIONS = {
    "infer": ("ids", "prompt", "temperature", "max_new_tokens", "sample", "top_k", "top_p", "seed"),
    "debug": ("ids", "prompt", "breakpoints"),
    "jepa_analyze": ("masked", "anchor", "clusters"),
    "jepa_train": ("steps", "seed", "lr"),
    "train": ("steps", "seed", "lr"),
    "tensor_slice": ("offset", "limit", "slice"),
    "cloud": ("method", "seed", "clusters", "normalization", "annotations", "labels", "depths"),
    "figure_from_result": ("method", "seed", "clusters", "normalization", "annotations", "labels"),
    "fleet.infer": ("ids", "count"),
    "fleet.trace": ("ids", "steps"),
    "framework_generate": ("prompt", "max_new_tokens", "seed"),
}


def validate_choices(op, choices):
    if choices is None:
        return []
    if not isinstance(choices, list) or len(choices) > 100:
        raise ValueError("Choose at most 100 explicit variations")
    raw = canonical(choices)
    guard(len(raw), 128 << 10)
    allowed = set(VARIATIONS.get(op, ()))
    for change in choices:
        if not isinstance(change, dict) or not change or not change.keys() <= allowed:
            raise ValueError("Unsupported variation. Allowed keys are " + ", ".join(sorted(allowed)))
    return json.loads(raw)


def download_cost(params, memory):
    from . import library
    if params.keys() != {"plan"}:
        raise ValueError("A reviewed library plan is required")
    plan = library._read_plan(library._root(), params["plan"], SimpleNamespace(memory=memory))
    total = sum(row["bytes"] for row in plan["files"])
    if type(total) is not int or total < 0 or total != plan["bytes"]:
        raise ValueError("Inconsistent download size")
    return total


OUTPUTS = {"jepa_analyze":["grid","final_rank","mean_error","temporal"],"jepa_view":["mode","layer","frame"],
                    "jepa_trend":["rows"],"observatory":["runs","delta"],
                    "lab_view":["view"],"studio_view":["view"],"studio_inputs":["family","images","checkpoint"],
                    "cloud":["count","dimensions","preservation"],"hypothesis_search":["candidates","supported"],
                    "attribution":["baseline","nodes","edges"],"device_trace":["backend","events"],
                    "jepa_train":["steps","history"],"video_study":["trajectory"],"action_world":["winner","cost","candidates"],
                    "fleet.trace":["requests","tensor_bytes","events"]}
OUTPUTS.update({
    "infer": ["steps", "generated", "stop_reason"],
    "import_model": ["revision", "capabilities", "tensors", "diagnostics"],
    "hub.search": ["models", "limit"], "hub.files": ["files", "revision"],
    "library_plan": ["plan", "repo", "revision", "files", "bytes", "access"],
    "library_inventory": ["models", "truncated"], "library_download": ["model", "revision"],
    "project_history": ["runs", "total"], "placement.solve": ["value"],
    "figure_from_result": ["method", "layers", "provenance", "annotations"],
    "split_model": ["plan", "candidates", "manifest", "comparison"],
})
