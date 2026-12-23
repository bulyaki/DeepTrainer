# Analysis plugins

An analysis plugin is a JSON recipe for measuring a series of numbers. Examples include activation strengths across layers, validation loss over time and inference latency across trials. All computation happens in the local project worker. The recipe cannot import code, open files, fetch data or call another operation.

## Try a change detector

1. Choose **View → Workbench**. In **Run configuration**, select **Analysis plugins** and **Plugins.validate**. Run the supplied manifest. It needs at least two measurements.
2. Select **Plugins.run**. Its built-in settings match [activation-change.json](examples/activation-change.json). Click **Run**, then inspect the result in **Run history**.
3. The sample readings are 3, 7, 7, 4 and 6. Consecutive changes are 4, 0, −3 and 2. Taking absolute values gives 4, 0, 3 and 2. The largest change is 4 and the average change is 2.25.
4. Replace the five readings with your own ordered measurements. To keep direction, remove `"abs"` from the steps. Share just the manifest when readings are confidential. The project retains the full input, result and identifiers for each successful run.

## Version 1 contract

Use `{"manifest": …}` to validate the recipe and `{"manifest": …, "values": […]}` to run it. Both operations reject unknown fields. A manifest has exactly four fields.

| Field | Accepted value |
|---|---|
| `schema` | The literal string `DEEPTRAINER.analysis/1` |
| `id` | A lower-case ASCII letter followed by up to 63 lower-case letters, digits, underscores or hyphens |
| `steps` | Zero to eight transform names in execution order |
| `metrics` | One to eight distinct metric names applied to the final series |

Each `delta` takes the next value minus the current value, shortening the series by one. `abs` takes magnitudes. `square` squares each measurement. `center` subtracts the mean. `zscore` divides centered values by the population standard deviation and returns zeros for constant input. Steps can repeat.

Metrics are `min`, `max`, `sum`, `mean`, `median`, `std` (population), `rms` (root mean square) and `peak_abs` (largest magnitude). Input must be a flat list of up to 4,096 finite JSON numbers and contain at least one more reading than the number of delta steps. Every input and intermediate value must have magnitude at most 10³⁰. Analysis uses double precision. Project resource limits also apply.

A successful run returns schema `DEEPTRAINER.analysis-result/1`, plugin ID, manifest and input digests, final count, transformed series and metric values. The digests identify the original JSON inputs using DeepTrainer's canonical representation. Unknown versions and unsupported transforms fail explicitly. Incompatible changes require a new schema version.

## Python SDK

Run this script from the repository root using the DeepTrainer environment and a new or empty project directory. A main guard allows the worker to start on both macOS and Windows.

```python
import json
from pathlib import Path
from deeptrainer.sdk import Client
from deeptrainer.workspace import Project

if __name__ == "__main__":
    sample = json.loads(Path("examples/activation-change.json").read_text())
    with Client(Project.create(Path.home() / "DeepTrainer-change-demo", "Change demo")) as client:
        print(client.run("plugins.validate", {"manifest": sample["manifest"]}))
        print(client.run("plugins.run", sample)["metrics"])
```

## Research MCP

Choose **Research → MCP access** and start a session. Use `catalog` with operation `plugins.validate` or `plugins.run` to get a complete example. Call `propose` with that operation, its example as `params` and `["metrics"]` as `fields` for the run. For validation, request `["minimum_values", "maximum_values"]`. After the operator approves the exact request, use `submit` with the approved plan, poll `status` by job and use `read` for each approved field. Grant `series` only when the caller may see individual transformed measurements. The separate restricted SDK stdio bridge keeps its existing operation list.
