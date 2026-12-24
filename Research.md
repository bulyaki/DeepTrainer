# Research with DeepTrainer

See the [Model Lab guide](Universal.md#mcp) for the additional research operations and scoped 3D figure captures.

## See what a vision model predicts

Choose **Research → JEPA Lab**, leave the checkpoint and inputs empty, select V-JEPA 2 and click **Analyze**. This first run uses deterministic untrained weights and a moving shape. It exercises the architecture and masking. Research on learned features requires a trained checkpoint.

For an existing checkpoint, use **Import model** to select `model.safetensors` or `model.safetensors.index.json`. DeepTrainer recognizes a JEPA configuration alongside the file and opens the lab. You can also use **Project → Import model folder** or select the family and checkpoint directory from the lab. Keep config.json, all referenced shards and the I-JEPA image processor configuration alongside the weights. DeepTrainer loads local weights in the CPU worker. It does not download repository code or execute model scripts.

| Supported input | What to try |
|---|---|
| [I-JEPA ViT-H/14](https://huggingface.co/facebook/ijepa_vith14_1k) | Choose one image. Change the anchor and compare attention with similarity. Hide a region and measure the effect on patches still visible. This checkpoint supplies an encoder only. |
| [V-JEPA 2 ViT-L](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256) | Choose an ordered sequence of frames. Hide the last tubelet and inspect how the predictor represents its location and content. The target for scoring is the corresponding feature vector from a separate full-view pass. |

The picker sorts filenames numerically. PNG and JPEG are convenient. Supply 2–16 frames for standard two-frame tubelets. A tubelet is a group of consecutive frames encoded into one spatial grid. Its preview shows the first frame of the group. The 1,024-patch ceiling permits up to eight frames at 256 × 256 with 16-pixel patches. The project memory budget may impose a lower limit. Use **Research → Video tracking** to decode a local clip, select frames and open them in the lab. Images are center-cropped to a square, scaled and normalized. The selected encoder determines the crop resolution. The numerical reference compares identical input tensors, independently of camera and video preprocessing.

### A controlled experiment

1. Analyze the full example with the automatic central target block. The worker also runs the visible context alone, removing targets before encoder attention. Gold marks the target area. The two passes use the same weights.
2. Select a source patch as the next anchor. Use the overlay to edit a target mask. Choose **Analyze** again to measure the new selection. Changing a layer or the displayed metric only changes the view. Layer zero shows the patch embedding. Its attention and rollout maps use identity and its change score is zero.
3. Compare **Direct attention**, **Attention rollout** and **Mask effect**. The last view measures how withholding patches changed each remaining patch. A large attention weight alone cannot establish causation. The target itself has no remaining representation to compare in this view.
4. Scrub depth and time. Use **PCA colors** and **Patch groups** to find candidate regions. Colors and group numbers are fitted independently at each depth. Check the numeric values before drawing conclusions from a color change.
5. For video, inspect **Prediction error** on the masked locations. It is cosine distance between the predicted latent vector and its full-context target. Lower values mean closer vectors. This score cannot certify pixel fidelity or real-world forecasting accuracy. Withholding a spatial block while leaving other patches in the same tubelet visible is a different experiment from hiding the entire final tubelet.
6. Select **Compare checkpoints**. Check two or more rows to compare the same normalized geometry and RGB input across runs. Verify revision, mask and anchor. Changing both checkpoint and mask confounds their effects. The first checked row is the comparison baseline. The display follows completion history. Establish the training step independently from checkpoint provenance.
7. Use **View values**, **Save figure**, **Export JSON** or the comparison CSV for downstream analysis. Saved JSON includes input previews and derived measurements. Keep project folders and exports private. Double-click a completed analysis in Workbench to reopen the saved measurement without another forward pass.

### Research methods and limits

| Method | Interpretation |
|---|---|
| [I-JEPA](https://arxiv.org/abs/2301.08243) and [V-JEPA 2](https://arxiv.org/abs/2506.09985) | Image and video representations, visible-only interventions and the video predictor. See [training and action planning](Studio.md#start-from-images-or-video) for the separate adaptation and simulation workflows. |
| [Attention rollout](https://aclanthology.org/2020.acl-main.385/) | Average heads, add identity for residual connections, normalize each row and propagate the anchor through earlier layers. This summarizes paths through attention. |
| [Centered kernel alignment](https://proceedings.mlr.press/v97/kornblith19a.html) | Centered linear CKA compares the geometry of patch representations at two depths. Look for blocks of similar layers, then test them with interventions. Degenerate representations have no informative alignment. |
| PCA, effective rank and deterministic k-means | The first three components become RGB. Effective rank is the exponential of the entropy of normalized singular values of centered features. It measures diversity of directions. Clusters group similar activations. |
| Layer and temporal change | Cosine distance to the previous depth, or change at aligned patch positions between consecutive tubelets. Temporal change includes camera and object motion and does not track object identity. |

### Follow execution

Open **Research → Run Observatory** before starting work. The timeline separates queued, running and paused time and links retries to earlier attempts. Watch sampled worker CPU and memory, job progress and any available ETA. A reset or insufficient samples can make an estimate unavailable. Filter by operation and state, select a run, pin another as a baseline and choose a metric. Compare training and held-out curves, latency, JEPA rank, CKA, representation changes or prediction error where available. Inspect a run, cancel active work, or export a chart or CSV.

The job journal persists. Live resource samples are collected only while the window is open. Earlier large runs created before compact summaries were added can lack depth curves here. Their complete measurements remain in JEPA Lab. Use [Device timeline](Studio.md#follow-a-request-across-machines) for GPU kernel timing or distributed stage replay.

## Search Hugging Face through MCP

The desktop catalog includes two metadata operations that make outbound requests to huggingface.co. Each request needs exact local approval. The session starts offline until a request is submitted.

1. Propose `hub.search` with `{"query":"Qwen","task":"text-generation","format":"safetensors","minimum":"6B","maximum":"9B","sort":"downloads","limit":25}` and request the `models` field. Optional filters include `author`, `library`, `tag`, `license` and `ungated`. The limit is 1–50. The default is 25. Use `catalog` for the template.
2. After approval, submit the plan, poll status and read the permitted results. Each row includes a repository ID and exact commit. Missing counts are null. Counts reflect the Hub's tensor metadata, which can differ from the number of active parameters.
3. Propose `hub.files` with the selected `repo` and `revision` strings and request `files` and `total`. Results include the first 1,000 paths at most, byte sizes and available SHA-256 values. Use the normal read offset and limit to page through the result. Links lead to pinned file pages. Neither action accepts a custom host, a token or a local destination.

4. To review acquisition, propose `library_plan` with the exact `repo`, `revision`, `entry` and `authenticated` flag. Request `plan`, `files`, `license`, `bytes` and `gated`. The plan ID identifies a reviewed manifest. It does not authorize transfer.
5. After reviewing the dependencies, propose `library_download` with only the returned `plan` ID. Request `verified`, `cached`, `revision` and, if authorized, `model` or `path`. An additional action is required to import, inspect or run it. A local path can disclose the account or directory layout.

## Drive the open project through MCP

**Research → MCP access** exposes a [Streamable HTTP](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports) endpoint on a random loopback port. This is separate from the OpenAI-compatible inference API and the original restricted SDK stdio bridge. Access starts off. No new Python installation or MCP server process is needed for the desktop endpoint.

1. Open a writable project and wait for the worker. Choose a session length and **Start session**. Use **Copy MCP configuration** for clients that accept mcpServers with type http, or use the URL and an Authorization header with the bearer token. The configuration contains a secret. Use one trusted client per session, protect the clipboard and replace expired configuration on reconnect.
2. The client calls **catalog** with no arguments for names or with an operation for its template. Templates are examples. The client can **propose** a plan with operation, params and fields. A proposal alone has no execution authority. Keep endpoint tokens and private paths local by preparing the plan in DeepTrainer when needed.
3. In the panel, choose **Review request**, inspect every input and requested field, change the execution count or permissions, then approve. Selecting an output field authorizes its entire nested contents. A request for frames, a chart PNG, training data, text or weights may expose private data. Choose **Use selected result** to share specific fields of one completed job. Select **Use JEPA settings** to prepare an analysis without exposing the source paths.
4. The client calls **permissions** to see current plan IDs and remaining uses. If the operator changes settings or requested fields, the new plan ID is authoritative. Use **submit** with that plan. A view using the literal $job placeholder also needs an authorized worker job ID. A service operation runs separately from the project worker. Only one controller action runs at a time.
5. Call **status** until completion. **read** accepts job and field, with an optional nested path made of keys and zero-based indices. Strings and lists are paged. The default page length is 128 and maximum is 65,536. Concatenate the pages of a PNG field before decoding base64. Non-object service outputs use the field value. A response over 2 MiB needs a narrower selection.
6. **cancel** and **resume** require their own permissions. Resuming needs the current pause ID and a valid mode such as step, operation, block, head, token or resume. Stopping a session revokes access and closes its own listeners. Closing the panel alone leaves the active indicator on. Already dispatched work or remote deployments can continue. Unload remote stages explicitly.

With Exact approvals, the desktop exposes all registered project worker operations through this catalog, including model inspection, debugging, interventions, training, comparisons, circuits, experiments, reports and split planning. Additional operations cover camera and chart navigation, figure capture, local installation and rollback in direct builds, approved engines, discovery, deployment, timing, expert studies, hardware economics, sites, gateway and client lifecycle. Trust decisions, grants, credential entry, arbitrary filesystem access and desktop process administration stay with the operator. The catalog is the definitive list. There is no general-purpose shell or unrestricted UI automation tool.

### Grant an experiment with a fixed budget

**Exact approvals** offers the entire catalog available in the current edition. The other roles narrow the list before proposal or approval. Observer reviews existing results and figures. Analyst adds inspection and numerical work. Researcher adds local inference, studies and model acquisition. Experimenter adds training, interventions and split exports. Distributed researcher adds paired inference and deployment. No role grants permission by itself. Store editions exclude standalone installation and external Python environments.

Set **Submissions**, **Worker MiB**, **Download MiB** and session lifetime before starting. Zero worker memory means the project's existing limit. The worker budget governs checked allocations and job artifacts, and is not an operating-system limit on process RSS. Downloads start disabled. A reviewed download reserves its entire manifest size, including cached files, on each dispatch. Metadata queries need their own approval. A dispatched request spends one use even if subsequent execution fails. Reads and status checks do not consume submission slots.

For an example, start a Researcher session with four submissions and a 512 MiB worker limit. Paste this plan into the local editor and allow two uses.

~~~json
{
  "operation": "infer",
  "params": {"ids": [1, 3], "max_new_tokens": 5},
  "fields": ["steps", "generated"],
  "alternatives": [{"ids": [1, 7]}]
}
~~~

The client submits the base plan and then the same plan with `"variation":{"ids":[1,7]}`. Each alternative is one complete set of overrides. The client cannot combine them. Only the local operator may add alternatives. Review their contents since a connected client can see them in **permissions**. The operation catalog lists permitted variation keys, expected execution location and example output names. Some results depend on the backend and have no default disclosure fields.

For a plot of the second run, approve one use of the following plan. The client supplies the second run's job ID in **submit**. The wildcard takes one value from each record in a list.

~~~json
{
  "operation": "figure_from_result",
  "params": {
    "job": "$job", "field": "steps", "path": ["*", "logits"],
    "method": "pca", "clusters": 2,
    "annotations": [{"id": 1, "text": "Second prediction"}]
  },
  "fields": ["layers", "method", "provenance", "annotations"]
}
~~~

Only a granted field from a completed worker job can supply these rows. This example uses TINY, which records full logits at each prediction. For larger vocabularies choose an available numeric field. The saved cloud records the parent job, field, path and checksum. Inspect its coordinates and original vectors with **read**. The fourth submission can use this approved view with the figure job ID.

~~~json
{
  "operation": "studio_view",
  "params": {"job": "$job", "settings": {"color": "cluster", "select": [1], "rows": true}, "capture": true},
  "fields": ["view", "png"]
}
~~~

Use **audit** for paged session decisions and job handles. This history is in memory and retains the most recent 1,000 events. Project worker runs and their checked results remain available after revocation. Reopen a cloud from Workbench history or use **Research → Plot a saved result** to choose a different numeric series. The source data remain unchanged when you edit the projection. A scalar series is paired with its zero-based index.

**Embedding cloud** supports PCA, UMAP and exact t-SNE. Choose 4–512 rows for t-SNE or up to 1,024 for the other projections. Compare neighbor recall across methods and seeds before interpreting nearby points. Optional k-means uses input vectors after the chosen normalization. Mutual information in nats measures association between those clusters and supplied group labels. One group gives zero. Neither spatial separation nor association establishes a causal mechanism.

### Example tool arguments

With a trusted MCP client, call **propose** with these arguments.

```json
{
  "operation": "jepa_analyze",
  "params": {"family": "vjepa2", "masked": [70, 71], "anchor": 2, "clusters": 4},
  "fields": ["grid", "layers", "mean_error", "temporal", "final_rank"]
}
```

For a controlled sweep, approve two executions with **Vary mask, anchor and groups**. First call **submit** with the returned plan ID. For the second call provide the same plan ID and the following bounded change.

```json
{"plan":"APPROVED_ID","variation":{"masked":[70,71,72,73]}}
```

The session rejects changes to the checkpoint or input paths. Use **read** with these arguments to retrieve the first eight propagated weights from layer 2.

```json
{"job":"COMPLETED_ID","field":"layers","path":[2,"rollout"],"offset":0,"limit":8}
```

For a comparative chart or a new figure, request a separate **jepa_trend** plan with the two job IDs and the rows field, or **jepa_view** with a job, mode, layer, patch and capture set to true and the png field. The **observatory** action returns scoped numerical run records when the runs field is approved.
