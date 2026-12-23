# Model Lab

Choose **Research → Model Lab** or press **Ctrl+Shift+L**. The operation selector is at the top left. Select **Run** to start a new job. The progress bar follows the current job and **Cancel** stops the selected attempt. Pick a completed run at the top to reopen it without repeating a download or sending another request. **Run folder** opens the recorded settings, result and generated artifacts. Keep project folders private. Local job records can include prompts, paths, samples and outputs.

## Find, review and acquire a model

1. Select **Hugging Face**. Try a task such as `text-generation`, a range such as `500M` to `2B`, and a library or format. Select **List files** and choose a checkpoint, shard index, GGUF or ONNX file. **Plan download** fills in the exact repository, commit and entry.
2. Run the plan and check its files, license, size and hashes. If access is restricted, obtain access from the publisher, set `DEEPTRAINER_HF_TOKEN` or `HF_TOKEN` in the local launch environment and enable **Authenticated**. This affects explicitly authenticated Hub requests. Never enter tokens into the project, an MCP request or the search box.
3. Select **Review transfer** and then **Run** to download the snapshot. DeepTrainer verifies Git blob identities or LFS SHA-256 digests before publishing. Use the same plan ID to resume interrupted transfers. If a large checkpoint exceeds the project disk limit, review **Project → Budgets** and available storage before retrying.
4. Choose **View architecture** or **Import checkpoint** for a compatible file. For a complete Diffusers pipeline, select `model_index.json` as the plan entry, then **Prepare image generation** for the downloaded directory. For ONNX choose **Inspect ONNX inputs** first. A valid download establishes file integrity. It cannot establish model quality or execution support.

**Local model library** enumerates the managed cache. Enable **Verify** to reread managed files or specify a separate folder to discover local models. Set `DEEPTRAINER_LIBRARY` to an absolute path before launch to choose a different library root. Defaults are `~/Library/Application Support/DeepTrainer/Library` and `%LOCALAPPDATA%\DeepTrainer\Library`.

**Search other repositories** covers ModelScope and Civitai. Select a row, choose **Inspect selected files** and run the request. These providers supply discovery and metadata. Download plans currently use Hugging Face. A missing count or hash is unknown. ModelScope can return mutable branch names. Civitai uses version IDs, tag filters and approximate file sizes. Provider access depends on region and account permissions.

## Read the architecture

Choose **3D architecture**. Start with an individual SafeTensors file or shard index, a model folder, GGUF, ONNX or exported PyTorch `.pt2` graph. Leave the model blank for TINY. With the field blank, **fx** and **export** trace the built-in decoder. For external PyTorch models export the graph in a trusted environment first. DeepTrainer reads the serialized graph description without loading a Python checkpoint.

Drag to orbit, use the wheel to zoom, select a block or table row and double-click a group row to open its children. **Up** restores the parent. Search scans the full hierarchy. Results show up to 64 nodes per page. The table supplies exact values even when a label is hidden. Storage and element overlays describe the checkpoint. For a measurement overlay, use a mapping such as `{"group:blocks.0": 1.75}` with unit `ms` and select **Measured**. Unmeasured nodes remain missing.

A Wan diffusion checkpoint can expose blocks, cross-attention, self-attention and feed-forward weights through their names. A hierarchy alone does not establish execution order. Check the topology, diagnostics and provenance before interpreting links. **Compare architectures** reports added, removed and changed node IDs, including changed shapes and supplied measurements.

## Run a framework

**Framework availability** lists detected versions, providers, devices and supported classes. ONNX Runtime and the native research decoder are available in desktop builds. The heavier adapters can run in a separate, trusted 64-bit Python 3.12 environment matching the platform. Use [the pinned research dependencies](requirements-research.txt) to prepare that environment. For example, with a dedicated environment active, run `python -m pip install -r requirements-research.txt`. Choose **Research → Research environment** and select its interpreter, then restart the application. Alternatively set `DEEPTRAINER_RESEARCH_PYTHON` to its absolute executable path before starting DeepTrainer. An explicit environment variable takes priority. Only the operator chooses the executable.

| Tool | Inputs and interpretation |
|---|---|
| Generate text | Local Transformers folder with SafeTensors, tokenizer and configuration. Supports GPT-NeoX, GPT-2, Llama, Mistral, Qwen2/3, Gemma/Gemma2 and Phi-3 profiles. Inspect generated IDs and text. |
| Generate image | Local Stable Diffusion or Stable Diffusion XL pipeline, prompt, seed, dimensions and steps. Check the PNG, digest and reported safety checker status. |
| ONNX Runtime | Inspect input names, dimensions and types first. Supply named arrays, select a provider and clear **Inspect only** to execute a supported, bounded numeric graph. Unsupported operators or external tensor data can preclude execution. |
| ComfyUI workflow | Load JSON in API format. Review all node classes and values before submitting it to a trusted server. Results show queue history, prompt ID and remote output references. A server with custom nodes can have substantial privileges. |

No adapter downloads repository scripts to execute a model. Runtime support depends on architecture, configuration, device and budget. A failed adapter reports its own error. The availability probe uses the selected research interpreter when configured. The ONNX operation uses DeepTrainer's installed runtime.

## Measure a feature

Start **Feature interventions** with the default TINY input pair. Choose the native engine, TransformerLens or NNsight. The engines observe the same DeepTrainer decoder at the chosen block output or hidden MLP activation. They use TINY or a supported Pythia checkpoint. Select zero-based token IDs, layer, position, target and foil. A negative position counts back from the end.

Features are ranked by the absolute change between the two activations unless you provide explicit coordinates. The score is the final target logit minus the foil logit. The signed bars measure the change after replacing one corrupt coordinate with its clean value. Ablation measures the effect of zeroing that coordinate in the clean run. Inspect the identity and replay errors alongside recovery. Recovery is undefined at a zero clean-to-corrupt gap. Repeat across input pairs before drawing conclusions about selectivity.

## Choose a distribution strategy

Open **Functional partitioning** for TINY or Pythia. Choose two to eight computers, subject to the number of layers, heads and sample prompts available. Provide disjoint calibration and validation prompts, or use the built-in examples. Each set needs at least one prompt per computer and at most 24, with at most 64 tokens per prompt. Use JSON arrays of strings for text models or arrays of token ID sequences. Capacities are FP32 weight bytes in host order, excluding working memory. Enter overlap percentages and the maximum tolerated total variation. Set prefill tokens, link throughput in Mbit/s and latency in milliseconds to estimate communication.

Read the columns together. Low residual coupling suggests fewer shared demands. Maximum total variation measures the largest observed change to the next-token distribution. A matching top token alone can conceal a large change. The frontier marks trade-offs across the reported objectives. A route must cover the held-out sample and meet capacity, agreement and drift tests. **Export** writes a qualifying compact model and rechecks it. The study can decline to export and recommend a pipeline, or abstain entirely. The split study measures local predictions. Estimated link traffic excludes controller overhead.

Use **Split planner** and **Network → Network inference** to place, pair, deploy and measure actual DeepTrainer stages. **Connected services** lists locally configured integrations without making requests. **Service inventory** reads available models and provider-specific metrics or placement. **Remote generation** sends an explicit prompt and returns response text, timing and reported usage. These adapters query existing servers. They do not provision a third-party cluster.

| Service | Root setting |
|---|---|
| ComfyUI | `DEEPTRAINER_COMFYUI_URL` |
| vLLM | `DEEPTRAINER_VLLM_URL` |
| SGLang | `DEEPTRAINER_SGLANG_URL` |
| exo | `DEEPTRAINER_EXO_URL` |
| GPUStack | `DEEPTRAINER_GPUSTACK_URL` |

Use an HTTPS root without a path, query or embedded credentials. For an unauthenticated local service an HTTP loopback root such as `http://127.0.0.1:8188` is supported. Optional per-server tokens use the same name ending in `_TOKEN` instead of `_URL`. A missing metrics endpoint is reported separately from an empty model inventory. Cancelling a client request cannot guarantee that a remote engine has stopped. DeepTrainer never sends an indiscriminate ComfyUI interrupt.

## Compare and share experiments

Use **Compare experiments** to select completed runs. Inspect values and units against the baseline, missing entries and incompatible units. To repeat an experiment locally, reopen its settings, review the inputs and run again. **Export study and notebook** creates a checksum manifest, selected metrics and controls, Jupyter notebook and OpenTelemetry data in the run's bundle directory. **Verify bundle** checks the saved files and distinguishes project changes from bundle corruption. The notebook reanalyzes exported results. It does not fetch the model or re-execute the original jobs.

**Track experiments** defaults to offline operation. MLflow writes a local store, Weights & Biases creates an offline run, and OTLP prepares a trace payload. For deliberate publication, configure the appropriate endpoint before launch, enter that exact address as the destination and enable **Online**. The settings are `DEEPTRAINER_MLFLOW_TRACKING_URI`, `DEEPTRAINER_WANDB_BASE_URL` and `DEEPTRAINER_OTLP_ENDPOINT`. Give OTLP the full HTTP trace receiver path. Keep provider credentials in the operator environment. Exported controls and metrics are restricted. Review the bundle and destination before sharing.

## MCP

| Workflow | Catalog actions |
|---|---|
| Discover | `hub.search`, `hub.files`, `repository_search`, `repository_files` |
| Acquire and verify | `library_plan`, `library_download`, `library_inventory` |
| Inspect | `graph_inspect`, `graph_compare`, `lab_view` |
| Execute | `framework_capabilities`, `framework_generate`, `framework_diffuse`, `framework_onnx`, `comfy_run` |
| Intervene and split | `feature_study`, `separation_study` |
| Query inference servers | `serving_profiles`, `serving_inventory`, `serving_generate` |
| Compare, export and track | `study_compare`, `study_export`, `study_verify`, `study_track` |

Use [Research access](Research.md) to start a local session. The catalog lists examples for every Model Lab operation. Operator approval covers exact inputs and named output fields. A separate `lab_view` grant controls figure disclosure. For example, approve `graph_inspect` on TINY and submit it, then bind its returned job ID to a plan with the following parameters and the `view` and `png` fields.

```json
{
  "job": "$job",
  "capture": true,
  "settings": {
    "group": "group:blocks",
    "metric": "parameters",
    "selected": "group:blocks.0",
    "camera": {"yaw": -30, "pitch": 24, "zoom": 1.5}
  }
}
```

The view is rendered from the verified job. The response includes visible nodes, aggregated edges and camera state. Use multiples of 64 for the page offset, or use a full-model query with no group. Other instruments accept a zero-based `tab`. A screenshot can disclose any visible content in that tab, including paths, prompts or images. Approve it only for the intended result. Agents can page long arrays or PNG strings with `read`. A job outside the session needs a separate approved `examine` action.
