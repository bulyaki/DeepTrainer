# Visual research in DeepTrainer

Open **Research** to choose an instrument. **Run study** starts an experiment and records the inputs, progress and result in the project. Each instrument has a local example. **Use active model** selects the current decoder where supported. **Example** resets the inputs. A blank decoder path means TINY. A blank JEPA path selects demonstration weights.

While a study is running, follow it in **Run Observatory** or cancel it in its own window. A figure with a run ID continues to identify the last successful result while you edit the inputs. Double-click the completed row in **Workbench** to reopen its saved figure. **Save figure** writes a PNG and **Export data** writes JSON. These files can contain image previews, token information, generated IDs and representations. Treat them as research data.

## Which question do you want to answer?

| Question | Research instrument | MCP operation |
|---|---|---|
| Which inputs does the model represent similarly? | Embedding cloud | `cloud` |
| Which component actually changes the prediction? | Causal attribution | `attribution` |
| Does that effect recur on other inputs? | Hypothesis search | `hypothesis_search` |
| Where does compute or communication time go? | Device timeline | `device_trace`, `fleet.trace` |
| What did training change? | I-JEPA training | `jepa_train` |
| Where did the tracker lose the object? | Video tracking | `video_study` |
| Which action sequence best predicts a goal representation? | Action planning | `action_world` |

## Start from language

1. Choose **Embedding cloud** and run the TINY example, or use a local Pythia checkpoint with its tokenizer and enter text. Compare the embedding stage and final layer with depths `[0,-1]`. Choose PCA or seeded UMAP, a distance metric and the neighborhood size. The matrix option accepts 4–1,024 equal-length numeric rows and optional labels and groups. For JEPA, choose a checkpoint and image or ordered frame files.
2. Drag to orbit, right-drag to pan, scroll to zoom, or use the arrows, Shift with arrows, plus, minus and Home. Click a point to inspect its **original-space** neighbors. Shift-drag a lasso and export the selection. Color by neighbor recall to see where projection dropped neighbors. An individual score of 0.75 at 12 neighbors means nine were retained. Axes are fitted independently at each depth.
3. Choose **Causal attribution** with the same decoder and a short input. Fix the target and foil token IDs. A value of −1 chooses the two highest logits when both are automatic. The prediction position defaults to the last token. The source position defaults to every token. Use `["L0H0","L1M"]` for layer 0 head 0 and the layer 1 MLP. An empty list tests all available components up to 64. Select a node to inspect its measured effects. The identity intervention leaves the activations intact.
4. Read a positive direct score as a decrease in the target-minus-foil margin when that component is zeroed. Dashed interaction edges measure joint loss minus the two individual losses, displayed in layer order. The pair budget prioritizes large individual effects. A missing edge may simply be untested. These interventions do not establish a physical wire or a complete causal circuit.
5. Use **Hypothesis search** to supply two disjoint arrays of token sequences or Pythia prompts. The automatic contrast is fixed on the first discovery example. Specify token IDs when testing a preselected hypothesis. The cost is discovery count × (candidates + 2) plus validation count × (shortlist + 2), up to 2,048 forward passes. Limit the candidate IDs or raise the budget for Pythia.
6. Inspect the frozen rank and directions, control error, validation interval and every trial. The directional sign test enumerates signs up to 15 validation examples and uses 8,192 seeded draws above that. The displayed interval uses 2,000 bootstrap samples. Adjusted p-values apply Bonferroni across the shortlist. Reusing validation examples after examining results introduces selection bias. Similar prompt templates can produce correlated evidence even with distinct token IDs.

## Start from images or video

**Video tracking** accepts a local file with a supported video stream. For file decoding, make FFmpeg 7+ with fd support and ffprobe available together on PATH or set `DEEPTRAINER_FFMPEG_DIR` to the absolute binary folder before launch. This dependency is external. Blank video uses the built-in motion example. Set the starting frame, stride and an even count between 2 and 16. Drag a rectangle on the reference frame and run again. Compare confidence, frame change, motion and gaps. RGB template matching can lose track under occlusion or confuse similar regions.

Select an even number of frames, choose **Open in JEPA Lab**, pick a V-JEPA 2 checkpoint, then **Analyze**. Start with four frames. The lab checks saved frame hashes and enforces the patch budget. Compare a withheld patch with a withheld final tubelet. The lab predicts representations, so a small error does not guarantee a faithful image. The [JEPA guide](Research.md) covers masking, rollout, CKA and comparisons.

**I-JEPA training** uses a masked image context, a detached moving-average teacher and a positional cross-attention predictor with a smooth L1 objective. Enter separate training and validation image sets, or leave both empty to run the geometric example. Use a local I-JEPA folder for adaptation. Choose up to four final blocks, masking ratio, optimizer, learning rate, teacher decay and a seed. A CPU run is capped at 256 updates. Time is checked between steps. Checkpoint and final model writes require additional time and disk space.

Compare validation loss against patch diversity. Falling loss accompanied by collapsing diversity warrants investigation. Select a saved step and choose **Resume** to prepare the next run with a higher cumulative limit. Keep the source weights, image sets and optimizer settings unchanged. The training state includes teacher parameters and optimizer history. **Open in JEPA Lab** opens the final exported encoder and predictor for a separate masked prediction study. Training currently covers image JEPA. The video and action-conditioned paths use inference.

**Action planning** fits a small predictor on dot transitions for the offline example. For learned visual dynamics use the [V-JEPA 2-AC checkpoint](https://dl.fbaipublicfiles.com/vjepa2/vjepa2-ac-vitg.pt) from the [reference project](https://github.com/facebookresearch/vjepa2). Prepare the fixed checkpoint once in a source environment with the project dependencies. Choose a new output directory.

```sh
python scripts/prepare_ac.py /path/to/vjepa2-ac-vitg.pt /path/to/prepared-ac
```

The converter checks the pinned SHA-256 and layout before publishing SafeTensors. The desktop loads only the prepared directory. Supply one observation and one goal image. Use the seven-element state and action vectors in the order x, y, z, roll, pitch, yaw and gripper. Translation is in metres, angles in radians, and gripper closedness ranges from zero to one. Actions describe increments. Each candidate is an array of one to four steps. The outer array lists candidates. Start with one step and zero random samples.

```json
[[[0.04,0,0,0,0,0,0]], [[-0.04,0,0,0,0,0,0]]]
```

The model uses a repeated still for each input tubelet. The predictor receives history, pose and actions. The goal only enters scoring. Compare the terminal mean absolute latent error, the stationary control **and the initial error**. The optional seeded search samples action sequences directly, with at most 24 total rollout steps for V-JEPA 2-AC. Poses are kinematic estimates. The tool provides no robot control.

## Follow a request across machines

Choose **Device timeline**. The CPU and CUDA sources profile actual forwards. CUDA requires compatible hardware, drivers and kernel timing support. **chrome** imports local Chrome trace event JSON. Durations are displayed in milliseconds. Covered time counts overlapping intervals once. Summed duration can exceed elapsed time. A CPU trace cannot establish that a GPU was idle.

Choose **pipeline** to exercise two local TLS clients. For separate computers use **Network → Network inference**, select the approved manifest and paired clients in stage order, deploy the matching stages, then choose **Trace**. Select an event, filter the table, play slowly or drag the cursor. Stage bars include relay and serialization. Compute is a remote duration on a single controller timeline. Timed edges interpolate between observed boundaries. Byte counts exclude headers and token IDs. Paired captures are session-local. Choose **Export data**, then use the **recording** source and that JSON file to save a replay in the project. Unload temporary deployments when finished.

## Drive the same work through MCP

Start a scoped session with **Research → MCP access** as described in the [access guide](Research.md#drive-the-open-project-through-mcp). Use `catalog` with an operation name to get its example. The `studio_view` entry includes per-instrument control examples. For instance, propose a worker study using the following tool arguments.

```json
{"operation":"hypothesis_search","params":{"components":["L0H0","L0M","L1M"],"top":2,"budget":100,"seed":42},"fields":["shortlist","candidates","identity_error","evaluations","discovery_id"]}
```

After operator approval call `submit` with the approved plan, poll `status` with the returned job ID and call `read` for a permitted field. Request a separate figure grant.

```json
{"operation":"studio_view","params":{"job":"$job","settings":{"rank":1,"tab":"trials"},"capture":true},"fields":["view","png"]}
```

Submit that plan with the original job ID in `job`. Read `view` and, if authorized, concatenate pages of the new job’s `png` field before base64 decoding. A figure can reveal input data independently of a numerical grant. Use a specific job ID for narrow disclosure. A dynamic binding can address authorized worker jobs in that session and, for the timeline, an approved `fleet.trace` result.

Use `studio_inputs` with a completed video job and `selected` sample indices, or with a training job, to resolve the paths for `jepa_analyze`. For continuation, a training job plus `step` returns the resume parameters. The operator must explicitly permit those fields and any subsequent execution. For remote traces the operator supplies credentials locally and approves the deployment digest and endpoints. Credential entry, granting access and revocation stay with the operator.
