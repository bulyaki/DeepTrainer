# DT-08 · Local inference and model distribution

Describe and execute only validated model and backend combinations. Preserve the existing teaching and Pythia paths.

## Software requirements

**DT-08-R1** Expose model-specific inspection, local execution and partition support independently. Extend data-only support for Llama, Qwen, Mistral, Gemma and mixture-of-experts models. Reject unsafe or incompatible configurations.

**DT-08-R2** Provide supported exact layer splits, placement using memory and link estimates, and local versus split output comparisons. Preserve specialized routing studies and distinguish them from exact inference.

**DT-08-R3** The store build uses bundled runtimes. Direct installations may use explicitly approved external engines. Record unsupported combinations and failures without substituting a backend.

## Implementation order

1. Inspect existing graph, placement and pipeline code. Define a vetted architecture dispatch and stage metadata including embeddings, attention and normalization conventions.

2. Implement a shared execution path for full and staged computation. Check dtype, shape, token bounds, grouped attention, rotary positions, tied embeddings and resource budgets.

3. Verify small deterministic configurations against independent references and multi-stage execution. Expose the same actions in the research catalog and desktop.

## Implementation details

**Import.** Derive expected tensor names and shapes from supported model configuration in `rotary.py`. Check attention dimensions, head grouping, expert count, tied embeddings, activation type and supported rotary settings. Reject incompatible variants without guessing an architecture. Expose independent run, partition and hook flags through `models.py`.

**Execution.** Use the same FP32 CPU implementation for an uninterrupted forward pass and each `pipeline.py` interval. The first stage embeds token IDs. Each intermediate stage receives the residual for the same tokens. The final stage normalizes and computes vocabulary logits. Include routing and attention workspace in the host reservation. Offer `compare_ids` when exporting a plan and record the largest absolute difference.

**Verification.** Use `tests/test_rotary.py` to compare five small configurations with independent reference implementations and three-stage execution. Exercise a paired TLS prediction and compare a real Pythia checkpoint using `tests/test_real.py` and `tests/test_pipeline.py`. Keep physical memory measurements separate from computed tensor sizes.

## Acceptance

- For each enabled architecture verify numerical agreement on known inputs and reject incompatible variants. Record where only inspection is supported.

- Compare estimated and observed resource usage for a real checkpoint when available.
