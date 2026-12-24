# DT-07 · Interactive research figures and data mining

Generate evidence-backed graphs from completed experiments, including comparisons and model representations.

## Software requirements

**DT-07-R1** Render selectable, labeled, annotated figures on the desktop and return structured data plus image captures to authorized clients. Preserve provenance and allow reopening or revising a figure.

**DT-07-R2** Cover attention, activations, embeddings, layer and checkpoint comparisons, information flow, clusters, training curves, JEPA trends and distributed timelines. Support 3D projection, color grouping, layer progression and selected points.

**DT-07-R3** Use numerical methods appropriate to data, including PCA, clustering, mutual information, t-SNE and UMAP. Record algorithm, normalization, seed, labels and limitations. Never present one algorithm as another.

## Implementation order

1. Reuse existing research views and result schemas. Implement a bounded declarative figure operation with finite data checks and explicit parameters. No arbitrary scripts or paths.

2. Expose creation and update through desktop and MCP, with graph controls and image export. Check data permissions before reading another job.

3. Test deterministic projections, unsupported methods, degenerate inputs, selection and annotations. Verify image capture and displayed data against the source.

## Implementation details

**Extraction.** In `figures.py`, select one authorized field and a bounded path. Permit one wildcard over a list of records. Resolve a series to index and value pairs or retain a numeric matrix. Attach job ID, field, path and result checksum. Revalidate the link against the project record before enqueueing. A changed matrix becomes a new input in the editor.

**Analysis and display.** Extend `cloud.py` and `cloud_ui.py` with normalized input vectors, exact seeded t-SNE, deterministic k-means, group association in nats and labeled annotations. Keep original vectors separate from projected coordinates. Compute neighbor recall per depth. Reuse the specialized attention, intervention, JEPA, training and network timeline views through `studio_view` and `jepa_view`. Preserve selections and camera settings in the returned view.

**Verification.** Use `tests/test_cloud.py` for deterministic coordinates, cluster agreement, constant rows and invalid point IDs. In `tests/test_research_mcp.py`, compare saved vectors with inference logits and decode the returned PNG after selecting a point. Reject a hidden field before creating a derived job.

## Acceptance

- Use a known dataset and compare returned data and a rendered image. Verify malformed jobs cannot read hidden fields.

- Recreate a figure from a saved experiment and report its source and method.
