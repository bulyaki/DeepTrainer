# DT-03 · Shared model library

A researcher should find a model and know what can be done with it before committing disk space.

## Software requirements

**DT-03-R1** Search Hugging Face by name, task, author, architecture, format, parameters and license. Distinguish unknown metadata from missing support. Show file size, revision, access conditions, local memory and distributed eligibility.

**DT-03-R2** Offer a user-selected Documents/DeepTrainer/models root or external drive, reveal in Finder or Explorer, and persist authorized access after restart. Preserve the existing override and libraries. Never silently change the download target after access is lost.

**DT-03-R3** Plan, verify, resume and cancel a revision-pinned transfer. Check companion files, shards, hashes, disk limits and path traversal. Treat files as data only. Carry the verified revision into inspection, supported inference and distribution.

## Implementation order

1. Connect the browser directly to library planning and the existing transfer review. Surface compatibility and clear next actions.

2. Persist the chosen folder with platform permissions, including security-scoped bookmarks on macOS. Share the resolved directory with workers. Keep tokens out of project records.

3. Reuse existing library operations across desktop and MCP. Test a small fixture with an interrupted transfer, missing permission, unsupported architecture and user-selected root.

## Implementation details

**Lookup.** Have `hub.py` return the architecture, revision, access class and an explicit unknown state when the Hub omits a count. Compute the FP32 weight estimate as four bytes per parameter. Pass the same filters through `hub_ui.py` and `research_controls.py`. A format or tag match never enables a decoder.

**Lifetime and integrity.** Resolve the root through `library_preferences.py` in the application and again in the worker. Store a scoped bookmark outside project records on macOS. Surface a missing drive or expired grant instead of choosing another location. Use the reviewed plan digest to name a partial transfer. Hold the per-plan lock until every declared file passes length, hash and shard validation. Rename only the completed snapshot. Carry the verified entry and revision through `models.py`.

**Verification.** Use `tests/test_library.py` and the Hub transaction in `tests/test_research_mcp.py`. Exercise a fresh worker process, changed tensor bytes, interrupted transfer, cache reuse and a library switch with the original revision still present.

## Acceptance

- Confirm a verified snapshot can be reopened without a second download. Check the previous library is unchanged when switching locations.

- Validate that selecting a model never executes repository code and no unrestricted file access is granted by a remote request.
