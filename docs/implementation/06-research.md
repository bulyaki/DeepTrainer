# DT-06 · Research access through MCP

A researcher must be able to run an experiment, inspect numerical evidence and recover a reproducible project through the same operations used by the desktop.

## Software requirements

**DT-06-R1** Expose the operation catalog, parameter examples, output fields, permitted variations, resource constraints and execution state across discovery, acquisition, inspection, inference, interventions, training, JEPA, distribution, figures and reporting.

**DT-06-R2** Keep exact approvals. Add observer, analyst, researcher, experimenter and distributed researcher sessions. The operator chooses allowed operations, fields, model and host scope, expiry, run count, memory, downloads and external effects. Reject unknown or widened requests before execution.

**DT-06-R3** Make bounded experimental variations possible without repeated prompts. Keep files, credentials and network administration outside unrestricted client control. Provide progress, pause where supported, cancellation, resume, paged results, provenance and audit. Preserve the private stdio bridge.

## Implementation order

1. Map the existing desktop worker registry, services and figure controls. Enforce common policy on both local and remote submissions. Default to exact approvals.

2. Extend the research session and panel with immutable authorizations and shared budgets. Record debits on accepted work, enforce expiry, project changes and revocation, and report remaining resources.

3. Exercise a real client transaction from discovery to result and figure. Verify forbidden operations, unrelated projects, over-budget submissions, cancellation, read scopes and replay.

## Implementation details

**Grant creation.** Filter the worker, desktop and service catalog through `research_policy.py`. Construct a per-project session with lifetime, submission, memory and download ceilings. Copy approved inputs into canonical form and seal the fixed controls, fields and alternative list. Present the budgets before starting the listener. Reject changes to the project or its resource settings during a grant.

**Execution.** In `research.py`, check the plan identity, source job and variation before reserving a use. Bind the exact approved host list, deployment digest and model inputs. Price a download using its checked manifest. Apply the memory ceiling when `workspace.py` queues the worker job. Retain native pause and cancel checks, per-field reads, bounded pages and revocation. Expose session decisions without recording bearer tokens or parameter values in the audit.

**Verification.** Follow the [four-submission example](../../Research.md#grant-an-experiment-with-a-fixed-budget). Exercise the authenticated HTTP path in `tests/test_research_mcp.py` and controller failures in `tests/test_research_controls.py`. Confirm that unauthorized paths, mixed alternatives, a second project and exhausted budgets cannot dispatch work.

## Acceptance

- A desktop run and an MCP run with matching parameters produce the same evidence. An autonomous sweep is constrained by the approved scope.

- A researcher can inspect jobs, stop a session, reopen recorded results and export a report without exposing private fields.
