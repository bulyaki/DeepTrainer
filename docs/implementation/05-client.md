# DT-05 · Headless Homebrew client

Run a resource-limited worker without installing desktop UI dependencies.

## Software requirements

**DT-05-R1** Provide a dedicated deeptrainer-client executable and Homebrew formula with pairing, status, unpair or reset and foreground service commands. Allow opt-in brew services operation. No automatic listener on install.

**DT-05-R2** Reuse the desktop transport and stage protocol. Retain explicit limits, local identity, private storage, authenticated upload, load, inference and unload. Never log secrets on normal service startup.

**DT-05-R3** Omit Qt, UI modules and optional research stacks where feasible. Declare the actual compute runtime. Refuse unconfigured network service exposure.

## Implementation order

1. Isolate command dispatch from the desktop import path. Store validated configuration under user application support with restrictive permissions.

2. Package the required native extension, Python modules and pinned dependencies in the existing tap. Provide an offline formula self-test.

3. Start an isolated worker and exercise a controller request. Verify start, status, stop, malformed settings and clean shutdown without Qt.

## Implementation details

**Runtime.** Create a CLI in `deeptrainer/client.py` with private state and an exclusive service lock. Validate memory and disk budgets, address and port before creating an identity. Separate identity creation from invitation display. Reuse the TLS stage host with external engines disabled. Reject a non-loopback configuration without explicit network consent. Persist configuration across restarts and remove the identity only while stopped.

**Packaging.** Maintain the [formula](../../scripts/packaging/deeptrainer-client.rb) in lockstep with the tap. Install `requirements-client.txt`, build the native extension, copy only the worker dependencies and run isolated Python. Keep service startup opt-in. A development HEAD build needs the corresponding source version on main.

**Verification.** Run `tests/test_client.py` from source and again with `DEEPTRAINER_CLIENT_BIN` pointing to the staged executable. Test wrong credentials, load, infer, unload, restart, corrupt configuration and unpair. Run the formula self-test without network access.

## Acceptance

- Check the dependency list and formula syntax. Exercise a staged installation without touching the user's existing Homebrew configuration.

- Confirm a supervisor can restart the client with its chosen identity and budgets.
