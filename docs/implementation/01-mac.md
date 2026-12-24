# DT-01 · Mac App Store desktop

Ship one self-contained application on Apple silicon. A user can run research locally, control peers or explicitly host a stage, without installing a language runtime or helper.

## Software requirements

**DT-01-R1** Bundle the interpreter, Qt, native modules, licenses, model readers and inference runtimes. Disable external code loading, standalone installation, executable downloads and self-update paths in the store profile.

**DT-01-R2** Declare App Sandbox, outgoing and incoming network, local-network purpose and Bonjour types. Limit writable user storage to selected files and directories and persist library access with bookmarks.

**DT-01-R3** Keep local MCP and worker access opt-in and revocable. Quit must close listeners and child processes. Signing must use supplied application and installer identities, an explicit version and a matching profile for TestFlight or restricted capabilities. The Store-only path may omit the profile when limited to unrestricted App Sandbox entitlements.

## Implementation order

1. Build from the existing distribution collector into a new external staging directory. Embed a package marker recognized by all entry points and workers.

2. Set the identifier, version, usage descriptions and entitlements. Sign nested code in dependency order and verify the application before creating a store installer.

3. Support an unsigned or ad hoc development check independently of submission credentials. Fail release packaging on missing identities, entitlements, licenses or invalid signatures.

## Implementation details

**Collection and policy.** In `scripts/package.py`, parameterize the shared collector so direct builds retain the separate research interpreter. In `scripts/mac_store.py`, stage the Store application outside the checkout and add its marker in Resources. Read the marker from the executable location in `deeptrainer/store.py`. Apply the restriction to the desktop menus, service dispatch, external executable start, interpreter selection and standalone installer. Keep declarative numerical transforms and bundled worker operations.

**Process boundaries.** Use a private pipe for placement measurements so the sandbox does not depend on a named semaphore. Termination must interrupt a pending measurement and release the channel. Bind research HTTP only after local activation. Run the packaged exercise with a fresh project and compare the inventory after signing.

**Verification.** Use `tests/test_store_runtime.py`, `tests/test_placement.py` and `tests/test_mac_store.py`. Follow the [build and signing sequence](../../scripts/packaging/mac-store.md) for the arm64 macOS 14+ candidate. Reject a mismatched distribution profile before creating an installer. The explicit Store-only alternative must reject any unreviewed entitlement and require the same signing team. Preserve the previous candidate if a build fails.

## Acceptance

- Inspect the bundle metadata and signed entitlements. Exercise local model access after relaunch and permission loss, loopback research, inbound hosting and quit.

- Run package verification and distinguish local validation from a signed installer and App Store review.
