# DT-02 · Microsoft Store MSIX

Install one x64 desktop application with the same research and network functions as the Mac edition.

## Software requirements

**DT-02-R1** Stage a self-contained desktop payload. Use a valid four-field version, display names, identity, publisher, supported OS, logos and full-trust desktop entry point.

**DT-02-R2** Keep state outside installed files. Disable external installation paths in the store build. Do not add an automatic startup service.

**DT-02-R3** Accept Partner Center identity and publisher explicitly. Never include signing secrets in the source or package.

## Implementation order

1. Adapt the existing Windows collector for the packaged executable. Generate manifest and scale-appropriate visual assets. Validate file references and check for case conflicts.

2. Use the Windows SDK to pack, unpack and verify the result. Allow a local unsigned build and a separate publisher path. Document version and identity inputs.

3. Run the staged executable from a non-writable installation path. Check the desktop, model library and MCP connection. Retain independent direct distribution.

## Implementation details

**Collection and identity.** Use the shared collector with its Store profile and stage `DeepTrainerStore.json` beside the Windows executable. Have `scripts/msix.py` validate the four version components and distinct private versus Partner Center inputs. Generate scale-specific PNGs using `scripts/packaging/icons.py`. Bind the manifest entry to the real executable and check case-insensitive path uniqueness before invoking the SDK.

**Round trip.** Keep the source stage immutable. Generate a new package and verify the unpacked file hashes against it. Exercise a separate unpacked copy under an ACL that denies application-tree writes. Restore ACLs after the test. Keep the project and model library outside that tree so removal does not erase research.

**Verification.** Run `tests/test_msix.py` and the [Windows SDK procedure](../../scripts/packaging/windows-store.md). Require activation of the desktop exercise, a successful authenticated MCP request, a verified sharded model, and a clean quit. Track registered-package launch and upgrade as separate checks requiring a signed package.

## Acceptance

- Inspect package contents, version, architecture and activation entry. Invalid identity or unsigned release requests must fail.

- Where a matching certificate and store account exist, install, upgrade and remove the package. Check that user models survive removal.

## Build and verification

Follow the [Windows Store build guide](../../scripts/packaging/windows-store.md)
for the private candidate, publisher inputs and signed installation checks.
`scripts/msix.py` writes a SHA-256 receipt and checks the SDK round trip.
`scripts/packaging/windows_verify.ps1` tests the desktop in a fresh, write-denied
copy and records results in `desktop/exercise.json` alongside that copy.
