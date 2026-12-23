# Installing a private DeepTrainer build

Build on each native host with the project's Python 3.12 environment and
`python scripts/package.py <external-build-root>`. Each run creates a fresh distribution
in the external root's `package` directory. Keep the original installer,
`build.json` and the two SHA-256 values printed by that build.

These private builds have no trusted publisher. Use them only on machines
you control. Obtain the installer and manifest digests directly from the
builder over a separate trusted channel. A matching checksum establishes
file integrity relative to that source. It cannot establish the identity of
an unknown builder. Stop if the digests differ or the OS blocks execution.

## macOS on Apple silicon

1. Compare the output of `shasum -a 256 DeepTrainer-0.8.1-arm64.dmg` to the
   trusted image digest. Open the disk image.
2. Drag DeepTrainer.app onto the Applications shortcut or into your own
   `~/Applications` directory. Preserve an older copy outside the target
   directory if you need to roll back. Eject the disk image.
3. Open the copied application. On first launch, use the embedded TINY
   sample to check offline operation. The licence and notices are under
   `Contents/Resources/release` inside the application.
4. To remove the installed copy, quit DeepTrainer and move only the copied
   application to the Trash.

## Windows x64

Use the complete distribution folder. Keep the `DeepTrainer` subfolder and
`build.json` beside `Install-DeepTrainer.ps1`. Open PowerShell there as your
regular user. Compare the following results to the trusted digests before
running any scripts.

```powershell
Get-FileHash -Algorithm SHA256 -LiteralPath .\Install-DeepTrainer.ps1, .\build.json
```

Enter the trusted manifest digest at the prompt and install the application.

```powershell
$pin = Read-Host 'Trusted build.json SHA-256'
.\Install-DeepTrainer.ps1 -ManifestSHA256 $pin -Developer
& "$env:LOCALAPPDATA\Programs\DeepTrainer\DeepTrainer.exe"
```

The script verifies a staged copy before renaming it into place. It refuses
to overwrite an existing application. To keep two versions, specify
`-Programs 'D:\My private programs\trial'` and open `DeepTrainer\DeepTrainer.exe`
under that folder. Find licence files in `DeepTrainer\_internal\release`.

To remove the installed copy, close the app and clients. Run the original
installer with the same digest and custom Programs directory if used.

```powershell
.\Install-DeepTrainer.ps1 -ManifestSHA256 $pin -Developer -Uninstall
```

Removal checks the program tree again. A changed or extra file blocks
removal. Inspect and preserve any user data before restoring the original
files and retrying. Keep all research projects outside the program tree.

## Verification and publication boundary

Use `scripts/verify_bundle.py` with the installed application path, original
`build.json`, trusted manifest digest and `--developer` for an independent
local copy check. Use the installed executable with `--verify` and a fresh
writable evidence directory for the packaged offline exercise. Never direct
this exercise at an existing project.

Public candidates require the existing sample redistribution review,
complete dependency notices and configured publisher certificates. Windows
also signs the installer script. macOS signs the disk image. Leave out
`-Developer` and `--developer` when checking signed candidates. Packaging
does not publish, notarize or submit anything to a store.
