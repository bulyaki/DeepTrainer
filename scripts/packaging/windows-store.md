# Microsoft Store desktop package

DeepTrainer runs as one x64 desktop application on Windows 10 build 19041 or
later. Python, Qt, the CPU inference backend and native extension ship together.
There is one Start menu entry and no startup task or background service. Hosting
and local research access start only when the operator enables them. The Store
profile excludes the external installer and Python extension environment.

## Build a private candidate

Use a Windows x64 developer shell with Python 3.12, the dependencies pinned in
`requirements-dev.txt`, Rust with the MSVC toolchain, Visual Studio C++ build
tools, and the Windows SDK x64 directory on PATH. Use a dedicated writable
build directory on an external drive outside the checkout. Run from the source
root with the appropriate environment activated.

```powershell
$Build = 'D:\AgentBuilds\DeepTrainer\store-msix\build'
New-Item -ItemType Directory -Force $Build | Out-Null
python scripts\msix.py $Build
```

The final line identifies a new `msix\stage-*` directory containing
`DeepTrainer-x64.msix`, the unpacked application and `msix.json`. The receipt
records the package identity, version, SHA-256 digest and individual payload
hashes. The builder calls the SDK to validate, pack and unpack the package,
then compares its contents with the staged application.

The private identity is `DeepTrainer.Local` with publisher `CN=DeepTrainer Local`
and version `1.0.0.0`. This unsigned candidate is for local inspection. Do not
disable Windows package security or install a certificate to run the checks.

## Exercise the desktop

Set `$Stage` to the directory containing the verified package. Run as a regular
user on an NTFS volume. Only exercise an artifact from a trusted build.

```powershell
.\scripts\packaging\windows_verify.ps1 -Stage $Stage
```

The script checks the digest and extracts a fresh disposable copy. It verifies
that the current account cannot write to the installation tree, runs the
offscreen desktop with a separate project and cache, then restores the copy's
permissions. Inspect the reported `exercise.json` for completed checks,
including two SafeTensors shards and their index, local inference, paired
HTTPS workers, authenticated loopback MCP discovery and revocation.

## Publisher build

Use the identity name, publisher distinguished name and publisher display
name from Partner Center. Choose an increasing four-field package version.
The first field must be positive, each component must fit in 16 bits and the
final field must be zero. The app's research version is recorded separately.
Use the reviewed sample digest and the thumbprint of an existing trusted
certificate matching the publisher. Keep signing credentials outside the
source and build tree.

```powershell
$env:DEEPTRAINER_SAMPLE_REVIEW_SHA256 = $ApprovedSampleDigest
$env:DEEPTRAINER_WINDOWS_THUMBPRINT = $PublisherThumbprint
python scripts\msix.py $Build --public --identity $IdentityName --publisher $Publisher `
    --publisher-display-name $PublisherDisplayName --version $PackageVersion
```

The publisher build requires the redistribution review and dependency notices.
It signs and timestamps the package via SignTool, verifies the signature, and
repeats the SDK extraction check. No build command publishes a package.

Before submission, set the price to free and provide the reason for
`runFullTrust` in Partner Center. DeepTrainer uses a desktop Qt interface and
bundled native processes for local analysis and opt-in distributed inference.
Test signed installation on a clean machine, launch from Start, choose a model
folder in Documents, download and reopen a model, pair a second computer and
run an inference job. Upgrade to a higher package version, reopen the project,
then uninstall from Settings. Confirm the model and project remain in the
chosen folders. Record the Windows version, package identity, signature,
installation, upgrade and removal results separately from the unpacked check.

See Microsoft's [desktop packaging guide](https://learn.microsoft.com/en-us/windows/msix/desktop/desktop-to-uwp-manual-conversion)
and [MakeAppx reference](https://learn.microsoft.com/en-us/windows/msix/package/create-app-package-with-makeappx-tool).
