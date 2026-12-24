# Exercise the unpacked MSIX as a regular desktop user without installing it.
[CmdletBinding()]
param([Parameter(Mandatory)][string]$Stage)
$ErrorActionPreference = 'Stop'
$Stage = (Resolve-Path -LiteralPath $Stage).Path
$artifact = Join-Path $Stage 'DeepTrainer-x64.msix'
$receipt = Get-Content -Raw -LiteralPath (Join-Path $Stage 'msix.json') | ConvertFrom-Json
if ((Get-FileHash -LiteralPath $artifact).Hash -ne $receipt.sha256) { throw 'MSIX digest mismatch' }
$run = Join-Path $Stage ("verify-" + [guid]::NewGuid().ToString('N').Substring(0,8))
$copy = Join-Path $run 'app'
$output = Join-Path $run 'desktop'
New-Item -ItemType Directory -Path $run | Out-Null
# Change the ACL only on a fresh, disposable copy produced by the SDK.
& makeappx.exe unpack /p $artifact /d $copy | Out-Null
if ($LASTEXITCODE) { throw 'SDK unpack failed' }
$original = Get-Acl -LiteralPath $copy
$restricted = Get-Acl -LiteralPath $copy
$sid = [Security.Principal.WindowsIdentity]::GetCurrent().User
$deny = [Security.AccessControl.FileSystemAccessRule]::new(
    $sid, 'Write, Delete, DeleteSubdirectoriesAndFiles', 'ContainerInherit, ObjectInherit', 'None', 'Deny')
$restricted.AddAccessRule($deny)
$keys = 'TMP','TEMP','TMPDIR','QT_QPA_PLATFORM','DEEPTRAINER_LIBRARY','TORCH_HOME','HF_HOME','HF_HUB_OFFLINE'
$previous = @{}
foreach ($key in $keys) { $previous[$key] = [Environment]::GetEnvironmentVariable($key) }
try {
    Set-Acl -LiteralPath $copy -AclObject $restricted
    foreach ($dir in $copy, (Join-Path $copy '_internal')) {
        try {
            [IO.File]::WriteAllText((Join-Path $dir 'write-probe'), 'probe')
            throw 'Read-only test directory is writable'
        } catch [UnauthorizedAccessException] { }
    }
    $env:TMP = $env:TEMP = $env:TMPDIR = $run
    $env:QT_QPA_PLATFORM = 'offscreen'
    $env:DEEPTRAINER_LIBRARY = Join-Path $run 'library'
    $env:TORCH_HOME = Join-Path $run 'torch'
    $env:HF_HOME = Join-Path $run 'hf'
    $env:HF_HUB_OFFLINE = '1'
    $process = Start-Process -FilePath (Join-Path $copy 'DeepTrainer.exe') -WorkingDirectory $copy -PassThru -Wait -ArgumentList ('--verify "' + $output + '"')
    if ($process.ExitCode) { throw "Desktop returned $($process.ExitCode). Inspect $output" }
    $result = Get-Content -Raw -LiteralPath (Join-Path $output 'exercise.json') | ConvertFrom-Json
    if (!$result.complete -or !$result.packaged -or $result.store -ne 'windows' -or
            ($result.checks | Where-Object { !$_.passed }) -or
            $result.checks.check -notcontains 'Store model library' -or
            $result.checks.check -notcontains 'Store MCP connection') {
        throw "Incomplete Store qualification. Inspect $output"
    }
    Write-Output "$($result.checks.Count) checks passed. Evidence at $output"
} finally {
    foreach ($key in $keys) { [Environment]::SetEnvironmentVariable($key, $previous[$key]) }
    Set-Acl -LiteralPath $copy -AclObject $original
}
