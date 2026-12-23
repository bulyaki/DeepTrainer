#Requires -Version 5.1
<#
Verify this script and build.json using SHA-256 values supplied separately by
the builder. Keep this package for removal. No elevation or startup tasks.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [ValidatePattern('^[a-fA-F0-9]{64}$')]
    [string]$ManifestSHA256,
    [string]$Programs = (Join-Path $env:LOCALAPPDATA 'Programs'),
    [switch]$Developer,
    [switch]$Uninstall
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Assert-Direct([System.IO.FileSystemInfo]$Entry) {
    if (($Entry.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) {
        throw "Links and redirected locations are not supported: $($Entry.FullName)"
    }
}

function Get-Tree([IO.DirectoryInfo]$Folder) {
    Assert-Direct $Folder
    foreach ($item in $Folder.EnumerateFileSystemInfos()) {
        Assert-Direct $item
        if ($item -is [IO.DirectoryInfo]) {
            Get-Tree $item
        }
        $item
    }
}

# Check the complete inventory before promotion or removal. Return children
# before parents so removal can never recursively delete an unknown file.
function Test-Program([IO.DirectoryInfo]$Folder) {
    $items = @(Get-Tree $Folder)
    $seen = 0
    foreach ($item in $items) {
        if ($item -is [IO.DirectoryInfo]) { continue }
        $key = $item.FullName.Substring($Folder.FullName.Length + 1).Replace('\','/')
        if (-not $hashes.ContainsKey($key) -or
            (Get-FileHash -LiteralPath $item.FullName -Algorithm SHA256).Hash -ne $hashes[$key]) {
            throw "Unexpected or changed file: $key"
        }
        $seen++
    }
    if ($seen -ne $hashes.Count) { throw 'Missing program files' }
    if ($manifest.verified_signature) {
        $signature = Get-AuthenticodeSignature -LiteralPath (Join-Path $Folder.FullName 'DeepTrainer.exe')
        if ($signature.Status -ne 'Valid' -or $signature.SignerCertificate.Thumbprint -ne $manifest.publisher) {
            throw 'The installed publisher does not match the manifest'
        }
    }
    return $items
}

$record = Get-Item -LiteralPath (Join-Path $PSScriptRoot 'build.json')
Assert-Direct $record
if ($record.Length -gt 16MB) { throw 'Oversized manifest' }
$raw = [IO.File]::ReadAllBytes($record.FullName)
$sha = [Security.Cryptography.SHA256]::Create()
try {
    $digest = [BitConverter]::ToString($sha.ComputeHash($raw)).Replace('-', '')
} finally {
    $sha.Dispose()
}
if ($digest -ne $ManifestSHA256) { throw 'Untrusted manifest SHA-256' }
$manifest = [Text.Encoding]::UTF8.GetString($raw) | ConvertFrom-Json
if ($manifest.product -cne 'DeepTrainer' -or @($manifest.links.psobject.Properties | ForEach-Object { $_.Name }).Count) {
    throw 'Expected a Windows application without links'
}
if ($manifest.verified_signature -isnot [bool]) { throw 'Missing signature status' }
if ($manifest.verified_signature) {
    if ($manifest.publisher -notmatch '^[a-fA-F0-9]{40}$') { throw 'Invalid publisher' }
} elseif (-not $Developer -or $null -ne $manifest.publisher) {
    throw 'A signed build is required. Use -Developer only with trusted local builds.'
}
$hashes = @{}
foreach ($property in $manifest.file_sha256.psobject.Properties) {
    $hashes.Add($property.Name, $property.Value)
}
if (-not $hashes.ContainsKey('DeepTrainer.exe')) { throw 'Missing executable inventory' }

$base = [IO.DirectoryInfo]::new($ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Programs))
for ($ancestor = $base; $null -ne $ancestor; $ancestor = $ancestor.Parent) {
    if ($ancestor.Exists) { Assert-Direct $ancestor }
}
$target = Join-Path $base.FullName 'DeepTrainer'
$source = Join-Path $PSScriptRoot 'DeepTrainer'
if (($target + '\').StartsWith($source + '\', [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Choose a destination outside the original program folder'
}

if ($Uninstall) {
    $folder = Get-Item -LiteralPath $target
    $owned = @(Test-Program $folder)
    foreach ($item in $owned) { $item.Delete() }
    $folder.Delete()
    Write-Output "Removed $target"
    exit 0
}
if (Test-Path -LiteralPath $target) { throw 'The application already exists. Choose a different Programs folder.' }
$payload = Get-Item -LiteralPath $source
$files = @(Get-Tree $payload)
$stage = Join-Path $base.FullName ('.deeptrainer-' + [guid]::NewGuid().ToString('N'))
[void][IO.Directory]::CreateDirectory($stage)
try {
    foreach ($item in $files) {
        $relative = $item.FullName.Substring($payload.FullName.Length + 1)
        $copy = Join-Path $stage $relative
        if ($item -is [IO.DirectoryInfo]) {
            [void][IO.Directory]::CreateDirectory($copy)
        } else {
            if (-not $hashes.ContainsKey($relative.Replace('\','/'))) { throw "Unexpected file: $relative" }
            [void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($copy))
            [IO.File]::Copy($item.FullName, $copy)
        }
    }
    $null = Test-Program (Get-Item -LiteralPath $stage)
    [IO.Directory]::Move($stage, $target)
} finally {
    if (Test-Path -LiteralPath $stage) { Remove-Item -LiteralPath $stage -Force -Recurse }
}
Write-Output "Installed $target\DeepTrainer.exe"
