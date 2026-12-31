# Fetches the ONNX Runtime distribution this plugin links against.
#
# The runtime is vendored under third_party/ (cpu and dml trees, ~44 MB, marked
# binary in .gitattributes) so a clone builds without network access. This script
# is how those trees were produced and how to refresh or upgrade one; the release
# package carries the same DLLs to users (see cmake/package.cmake). NuGet is used
# because it serves a stable URL per version without a token, which CI and a fresh
# clone both need.
#
#   pwsh tools/fetch_onnxruntime.ps1                       # win-x64 cpu, 1.20.1
#   pwsh tools/fetch_onnxruntime.ps1 -Platform linux-x64 -Version 1.20.1
#   pwsh tools/fetch_onnxruntime.ps1 -Provider dml -Destination third_party/onnxruntime-dml
#   pwsh tools/fetch_onnxruntime.ps1 -Version 1.24.4 -Provider dml -DmlVersion 1.15.4
#       -Destination third_party/onnxruntime-dml-1244
#   pwsh tools/fetch_onnxruntime.ps1 -Platform linux-arm64   # third_party/onnxruntime-linux-arm64
#
# Only the win-x64 trees are vendored (they are what a clone needs to build here).
# Every other platform is fetched at build time into a platform-named folder that
# .gitignore keeps untracked, so fetching linux-arm64 can never overwrite the
# committed Windows tree - that would silently break every local build.
#
# -Provider dml pulls microsoft.ml.onnxruntime.directml instead: a different
# runtime file, the same headers. The plugin picks up DirectML from whatever
# onnxruntime.dll sits beside it, so switching providers is a packaging choice,
# not a rebuild of this repository.
#
# The result lands in third_party/onnxruntime (git-ignored) and is what
# -DIMAGEAI_ORT_DIR points at.

param(
    [string]$Version = "1.20.1",
    [ValidateSet("win-x64", "win-arm64", "linux-x64", "linux-arm64")]
    [string]$Platform = "win-x64",
    [ValidateSet("cpu", "dml")]
    [string]$Provider = "cpu",
    [string]$Destination = "",
    # The DirectML.dll a runtime was built against. Pinned rather than "latest"
    # so a tree can be reproduced; 1.15.2 is what the vendored 1.20.1 runtime
    # shipped with, 1.15.4 is the newest and what 1.24.x is tested against.
    [string]$DmlVersion = "1.15.2"
)

$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
if (-not $PSBoundParameters.ContainsKey("Destination"))
{
    # The two providers are separate runtime files; keeping them in separate
    # directories means a build can be pointed at either without overwriting the
    # one the other configuration is using. Only the win-x64 trees are vendored,
    # so every other platform gets its own folder and stays untracked.
    $folder = if ($Provider -eq "dml") { "onnxruntime-dml" }
              elseif ($Platform -eq "win-x64") { "onnxruntime" }
              else { "onnxruntime-$Platform" }
    $Destination = Join-Path $root "third_party\$folder"
}

$package = if ($Provider -eq "dml") { "microsoft.ml.onnxruntime.directml" } else { "microsoft.ml.onnxruntime" }
$url = "https://globalcdn.nuget.org/packages/$package.$Version.nupkg"
$work = Join-Path ([IO.Path]::GetTempPath()) "imageai-ort-$Provider-$Version"
$nupkg = Join-Path $work "$package.$Version.nupkg"

New-Item -ItemType Directory -Force -Path $work | Out-Null
if (-not (Test-Path -LiteralPath $nupkg))
{
    Write-Host "downloading $url"
    Invoke-WebRequest -Uri $url -OutFile $nupkg -TimeoutSec 600
}

$extract = Join-Path $work "extract"
if (Test-Path -LiteralPath $extract) { Remove-Item -Recurse -Force $extract }
# A .nupkg is a zip; Expand-Archive refuses the extension, so rename a copy.
$zip = Join-Path $work "package.zip"
Copy-Item -LiteralPath $nupkg -Destination $zip -Force
Expand-Archive -LiteralPath $zip -DestinationPath $extract -Force

$nativeDir = Join-Path $extract "runtimes\$Platform\native"
$includeDir = Join-Path $extract "build\native\include"
if (-not (Test-Path -LiteralPath $nativeDir)) { throw "no native payload for $Platform in $package.$Version" }
if (-not (Test-Path -LiteralPath $includeDir)) { throw "no headers in $package.$Version" }

New-Item -ItemType Directory -Force -Path $Destination | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $Destination "include") | Out-Null
Copy-Item -Path (Join-Path $nativeDir "*") -Destination $Destination -Force
Copy-Item -Path (Join-Path $includeDir "*.h") -Destination (Join-Path $Destination "include") -Force
$license = Join-Path $extract "LICENSE"
if (Test-Path -LiteralPath $license) { Copy-Item -LiteralPath $license -Destination $Destination -Force }

# The DirectML runtime package depends on Microsoft.AI.DirectML and does not carry
# the provider's own DLL: without it beside onnxruntime.dll every session load
# fails with a bare "cannot load DirectML.dll".
if ($Provider -eq "dml")
{
    if ($Platform -ne "win-x64") { throw "DirectML is a Windows x64 provider; -Platform $Platform is not supported" }
    $dmlPackage = "microsoft.ai.directml"
    $dmlUrl = "https://globalcdn.nuget.org/packages/$dmlPackage.$DmlVersion.nupkg"
    $dmlWork = Join-Path ([IO.Path]::GetTempPath()) "imageai-directml-$DmlVersion"
    $dmlNupkg = Join-Path $dmlWork "$dmlPackage.$DmlVersion.nupkg"
    New-Item -ItemType Directory -Force -Path $dmlWork | Out-Null
    if (-not (Test-Path -LiteralPath $dmlNupkg))
    {
        Write-Host "downloading $dmlUrl"
        Invoke-WebRequest -Uri $dmlUrl -OutFile $dmlNupkg -TimeoutSec 600
    }
    $dmlExtract = Join-Path $dmlWork "extract"
    if (Test-Path -LiteralPath $dmlExtract) { Remove-Item -Recurse -Force $dmlExtract }
    $dmlZip = Join-Path $dmlWork "package.zip"
    Copy-Item -LiteralPath $dmlNupkg -Destination $dmlZip -Force
    Expand-Archive -LiteralPath $dmlZip -DestinationPath $dmlExtract -Force
    $dmlDll = Join-Path $dmlExtract "bin\x64-win\DirectML.dll"
    if (-not (Test-Path -LiteralPath $dmlDll)) { throw "no x64-win DirectML.dll in $dmlPackage.$DmlVersion" }
    Copy-Item -LiteralPath $dmlDll -Destination $Destination -Force
    # The tree is vendored, so the DirectML terms travel with it rather than
    # staying inside a temp extraction nobody sees.
    foreach ($doc in @{ "LICENSE.txt" = "LICENSE-directml.txt"; "ThirdPartyNotices.txt" = "ThirdPartyNotices-directml.txt" }.GetEnumerator())
    {
        $source = Join-Path $dmlExtract $doc.Key
        if (Test-Path -LiteralPath $source)
        {
            Copy-Item -LiteralPath $source -Destination (Join-Path $Destination $doc.Value) -Force
        }
    }
}

# Recorded so a stale cache is visible instead of silently mixed with the headers.
"$package $Version $Platform" | Set-Content -LiteralPath (Join-Path $Destination "VERSION") -Encoding utf8

Write-Host "onnx runtime $Version ($Platform, $Provider) -> $Destination"
Get-ChildItem -Path $Destination -File |
    Where-Object { $_.Name -like "*.dll" -or $_.Name -like "*.so*" } |
    ForEach-Object { "  $($_.Name)" }
