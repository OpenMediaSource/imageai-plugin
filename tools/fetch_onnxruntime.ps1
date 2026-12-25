# Fetches the ONNX Runtime distribution this plugin links against.
#
# The runtime is not vendored: it is a 100+ MB dependency of a build, not of the
# repository, and the release package is what carries it to users (see
# cmake/package.cmake). NuGet is used because it serves a stable URL per version
# without a token, which CI and a fresh clone both need.
#
#   pwsh tools/fetch_onnxruntime.ps1                       # win-x64 cpu, 1.20.1
#   pwsh tools/fetch_onnxruntime.ps1 -Platform linux-x64 -Version 1.20.1
#
# The result lands in third_party/onnxruntime (git-ignored) and is what
# -DIMAGEAI_ORT_DIR points at.

param(
    [string]$Version = "1.20.1",
    [ValidateSet("win-x64", "linux-x64")]
    [string]$Platform = "win-x64",
    [string]$Destination = ""
)

$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($Destination))
{
    $Destination = Join-Path $root "third_party\onnxruntime"
}

$package = "microsoft.ml.onnxruntime"
$url = "https://globalcdn.nuget.org/packages/$package.$Version.nupkg"
$work = Join-Path ([IO.Path]::GetTempPath()) "imageai-ort-$Version"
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

# Recorded so a stale cache is visible instead of silently mixed with the headers.
"$package $Version $Platform" | Set-Content -LiteralPath (Join-Path $Destination "VERSION") -Encoding utf8

Write-Host "onnx runtime $Version ($Platform) -> $Destination"
Get-ChildItem -Path $Destination -Filter "*onnxruntime*" | ForEach-Object { "  $($_.Name)" }
