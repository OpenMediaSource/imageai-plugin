# Fetches the ONNX Runtime distribution this plugin links against.
#
# The runtime is no longer committed: `third_party/runtime.conf` pins the .dll/.lib
# as release assets (`runtime-v*`), the headers stay in the repository, and this
# script is how the binaries arrive. The reason is the one models.conf gives for
# weights - a 45 MB blob in history is paid by every clone forever.
#
#   pwsh tools/fetch_onnxruntime.ps1                       # win-x64 cpu, pinned asset
#   pwsh tools/fetch_onnxruntime.ps1 -Source nuget         # same bytes from NuGet
#   pwsh tools/fetch_onnxruntime.ps1 -Provider dml         # third_party/onnxruntime-dml
#   pwsh tools/fetch_onnxruntime.ps1 -Platform linux-x64 -Version 1.20.1
#   pwsh tools/fetch_onnxruntime.ps1 -Version 1.24.4 -Provider dml -DmlVersion 1.15.4
#       -Destination third_party/onnxruntime-dml-1244
#   pwsh tools/fetch_onnxruntime.ps1 -Platform linux-arm64   # third_party/onnxruntime-linux-arm64
#
# `-Source auto` (the default) tries the pinned release asset first and falls back
# to NuGet, so a clone works before the tag has been published and a published
# asset keeps working if the CDN package moves. Whichever path produced the bytes,
# they are then checked against `third_party/runtime.conf` when that tree has a
# section there - the source decides reachability, the hash decides acceptance.
#
# Every platform the plugin builds has a section in `third_party/runtime.conf`
# (`<provider>-<platform>`), so the same pinned-hash check covers win-x64,
# win-arm64, linux-x64 and linux-arm64. Sections are keyed per platform on purpose:
# fetching linux-arm64 can never overwrite the Windows tree, and a tree whose
# section is missing is reported as "no pin" instead of silently passing.
#
# -Provider dml pulls microsoft.ml.onnxruntime.directml instead: a different
# runtime file, the same headers. The plugin picks up DirectML from whatever
# onnxruntime.dll sits beside it, so switching providers is a packaging choice,
# not a rebuild of this repository.
#
# The result lands in third_party/onnxruntime (git-ignored binaries beside tracked
# headers) and is what -DIMAGEAI_ORT_DIR points at.

param(
    [string]$Version = "1.20.1",
    [ValidateSet("win-x64", "win-arm64", "linux-x64", "linux-arm64")]
    [string]$Platform = "win-x64",
    [ValidateSet("cpu", "dml")]
    [string]$Provider = "cpu",
    # auto: pinned asset first, NuGet second. release: asset only. nuget: package only.
    [ValidateSet("auto", "release", "nuget")]
    [string]$Source = "auto",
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
    # one the other configuration is using. Only the win-x64 trees are pinned,
    # so every other platform gets its own folder and stays untracked.
    $folder = if ($Provider -eq "dml") { "onnxruntime-dml" }
              elseif ($Platform -eq "win-x64") { "onnxruntime" }
              else { "onnxruntime-$Platform" }
    $Destination = Join-Path $root "third_party\$folder"
}

# --- the pin ---------------------------------------------------------------
# `third_party/runtime.conf` lists, per provider, the release that holds the
# binaries and the hash of each file. Parsed here rather than duplicated in the
# workflow so the script, the CI fetch step and the publish job all read one list.
function Read-RuntimePins([string]$Path)
{
    $pins = @{}
    if (-not (Test-Path -LiteralPath $Path)) { return $pins }
    $current = $null
    foreach ($raw in Get-Content -LiteralPath $Path)
    {
        $line = $raw.Trim()
        if ($line.Length -eq 0 -or $line.StartsWith("#")) { continue }
        if ($line -match '^\[(.+)\]$')
        {
            $current = @{ release = ""; version = ""; dir = ""; files = @() }
            $pins[$Matches[1]] = $current
            continue
        }
        if ($null -eq $current) { continue }
        if ($line.StartsWith("file"))
        {
            # file = <name> asset=<asset> sha256=<hex> size=<bytes>
            $fields = @{}
            foreach ($token in ($line -split '\s+'))
            {
                if ($token -eq "file" -or $token -eq "=")
                {
                    continue
                }
                if ($token -match '^(asset|sha256|size)=(.+)$')
                {
                    $fields[$Matches[1]] = $Matches[2]
                }
                elseif ($token -match '^sha256=(.+)$')
                {
                    $fields["sha256"] = $Matches[1]
                }
                elseif (-not $fields.ContainsKey("name"))
                {
                    $fields["name"] = $token
                }
            }
            $current.files += ,@{ name = $fields["name"]; asset = $fields["asset"];
                sha256 = $fields["sha256"]; size = [int64]$fields["size"] }
            continue
        }
        if ($line -match '^(\w+)\s*=\s*(.+)$')
        {
            $current[$Matches[1]] = $Matches[2]
        }
    }
    return $pins
}

$pins = Read-RuntimePins (Join-Path $root "third_party\runtime.conf")
# Sections are `<provider>-<platform>`: every platform the plugin builds is pinned,
# so a tree without a section means "this provider does not exist there" (DirectML
# is win-x64 only) rather than "no pins for this one".
$pinKey = "$Provider-$Platform"
$pin = if ($pins.ContainsKey($pinKey)) { $pins[$pinKey] } else { $null }
if (-not $pin)
{
    Write-Host "no pin for $pinKey in third_party/runtime.conf - fetching without verification"
}
if ($pin -and $pin.version -ne $Version)
{
    # Asking for a different version than the pin means "give me that other tree",
    # which only NuGet can serve: the release assets are immutable once published.
    Write-Host "pin is $($pin.version), NuGet serves $Version - skipping the pinned release"
    $pin = $null
}

# Headers are not release assets: they are identical on every platform, so they are
# tracked once (`third_party/onnxruntime/include`, plus the DirectML variant's own
# copy). A tree fetched from the release therefore arrives with binaries and no
# headers - and CMake then turns IMAGEAI_WITH_ORT off, builds happily, and the bundle
# ships with no engine in it. That is exactly what the first v0.2.4 run did to the
# win-arm64 and both Linux bundles. Copy the tracked headers in, and refuse to mix
# two versions instead of silently producing an engine-less tree.
$headerRoot = Join-Path $root $(if ($Provider -eq "dml") { "third_party\onnxruntime-dml" } else { "third_party\onnxruntime" })
$headerProbe = Join-Path $Destination "include\onnxruntime_cxx_api.h"
if (-not (Test-Path -LiteralPath $headerProbe))
{
    $versionFile = Join-Path $headerRoot "VERSION"
    $tracked = if (Test-Path -LiteralPath $versionFile) { (Get-Content -LiteralPath $versionFile -TotalCount 1) } else { "" }
    if ($tracked -notmatch [regex]::Escape(" $Version "))
    {
        throw "the tracked headers belong to '$tracked' but -Version $Version was asked for; headers and binaries would come from different releases"
    }
    if (-not (Test-Path -LiteralPath (Join-Path $headerRoot "include")))
    {
        throw "no headers in $Destination and none tracked at $headerRoot\include - this tree cannot be built against"
    }
    New-Item -ItemType Directory -Force -Path (Join-Path $Destination "include") | Out-Null
    Copy-Item -Path (Join-Path $headerRoot "include\*.h") -Destination (Join-Path $Destination "include") -Force
    Write-Host "copied the tracked headers ($tracked) into $Destination\include"
}

$fetched = $false
if ($pin -and $Source -ne "nuget")
{
    $repo = "OpenMediaSource/imageai-plugin"
    $base = "https://github.com/$repo/releases/download/$($pin.release)"
    try
    {
        New-Item -ItemType Directory -Force -Path $Destination | Out-Null
        foreach ($entry in $pin.files)
        {
            $target = Join-Path $Destination $entry.name
            $assetUrl = "$base/$($entry.asset)"
            Write-Host "downloading $assetUrl"
            Invoke-WebRequest -Uri $assetUrl -OutFile $target -TimeoutSec 900
            $actual = (Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash.ToLower()
            if ($actual -ne $entry.sha256)
            {
                Remove-Item -LiteralPath $target -Force
                throw "$($entry.name) sha256 $actual != $($entry.sha256)"
            }
        }
        $fetched = $true
    }
    catch
    {
        if ($Source -eq "release") { throw }
        Write-Host "pinned asset not usable ($($_.Exception.Message)) - trying NuGet"
    }
}

$package = if ($Provider -eq "dml") { "microsoft.ml.onnxruntime.directml" } else { "microsoft.ml.onnxruntime" }
$url = "https://globalcdn.nuget.org/packages/$package.$Version.nupkg"
$work = Join-Path ([IO.Path]::GetTempPath()) "imageai-ort-$Provider-$Version"
$nupkg = Join-Path $work "$package.$Version.nupkg"

if (-not $fetched)
{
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
        # The DirectML terms travel with the tree rather than staying inside a temp
        # extraction nobody sees. (`$docSource`, not `$source`: PowerShell is case
        # insensitive, so `$source` here would collide with the `-Source` parameter
        # and die on its ValidateSet the moment the dml path runs.)
        foreach ($doc in @{ "LICENSE.txt" = "LICENSE-directml.txt"; "ThirdPartyNotices.txt" = "ThirdPartyNotices-directml.txt" }.GetEnumerator())
        {
            $docSource = Join-Path $dmlExtract $doc.Key
            if (Test-Path -LiteralPath $docSource)
            {
                Copy-Item -LiteralPath $docSource -Destination (Join-Path $Destination $doc.Value) -Force
            }
        }
    }

    # Recorded so a stale cache is visible instead of silently mixed with the headers.
    "$package $Version $Platform" | Set-Content -LiteralPath (Join-Path $Destination "VERSION") -Encoding utf8
}

# The pin is the judge whichever path delivered the bytes: a NuGet republish, a
# truncated asset or a stale local tree fails here instead of becoming the runtime
# that ships and the DLL that lands in the release package.
if ($pin)
{
    foreach ($entry in $pin.files)
    {
        $target = Join-Path $Destination $entry.name
        if (-not (Test-Path -LiteralPath $target))
        {
            throw "$($entry.name) is missing in $Destination (the package for $Platform does not carry it)"
        }
        $size = (Get-Item -LiteralPath $target).Length
        if ($size -ne $entry.size)
        {
            throw "$($entry.name) is $size bytes, the pin says $($entry.size)"
        }
        $actual = (Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash.ToLower()
        if ($actual -ne $entry.sha256)
        {
            throw "$($entry.name) sha256 $actual != $($entry.sha256)"
        }
    }
    Write-Host "hashes match third_party/runtime.conf ($($pin.release))"
}

$channel = if ($fetched) { "release" } else { "nuget" }
Write-Host "onnx runtime $Version ($Platform, $Provider, from $channel) -> $Destination"
Get-ChildItem -Path $Destination -File |
    Where-Object { $_.Name -like "*.dll" -or $_.Name -like "*.so*" } |
    ForEach-Object { "  $($_.Name)" }
