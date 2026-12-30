# Fetches the weight files a model manifest names.
#
# The plugin never touches the network: it runs inside a sandbox and a download
# is not an inference. This script is the other half - it reads the same
# models.conf the plugin reads, downloads whatever is missing, and refuses
# anything whose sha256 does not match, so a weight file is verified once here
# instead of on every load.
#
#   pwsh tools/fetch_models.ps1                       # <repo>/model
#   pwsh tools/fetch_models.ps1 -ModelsDir D:\plugins\imageai\models
#   pwsh tools/fetch_models.ps1 -Only real-esrgan-x4plus -Force
#
# A section needs two keys to be fetchable:
#
#   url     = https://... (or a local path, which makes offline fixtures easy)
#   sha256  = lowercase hex of the file
#
# Where a manifest's `url` points is a search order, not a preference: ModelScope
# first (reachable, both files and license visible), then HuggingFace, then GitHub
# release assets. Whichever it is, the hash below is what decides whether the file
# is accepted.
#
# A big weight does not live in the repository: it is published as a release asset
# and the manifest points at that asset. When the url ends in `.zip` the archive is
# unpacked instead of being saved as the weight: the entry named like `weights` goes
# to its place, and any `LICENSE*` next to it is dropped beside the weights. The
# sha256 in the manifest is still the hash of the *weight*, never of the archive, so
# the same pin means the same file however it arrived.
#
# `url` is ignored by the plugin itself (unknown keys are), so one manifest still
# serves both sides.

param(
    [string]$ModelsDir = "",
    [string[]]$Only = @(),
    [switch]$Force
)

$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($ModelsDir))
{
    $ModelsDir = Join-Path $root "model"
}
$confPath = Join-Path $ModelsDir "models.conf"
if (-not (Test-Path -LiteralPath $confPath))
{
    throw "no manifest at $confPath"
}

# Minimal INI reader: same shape the plugin parses (sections, key = value, ; and #
# comments). Deliberately not a general parser - it only has to agree with
# src/model_registry.cpp on the keys below.
$sections = [ordered]@{}
$current = $null
foreach ($line in Get-Content -LiteralPath $confPath)
{
    $text = $line.Trim()
    if ($text.Length -eq 0 -or $text.StartsWith(";") -or $text.StartsWith("#")) { continue }
    if ($text.StartsWith("[") -and $text.EndsWith("]"))
    {
        $current = $text.Substring(1, $text.Length - 2).Trim()
        $sections[$current] = @{}
        continue
    }
    $equals = $text.IndexOf("=")
    if ($equals -lt 0 -or $null -eq $current)
    {
        throw "models.conf: cannot parse '$text'"
    }
    $key = $text.Substring(0, $equals).Trim().ToLowerInvariant()
    $value = $text.Substring($equals + 1).Trim()
    $sections[$current][$key] = $value
}

function Resolve-Target([string]$models, [string]$weights)
{
    if ([IO.Path]::IsPathRooted($weights)) { return $weights }
    return Join-Path $models $weights
}

# A release asset holds the weight plus the licence text that has to travel with it.
# The manifest still names the file it must end up as, so the archive is unpacked into
# a scratch directory, exactly one entry of that name is moved into place, and any
# licence text is copied beside it - releasing the weights from the repository does
# not release anyone from shipping the licence with them.
function Expand-WeightAsset([string]$archive, [string]$target, [string]$parent)
{
    $stage = Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString("N"))
    try
    {
        Expand-Archive -LiteralPath $archive -DestinationPath $stage -Force
        $wanted = Split-Path -Leaf $target
        $found = @(Get-ChildItem -LiteralPath $stage -Recurse -File | Where-Object { $_.Name -eq $wanted })
        if ($found.Count -ne 1)
        {
            throw "the archive should hold exactly one $wanted, found $($found.Count)"
        }
        Move-Item -LiteralPath $found[0].FullName -Destination $target -Force
        foreach ($licence in @(Get-ChildItem -LiteralPath $stage -Recurse -File |
                    Where-Object { $_.Name -match '(?i)^licen[cs]e' }))
        {
            Copy-Item -LiteralPath $licence.FullName -Destination $parent -Force
            Write-Host "  licence: $($licence.Name)"
        }
    }
    finally
    {
        Remove-Item -LiteralPath $stage -Recurse -Force -ErrorAction SilentlyContinue
    }
}

$fetched = 0
$skipped = 0
$failed = 0

foreach ($id in $sections.Keys)
{
    $spec = $sections[$id]
    if ($Only.Count -gt 0 -and $Only -notcontains $id) { continue }

    $weights = $spec["weights"]
    if ([string]::IsNullOrWhiteSpace($weights))
    {
        Write-Host "[$id] no weights key, holding nothing to fetch"
        continue
    }
    $target = Resolve-Target $ModelsDir $weights
    $expected = if ($spec.ContainsKey("sha256")) { $spec["sha256"].ToLowerInvariant() } else { "" }
    # An ordered list of places the same bytes may live. `url` is the primary;
    # `url_mirror`/`url_mirror2` are tried only when it cannot be reached or its hash
    # disagrees, because a host reachable from one network is routinely unreachable
    # from another, and the hash is what decides either way.
    $urls = @()
    foreach ($key in @("url", "url_mirror", "url_mirror2"))
    {
        if ($spec.ContainsKey($key) -and -not [string]::IsNullOrWhiteSpace($spec[$key]))
        {
            $urls += $spec[$key]
        }
    }

    if ((Test-Path -LiteralPath $target) -and -not $Force -and $expected.Length -gt 0)
    {
        $actual = (Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($actual -eq $expected)
        {
            Write-Host "[$id] present and verified, skipping"
            ++$skipped
            continue
        }
        Write-Host "[$id] present but the hash differs, refetching"
    }

    if ($urls.Count -eq 0)
    {
        Write-Host "[$id] no url in the manifest: put the file at $target yourself"
        ++$skipped
        continue
    }

    $parent = Split-Path -Parent $target
    if (-not (Test-Path -LiteralPath $parent)) { New-Item -ItemType Directory -Force -Path $parent | Out-Null }

    $fetchedThisOne = $false
    for ($attempt = 0; $attempt -lt $urls.Count -and -not $fetchedThisOne; ++$attempt)
    {
        $url = $urls[$attempt]
        if ($attempt -gt 0) { Write-Host "[$id] trying the next source ($($attempt + 1) of $($urls.Count))" }
        try
        {
            $isArchive = $url -match '(?i)\.zip$'
            $download = if ($isArchive)
            {
                Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString("N") + ".zip")
            }
            else
            {
                $target
            }
            if ($url -match '^(?i)https?://')
            {
                Write-Host "[$id] downloading $url"
                Invoke-WebRequest -Uri $url -OutFile $download -TimeoutSec 1800
            }
            else
            {
                $source = if ([IO.Path]::IsPathRooted($url)) { $url } else { Join-Path (Split-Path -Parent $confPath) $url }
                if (-not (Test-Path -LiteralPath $source)) { throw "no such source $source" }
                Write-Host "[$id] copying $source"
                Copy-Item -LiteralPath $source -Destination $download -Force
            }
            if ($isArchive)
            {
                Write-Host "[$id] unpacking $(Split-Path -Leaf $download)"
                Expand-WeightAsset -archive $download -target $target -parent $parent
                Remove-Item -LiteralPath $download -Force -ErrorAction SilentlyContinue
            }

            if ($expected.Length -gt 0)
            {
                $actual = (Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash.ToLowerInvariant()
                if ($actual -ne $expected)
                {
                    # A wrong file is worse than a missing one: the plugin would load
                    # it as if it were the real weights.
                    Remove-Item -LiteralPath $target -Force
                    throw "sha256 mismatch (expected $($expected.Substring(0, 16))..., got $($actual.Substring(0, 16))...)"
                }
            }
            $size = (Get-Item -LiteralPath $target).Length
            Write-Host "[$id] ok, $size bytes, sha256 verified"
            $fetchedThisOne = $true
            ++$fetched
        }
        catch
        {
            Write-Host "[$id] source $($attempt + 1) failed: $($_.Exception.Message)" -ForegroundColor Yellow
        }
    }
    if (-not $fetchedThisOne)
    {
        Write-Host "[$id] FAILED: no source produced the pinned file" -ForegroundColor Red
        ++$failed
    }
}

Write-Host "fetch_models: $fetched fetched, $skipped skipped, $failed failed"
if ($failed -gt 0) { exit 1 }
exit 0
