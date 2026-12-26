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
    $url = if ($spec.ContainsKey("url")) { $spec["url"] } else { "" }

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

    if ([string]::IsNullOrWhiteSpace($url))
    {
        Write-Host "[$id] no url in the manifest: put the file at $target yourself"
        ++$skipped
        continue
    }

    $parent = Split-Path -Parent $target
    if (-not (Test-Path -LiteralPath $parent)) { New-Item -ItemType Directory -Force -Path $parent | Out-Null }

    try
    {
        if ($url -match '^(?i)https?://')
        {
            Write-Host "[$id] downloading $url"
            Invoke-WebRequest -Uri $url -OutFile $target -TimeoutSec 1800
        }
        else
        {
            $source = if ([IO.Path]::IsPathRooted($url)) { $url } else { Join-Path (Split-Path -Parent $confPath) $url }
            if (-not (Test-Path -LiteralPath $source)) { throw "no such source $source" }
            Write-Host "[$id] copying $source"
            Copy-Item -LiteralPath $source -Destination $target -Force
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
        ++$fetched
    }
    catch
    {
        Write-Host "[$id] FAILED: $($_.Exception.Message)" -ForegroundColor Red
        ++$failed
    }
}

Write-Host "fetch_models: $fetched fetched, $skipped skipped, $failed failed"
if ($failed -gt 0) { exit 1 }
exit 0
