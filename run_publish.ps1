param(
    [switch]$PushSite = $false,
    [int]$Samples = 30
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$siteDir = Join-Path $PSScriptRoot "site-repo"
$argsList = @("run", "--no-editable", "python", "predict.py", "--config", "config/universe.json", "--output", "output/forecasts.json", "--samples", "$Samples")

if (Test-Path $siteDir) {
    $argsList += @("--site-repo", $siteDir)
    if ($PushSite) {
        $argsList += "--git-push-site"
    }
}

Write-Host "[Kronos-KR] Starting Korean market Monte Carlo inference..." -ForegroundColor Cyan
& uv @argsList
