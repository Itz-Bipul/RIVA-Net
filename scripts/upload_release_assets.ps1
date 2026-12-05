param(
    [Parameter(Mandatory=$true)][string]$Repository,
    [Parameter(Mandatory=$true)][string]$AssetsDirectory,
    [string]$Tag = 'v1.0.0'
)
$ErrorActionPreference = 'Stop'
if ($Repository -notmatch '^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$') { throw 'Use OWNER/REPOSITORY' }
$ResolvedAssets = (Resolve-Path -LiteralPath $AssetsDirectory).Path
$ManifestPath = Join-Path $PSScriptRoot '..\config\checkpoint_manifest.json'
$Manifest = Get-Content -LiteralPath $ManifestPath -Raw | ConvertFrom-Json
& gh release view $Tag --repo $Repository | Out-Null
if ($LASTEXITCODE -ne 0) { throw 'Create the GitHub release first, then rerun this uploader.' }
foreach ($Entry in $Manifest.files) {
    $AssetPath = Join-Path $ResolvedAssets $Entry.asset
    if (-not (Test-Path -LiteralPath $AssetPath)) { throw "Missing asset: $($Entry.asset)" }
    $ActualHash = (Get-FileHash -LiteralPath $AssetPath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($ActualHash -ne $Entry.sha256) { throw "Hash mismatch: $($Entry.asset)" }
    & gh release upload $Tag $AssetPath --repo $Repository
    if ($LASTEXITCODE -ne 0) { throw "Upload stopped at $($Entry.asset); check the release before retrying." }
}
# Optional reading/export archives are uploaded after the frozen checkpoints.
foreach ($AssetPath in Get-ChildItem -LiteralPath $ResolvedAssets -File | Where-Object { $_.Extension -ne '.pt' -and $_.Extension -ne '.partial' }) {
    & gh release upload $Tag $AssetPath.FullName --repo $Repository
    if ($LASTEXITCODE -ne 0) { throw "Optional asset upload failed: $($AssetPath.Name)" }
}
