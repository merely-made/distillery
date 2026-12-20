param(
    [int]$Port = 8732,
    [string]$TargetDir = 'C:\t\cargo-targets\esp',
    [string]$WasmBindgen = 'wasm-bindgen',
    [switch]$NoServe
)

$ErrorActionPreference = 'Stop'
$probeRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$distilleryRoot = (Resolve-Path (Join-Path $probeRoot '..\..\..')).Path
. (Join-Path $distilleryRoot 'scripts\repo-toolchain.ps1')
Use-RepoToolchain -RepoRoot $distilleryRoot
$env:CARGO_TARGET_DIR = $TargetDir
$env:CARGO_BUILD_BUILD_DIR = $TargetDir
$env:DISTILLERY_PROBE_COMMIT = (git -C $distilleryRoot rev-parse HEAD).Trim()
$ownedStatus = git -C $distilleryRoot status --porcelain -- crates/distillery/probe
$env:DISTILLERY_PROBE_DIRTY = if ($ownedStatus) { 'true' } else { 'false' }

New-Item -ItemType Directory -Force -Path $TargetDir | Out-Null
$bindgenVersion = (& $WasmBindgen --version).Trim()
if ($bindgenVersion -ne 'wasm-bindgen 0.2.129') {
    throw "The probe requires wasm-bindgen CLI 0.2.129; got '$bindgenVersion'. Pass -WasmBindgen with the matching executable."
}
Push-Location $TargetDir
try {
    cargo build --manifest-path (Join-Path $probeRoot 'Cargo.toml') --config (Join-Path $probeRoot '.cargo\config.toml') --config "build.build-dir='$TargetDir'" --release --target wasm32-unknown-unknown
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
    Pop-Location
}

$wasm = Join-Path $TargetDir 'wasm32-unknown-unknown\release\distillery_model_probe.wasm'
$package = Join-Path $probeRoot 'web\pkg'
& $WasmBindgen --target web --out-dir $package $wasm
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$url = "http://localhost:$Port/crates/distillery/probe/web/"
Write-Host "Distillery model probe: $url"
if ($NoServe) { exit 0 }
Write-Host 'Press Ctrl+C to stop the server.'
python -m http.server $Port --directory $distilleryRoot
