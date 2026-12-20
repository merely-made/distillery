param(
    [int]$Port = 8734,
    [string]$TargetDir = 'C:\t\cargo-targets\esp',
    [string]$WasmBindgen = 'wasm-bindgen',
    [switch]$NoServe
)

$ErrorActionPreference = 'Stop'
$reproRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$distilleryRoot = (Resolve-Path (Join-Path $reproRoot '..\..\..\..\..')).Path
. (Join-Path $distilleryRoot 'scripts\repo-toolchain.ps1')
Use-RepoToolchain -RepoRoot $distilleryRoot
$env:CARGO_TARGET_DIR = $TargetDir
$env:CARGO_BUILD_BUILD_DIR = $TargetDir

New-Item -ItemType Directory -Force -Path $TargetDir | Out-Null
$bindgenVersion = (& $WasmBindgen --version).Trim()
if ($bindgenVersion -ne 'wasm-bindgen 0.2.129') {
    throw "The repro requires wasm-bindgen CLI 0.2.129; got '$bindgenVersion'."
}
Push-Location $TargetDir
try {
    cargo build --manifest-path (Join-Path $reproRoot 'Cargo.toml') --config (Join-Path $reproRoot '.cargo\config.toml') --config "build.build-dir='$TargetDir'" --release --target wasm32-unknown-unknown
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
    Pop-Location
}

$wasm = Join-Path $TargetDir 'wasm32-unknown-unknown\release\burn_browser_embedding_repro.wasm'
$package = Join-Path $reproRoot 'web\pkg'
& $WasmBindgen --target web --out-dir $package $wasm
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$url = "http://localhost:$Port/"
Write-Host "Burn browser embedding repro: $url"
if ($NoServe) { exit 0 }
Write-Host 'Press Ctrl+C to stop the server.'
python -m http.server $Port --directory $reproRoot\web
