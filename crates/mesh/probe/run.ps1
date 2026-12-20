$ErrorActionPreference = "Stop"
Push-Location $PSScriptRoot
try {
    $env:CARGO_TARGET_DIR = 'C:\t\cargo-targets\esp'
    $env:CARGO_BUILD_BUILD_DIR = $env:CARGO_TARGET_DIR
    cargo build -p mesh-lexical-wasm --release --locked --target wasm32-unknown-unknown
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    node run.mjs (Join-Path $env:CARGO_TARGET_DIR 'wasm32-unknown-unknown\release\mesh_lexical_wasm.wasm')
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
    Pop-Location
}
