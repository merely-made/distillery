function Use-RepoToolchain {
    param([Parameter(Mandatory)][string]$RepoRoot)
    $file = Join-Path $RepoRoot 'rust-toolchain.toml'
    $match = [regex]::Match((Get-Content -Raw -LiteralPath $file), '(?m)^\s*channel\s*=\s*"([^"]+)"')
    if (-not $match.Success) { throw "No toolchain channel in $file." }
    $channel = $match.Groups[1].Value
    $env:RUSTUP_AUTO_INSTALL = '0'
    $installed = @(rustup toolchain list | ForEach-Object { ($_ -split '\s+')[0] })
    if (-not ($installed | Where-Object { $_ -eq $channel -or $_ -like "$channel-*" })) {
        throw "The repository pins Rust $channel ($file), which is not installed. Install it with rustup; this runner does not fall back to another toolchain."
    }
    $env:RUSTUP_TOOLCHAIN = $channel
    $version = (rustc --version | Out-String).Trim()
    if ($LASTEXITCODE -ne 0 -or -not $version) { throw "rustc from toolchain $channel did not run." }
    Write-Host "toolchain: $channel ($version)"
}
