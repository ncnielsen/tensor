# The GPU test on Windows with an NVIDIA card (CUDA backend): build the GPU crate and run its tests,
# every result compared with the processor's. One line in PowerShell starts it:
#
#   powershell -ExecutionPolicy Bypass -Command "irm https://raw.githubusercontent.com/ncnielsen/tensor/main/gpu/test_on_windows.ps1 -OutFile $env:TEMP\nr-test.ps1; & $env:TEMP\nr-test.ps1"
#
# It installs what is missing, with winget: the Rust toolchain (rustup) and Microsoft's C++ build
# tools, which Rust needs on Windows. From NVIDIA it fetches only the run-time compiler library
# (NVRTC 12.4, checksum verified) into the test folder: no CUDA toolkit, the graphics driver is not
# touched. The code goes to %USERPROFILE%\nr-test. Everything is logged to
# %USERPROFILE%\nr-test\windows_test_<time>.log; send that file back.
#
# Afterwards, to remove what it installed: "winget uninstall Rustlang.Rustup",
# "winget uninstall Microsoft.VisualStudio.2022.BuildTools", and delete %USERPROFILE%\nr-test.

# Script steps stop on errors; external programs report through their exit codes (cargo writes its
# progress to stderr, which must not count as an error).
$ErrorActionPreference = "Stop"
function Run { param([scriptblock]$b) $old = $ErrorActionPreference; $ErrorActionPreference = "Continue"; try { & $b 2>&1 | ForEach-Object { "$_" } } finally { $ErrorActionPreference = $old } }
$root = Join-Path $env:USERPROFILE "nr-test"
New-Item -ItemType Directory -Force -Path $root | Out-Null
$log = Join-Path $root ("windows_test_" + (Get-Date -Format "yyyyMMdd_HHmm") + ".log")
Start-Transcript -Path $log | Out-Null
function Step($t) { Write-Host ""; Write-Host "== $t" }
function Refresh-Path {
    $env:Path = [Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [Environment]::GetEnvironmentVariable("Path", "User") + ";" + (Join-Path $env:USERPROFILE ".cargo\bin")
}

try {
    Step "System"
    (Get-CimInstance Win32_OperatingSystem).Caption
    Run { nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv }

    Step "Microsoft C++ build tools"
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    $haveVc = (Test-Path $vswhere) -and (& $vswhere -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath)
    if (-not $haveVc) {
        Run { winget install --id Microsoft.VisualStudio.2022.BuildTools -e --accept-source-agreements --accept-package-agreements `
            --override "--quiet --wait --norestart --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended" }
    } else { "present" }

    Step "Rust"
    Refresh-Path
    if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
        Run { winget install --id Rustlang.Rustup -e --accept-source-agreements --accept-package-agreements }
        Refresh-Path
        Run { rustup default stable-msvc }
    }
    Run { cargo --version }

    Step "NVRTC 12.4 (NVIDIA's run-time compiler, from NVIDIA's redistributable archive)"
    $nvrtcDir = Join-Path $root "nvrtc"
    if (-not (Test-Path (Join-Path $nvrtcDir "bin"))) {
        $base = "https://developer.download.nvidia.com/compute/cuda/redist/"
        $index = Invoke-RestMethod ($base + "redistrib_12.4.1.json")
        $entry = $index.cuda_nvrtc."windows-x86_64"
        $zip = Join-Path $root "nvrtc.zip"
        Invoke-WebRequest ($base + $entry.relative_path) -OutFile $zip
        $sum = (Get-FileHash $zip -Algorithm SHA256).Hash.ToLower()
        if ($sum -ne $entry.sha256) { throw "NVRTC archive checksum mismatch: $sum" }
        Expand-Archive $zip -DestinationPath (Join-Path $root "nvrtc_unpack") -Force
        Move-Item (Get-ChildItem (Join-Path $root "nvrtc_unpack") -Directory | Select-Object -First 1).FullName $nvrtcDir
        Remove-Item $zip
    }
    $env:Path = (Join-Path $nvrtcDir "bin") + ";" + $env:Path
    Get-ChildItem (Join-Path $nvrtcDir "bin") -Filter "nvrtc*.dll" | ForEach-Object { $_.Name }

    Step "Code (the main branch from GitHub)"
    $src = Join-Path $root "tensor-main"
    if (Test-Path $src) { Remove-Item -Recurse -Force $src }
    $zip = Join-Path $root "main.zip"
    Invoke-WebRequest "https://github.com/ncnielsen/tensor/archive/refs/heads/main.zip" -OutFile $zip
    Expand-Archive $zip -DestinationPath $root -Force
    Remove-Item $zip
    Set-Location $src

    Step "Build and test with the CUDA backend (a missing GPU is an error, not a skip)"
    $env:NR_REQUIRE_GPU = "1"
    $start = Get-Date
    Run { cargo test --release -p numerical-relativity-gpu -- --nocapture }
    $status = $LASTEXITCODE
    "cargo test exit status $status after {0:N0} s" -f ((Get-Date) - $start).TotalSeconds
} catch {
    "ERROR: $_"
    $status = 1
} finally {
    Stop-Transcript | Out-Null
}

Write-Host ""
Write-Host "== Summary"
Select-String -Path $log -Pattern "^GP|^test result|panicked|ERROR" | ForEach-Object { $_.Line } | Select-Object -First 80
Write-Host ""
Write-Host "Log: $log (please send this file)"
exit $status
