<#
.SYNOPSIS
  Installs VisionLab: creates a Python virtual environment OUTSIDE OneDrive, installs a CUDA build of PyTorch
  (RTX 50-series / Blackwell needs CUDA >= 12.8), then all other dependencies, verifies the GPU and writes
  VS Code settings + a desktop shortcut.

.PARAMETER VenvPath   Where to create the environment (default: %LOCALAPPDATA%\VisionLab\venv)
.PARAMETER Cuda       PyTorch CUDA wheel index: cu130 (default, driver >= 580), cu128, or cpu
.PARAMETER NoShortcut Skip creating the desktop shortcut

  Run from the repository root:  powershell -ExecutionPolicy Bypass -File scripts\install.ps1
#>
param(
    [string]$VenvPath = "$env:LOCALAPPDATA\VisionLab\venv",
    [ValidateSet("cu130", "cu128", "cpu")][string]$Cuda = "cu130",
    [switch]$NoShortcut
)
$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent $PSScriptRoot
Set-Location $Repo
Write-Host "== VisionLab installer ==" -ForegroundColor Cyan
Write-Host "Repository : $Repo"
Write-Host "Virtual env: $VenvPath"

# 1. find a compatible Python (3.11 - 3.13)
$py = $null
foreach ($v in @("3.12", "3.11", "3.13")) {
    try { $p = (& py "-$v" -c "import sys; print(sys.executable)" 2>$null); if ($LASTEXITCODE -eq 0 -and $p) { $py = $p.Trim(); break } } catch {}
}
if (-not $py) {
    $cand = (Get-Command python -ErrorAction SilentlyContinue).Source
    if ($cand) {
        $ver = & $cand -c "import sys; print('%d.%d' % sys.version_info[:2])"
        if ($ver -in @("3.11", "3.12", "3.13")) { $py = $cand }
    }
}
if (-not $py) { throw "Python 3.11-3.13 (64-bit) was not found. Install it from https://www.python.org/downloads/ and re-run." }
Write-Host "Python     : $py"

# 2. virtual environment
if (-not (Test-Path "$VenvPath\Scripts\python.exe")) {
    New-Item -ItemType Directory -Force (Split-Path $VenvPath) | Out-Null
    & $py -m venv $VenvPath
}
$vpy = "$VenvPath\Scripts\python.exe"
& $vpy -m pip install --upgrade pip wheel --quiet

# 3. PyTorch (CUDA build)
$torchVer = "2.14.1"
if ($Cuda -eq "cpu") {
    & $vpy -m pip install "torch==$torchVer" torchvision --index-url https://download.pytorch.org/whl/cpu
} else {
    & $vpy -m pip install "torch==$torchVer" torchvision --index-url "https://download.pytorch.org/whl/$Cuda"
}
if ($LASTEXITCODE -ne 0) { throw "PyTorch installation failed." }
$tv = (& $vpy -c "import torch, torchvision; print(torch.__version__ + '|' + torchvision.__version__)").Trim().Split("|")
$constraints = Join-Path $env:TEMP "visionlab_constraints.txt"
Set-Content -Path $constraints -Value "torch==$($tv[0])`ntorchvision==$($tv[1])" -Encoding ascii

# 4. everything else (torch pinned so nothing swaps it for a CPU build)
& $vpy -m pip install -r requirements.txt -c $constraints
if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed." }
# some packages pull the CPU-only onnxruntime, which shadows onnxruntime-gpu: keep only the GPU build
& $vpy -m pip uninstall -y onnxruntime 2>$null | Out-Null
& $vpy -m pip install --no-deps --force-reinstall "onnxruntime-gpu==1.32.0" --quiet

# 5. verify
Write-Host "`n== Environment check ==" -ForegroundColor Cyan
& $vpy -m visionlab --headless-check

# 6. VS Code settings (interpreter outside the repo)
$vs = Join-Path $Repo ".vscode"
New-Item -ItemType Directory -Force $vs | Out-Null
$settings = @{ "python.defaultInterpreterPath" = $vpy; "python.testing.pytestEnabled" = $true; "python.testing.pytestArgs" = @("tests") } | ConvertTo-Json
Set-Content -Path (Join-Path $vs "settings.json") -Value $settings -Encoding utf8

# 7. desktop shortcut
if (-not $NoShortcut) {
    $shell = New-Object -ComObject WScript.Shell
    # Desktop + Start menu (so Windows search finds "VisionLab")
    foreach ($dir in @([Environment]::GetFolderPath("Desktop"), [Environment]::GetFolderPath("Programs"))) {
        $lnk = Join-Path $dir "VisionLab.lnk"
        $sc = $shell.CreateShortcut($lnk)
        $sc.TargetPath = "$VenvPath\Scripts\pythonw.exe"
        $sc.Arguments = "-m visionlab"
        $sc.WorkingDirectory = $Repo
        $sc.IconLocation = (Join-Path $Repo "visionlab\ui\assets\visionlab.ico") + ",0"
        $sc.Description = "VisionLab computer vision workstation"
        $sc.Save()
        Write-Host "Shortcut: $lnk"
    }
}
Write-Host "`nDone. Launch with VisionLab.bat (or the desktop shortcut)." -ForegroundColor Green
