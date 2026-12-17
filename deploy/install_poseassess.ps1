<#
.SYNOPSIS
  PoseAssess one-click installer for Windows 10/11 (64-bit).

.DESCRIPTION
  Run it from the folder that holds the PoseAssess code (downloaded from GitHub):
      deploy\install_poseassess.bat
  Everything is installed INSIDE that folder (nothing system-wide, no admin rights):
      .tools\uv\        the uv package manager (downloaded from GitHub)
      .tools\python\    a private Python 3.11
      .venv\            all Python packages (versions pinned in requirements-portable.txt)
  The 2D pose models go into %USERPROFILE%\.cache\rtmlib (rtmlib's own model folder).
  At the end a desktop shortcut "PoseAssess" is created (it runs PoseAssess.bat).
  Running the installer again repairs / updates the installation.

.PARAMETER Gpu
  auto (default): DirectML when an NVIDIA / AMD / Intel Arc graphics card is found, else CPU.
  dml:  onnxruntime-directml (any DirectX 12 GPU, nothing else to install).
  cuda: onnxruntime-gpu + NVIDIA CUDA 13 / cuDNN pip packages (NVIDIA only, ~2 GB more,
        driver 580 or newer). Usually not needed: DirectML already uses the NVIDIA GPU.
  cpu:  plain onnxruntime.

.PARAMETER Models
  Pose model tiers to download: fast, medium, accurate, latest (comma-separated) or all.

.EXAMPLE
  deploy\install_poseassess.bat -Gpu cpu -Models fast,medium
#>
[CmdletBinding()]
param(
    [ValidateSet('auto', 'dml', 'cuda', 'cpu')]
    [string]$Gpu = 'auto',
    [string]$Models = 'fast,medium,accurate,latest',
    [switch]$Recreate,
    [switch]$SkipModels,
    [switch]$NoShortcut
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'   # Invoke-WebRequest is very slow with a progress bar (PS 5.1)
try {
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
} catch { }

$PythonVersion = '3.11'
$OrtDirectML = @('onnxruntime-directml==1.24.4', 'sympy==1.14.0', 'mpmath==1.3.0')
$OrtCuda = 'onnxruntime-gpu[cuda,cudnn]==1.32.0'
$UvVersion = '0.13.17'
$UvUrl = "https://github.com/astral-sh/uv/releases/download/$UvVersion/uv-x86_64-pc-windows-msvc.zip"

$Root = Split-Path -Parent $PSScriptRoot
$Tools = Join-Path $Root '.tools'
$Venv = Join-Path $Root '.venv'
$VenvPy = Join-Path $Venv 'Scripts\python.exe'
$LogFile = Join-Path $Root 'install.log'
$TotalSteps = 7

# The real (not junction) folder of the private Python in .tools\python, or $null.
function Find-BasePython {
    $dir = Join-Path $Tools 'python'
    if (-not (Test-Path $dir)) { return $null }
    Get-ChildItem -Path $dir -Directory -Filter "cpython-$PythonVersion*" |
        Where-Object { -not ($_.Attributes -band [IO.FileAttributes]::ReparsePoint) } |
        ForEach-Object { Join-Path $_.FullName 'python.exe' } |
        Where-Object { Test-Path $_ } |
        Select-Object -Last 1
}

function Write-Step([int]$n, [string]$text) {
    Write-Host ''
    Write-Host ("[{0}/{1}] {2}" -f $n, $TotalSteps, $text) -ForegroundColor Cyan
}

function Stop-Install([string]$text) {
    Write-Host ''
    Write-Host "[ERROR] $text" -ForegroundColor Red
    Write-Host "Log file: $LogFile"
    try { Stop-Transcript | Out-Null } catch { }
    exit 1
}

# Run a native program; stderr is not turned into PowerShell errors, the exit code is checked.
function Invoke-Native([string]$what, [string]$exe, [string[]]$arguments) {
    $old = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & $exe @arguments
        $code = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $old
    }
    if ($code -ne 0) { Stop-Install "$what failed (exit code $code)." }
}

try { Start-Transcript -Path $LogFile -Force | Out-Null } catch { }

Write-Host '============================================================'
Write-Host ' PoseAssess installer'
Write-Host " Folder: $Root"
Write-Host '============================================================'

# ---------------------------------------------------------------- 1. checks
Write-Step 1 'Checking this PC and the PoseAssess folder'
if (-not [Environment]::Is64BitOperatingSystem) { Stop-Install 'PoseAssess needs 64-bit Windows.' }
if ([Environment]::OSVersion.Version.Major -lt 10) { Stop-Install 'PoseAssess needs Windows 10 or 11.' }
$req = Join-Path $Root 'requirements-portable.txt'
if (-not (Test-Path (Join-Path $Root 'poseassess\gui\__main__.py')) -or -not (Test-Path $req)) {
    Stop-Install "This folder does not contain the PoseAssess code ($Root). Extract the whole ZIP from GitHub and run deploy\install_poseassess.bat from there."
}
$drive = Get-PSDrive -Name ($Root.Substring(0, 1)) -ErrorAction SilentlyContinue
if ($drive -and $drive.Free -and $drive.Free -lt 6GB) {
    Write-Host ("Warning: only {0:N1} GB free on drive {1}: (about 4-6 GB are needed)." -f ($drive.Free / 1GB), $drive.Name) -ForegroundColor Yellow
}
$gpuNames = @()
try { $gpuNames = @(Get-CimInstance -ClassName Win32_VideoController | ForEach-Object { $_.Name }) } catch { }
Write-Host ('Graphics: ' + ($(if ($gpuNames.Count) { $gpuNames -join '; ' } else { 'unknown' })))
if ($Gpu -eq 'auto') {
    if (@($gpuNames | Where-Object { $_ -match 'NVIDIA|GeForce|Quadro|RTX|Radeon|AMD|Intel\(R\) Arc' }).Count -gt 0) {
        $Gpu = 'dml'
    } else {
        $Gpu = 'cpu'
    }
}
Write-Host "Pose model acceleration: $Gpu"

# ---------------------------------------------------------------- 2. uv
Write-Step 2 "Getting the uv package manager ($UvVersion)"
$uvDir = Join-Path $Tools "uv-$UvVersion"
$uv = $null
if (Test-Path $uvDir) { $uv = Get-ChildItem -Path $uvDir -Recurse -Filter 'uv.exe' -ErrorAction SilentlyContinue | Select-Object -First 1 }
if (-not $uv) {
    New-Item -ItemType Directory -Force -Path $uvDir | Out-Null
    $zip = Join-Path $Tools 'uv.zip'
    try {
        Invoke-WebRequest -UseBasicParsing -Uri $UvUrl -OutFile $zip
        Expand-Archive -Path $zip -DestinationPath $uvDir -Force
    } catch {
        Stop-Install "Cannot download uv from $UvUrl ($($_.Exception.Message)). Check the internet connection / proxy."
    } finally {
        Remove-Item -Path $zip -ErrorAction SilentlyContinue
    }
    $uv = Get-ChildItem -Path $uvDir -Recurse -Filter 'uv.exe' | Select-Object -First 1
    if (-not $uv) { Stop-Install 'uv.exe not found in the downloaded archive.' }
}
$uv = $uv.FullName
Write-Host "uv: $uv"
$env:UV_PYTHON_INSTALL_DIR = Join-Path $Tools 'python'
$env:UV_PYTHON_PREFERENCE = 'only-managed'
$env:UV_LINK_MODE = 'copy'
$env:UV_CACHE_DIR = Join-Path $Tools 'uv-cache'   # downloads stay inside this folder too

# ---------------------------------------------------------------- 3. Python
Write-Step 3 "Installing a private Python $PythonVersion (in .tools\python)"
# --no-bin / --no-registry: nothing outside this folder (no python.exe on PATH, no registry entry).
Invoke-Native 'Installing Python' $uv @('python', 'install', $PythonVersion, '--no-bin', '--no-registry')
$basePy = Find-BasePython
if (-not $basePy) { Stop-Install 'The private Python was not found in .tools\python.' }
Write-Host "Python: $basePy"
if ((Test-Path $Venv) -and ($Recreate -or -not (Test-Path $VenvPy))) {
    Write-Host 'Removing the old environment (.venv)...'
    Remove-Item -Recurse -Force -Path $Venv
}
if (Test-Path $VenvPy) {
    # Folder moved or copied since the last run: point .venv at .tools\python again.
    Invoke-Native 'Repairing the environment path' $basePy @('-I', (Join-Path $PSScriptRoot 'fix_venv.py'))
} else {
    Invoke-Native 'Creating the environment' $uv @('venv', '--python', $basePy, $Venv)
}

# ---------------------------------------------------------------- 4. packages
Write-Step 4 'Installing the Python packages (first time: a few minutes, ~2 GB)'
# requirements-portable.txt is a complete, pinned list (pip freeze of the portable bundle):
# install it without dependency resolution, which would pull opencv-python next to
# opencv-contrib-python (two cv2 packages break each other) and plain onnxruntime.
$reqLines = Get-Content -Path $req | Where-Object { $_ -match '\S' -and $_ -notmatch '^\s*#' }
if ($Gpu -ne 'cpu') { $reqLines = $reqLines | Where-Object { $_ -notmatch '^\s*onnxruntime\s*==' } }
$reqFile = Join-Path $Tools 'requirements-install.txt'
New-Item -ItemType Directory -Force -Path $Tools | Out-Null
Set-Content -Path $reqFile -Value $reqLines -Encoding ASCII
Invoke-Native 'Installing the packages' $uv @('pip', 'install', '--python', $VenvPy, '--no-deps', '-r', $reqFile)
if ($Gpu -eq 'dml') {
    Invoke-Native 'Installing onnxruntime-directml' $uv (@('pip', 'install', '--python', $VenvPy, '--no-deps') + $OrtDirectML)
    Invoke-Native 'Removing CPU-only onnxruntime' $uv @('pip', 'uninstall', '--python', $VenvPy, 'onnxruntime', 'onnxruntime-gpu')
} elseif ($Gpu -eq 'cuda') {
    Invoke-Native 'Installing onnxruntime-gpu (CUDA)' $uv @('pip', 'install', '--python', $VenvPy, $OrtCuda)
    Invoke-Native 'Removing CPU-only onnxruntime' $uv @('pip', 'uninstall', '--python', $VenvPy, 'onnxruntime', 'onnxruntime-directml')
} else {
    Invoke-Native 'Removing GPU onnxruntime variants' $uv @('pip', 'uninstall', '--python', $VenvPy, 'onnxruntime-directml', 'onnxruntime-gpu')
}
# The packages are copied into .venv, so the ~2 GB download cache is no longer needed
# (a later run only downloads packages whose pinned version changed).
Invoke-Native 'Cleaning the download cache' $uv @('cache', 'clean')

# ---------------------------------------------------------------- 5. check
Write-Step 5 'Checking the installation'
$check = @'
import os, sys
root, gpu = sys.argv[1], sys.argv[2]
sys.path.insert(0, root)
os.environ.setdefault("MPLBACKEND", "Agg")
import cv2, numpy, onnxruntime as ort, rtmlib, PySide6, Pose2Sim
print("Python", sys.version.split()[0], "| OpenCV", cv2.__version__,
      "| ChArUco:", hasattr(cv2.aruco, "CharucoDetector"), "| numpy", numpy.__version__)
providers = ort.get_available_providers()
print("onnxruntime", ort.__version__, "providers:", ", ".join(providers))
want = {"dml": "DmlExecutionProvider", "cuda": "CUDAExecutionProvider"}.get(gpu)
if want and want not in providers:
    sys.exit("onnxruntime has no " + want)
try:
    import opensim
    print("OpenSim", opensim.__version__)
except Exception as e:
    print("OpenSim not available (only the IK step needs it):", e)
import poseassess.gui.app  # every GUI page imports cleanly
print("PoseAssess GUI modules ok")
'@
$checkFile = Join-Path $Tools 'check_install.py'
Set-Content -Path $checkFile -Value $check -Encoding ASCII
Invoke-Native 'The import check' $VenvPy @($checkFile, $Root, $Gpu)

# ---------------------------------------------------------------- 6. models
Write-Step 6 "Downloading the pose models ($Models)"
if ($SkipModels) {
    Write-Host 'Skipped (-SkipModels). PoseAssess downloads a model the first time it is used.'
} else {
    $old = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    & $VenvPy (Join-Path $PSScriptRoot 'download_models.py') '--tiers' $Models
    $modelCode = $LASTEXITCODE
    $ErrorActionPreference = $old
    if ($modelCode -ne 0) {
        Write-Host 'Some models could not be downloaded (see above). The installation is still usable; run the installer again later to retry.' -ForegroundColor Yellow
    }
}

# ---------------------------------------------------------------- 7. shortcut
Write-Step 7 'Creating the desktop shortcut'
$launcher = Join-Path $Root 'PoseAssess.bat'
if ($NoShortcut) {
    Write-Host 'Skipped (-NoShortcut).'
} else {
    try {
        $desktop = [Environment]::GetFolderPath('Desktop')
        $shell = New-Object -ComObject WScript.Shell
        $lnk = $shell.CreateShortcut((Join-Path $desktop 'PoseAssess.lnk'))
        $lnk.TargetPath = $launcher
        $lnk.WorkingDirectory = $Root
        $lnk.Description = 'PoseAssess - markerless motion capture'
        $lnk.IconLocation = "$env:SystemRoot\System32\shell32.dll,137"
        $lnk.Save()
        Write-Host "Shortcut: $(Join-Path $desktop 'PoseAssess.lnk')"
    } catch {
        Write-Host "Could not create the shortcut ($($_.Exception.Message)). Start PoseAssess with $launcher" -ForegroundColor Yellow
    }
}

Write-Host ''
Write-Host '============================================================' -ForegroundColor Green
Write-Host ' PoseAssess is installed.' -ForegroundColor Green
Write-Host " Start it with the desktop shortcut or $launcher" -ForegroundColor Green
Write-Host '============================================================' -ForegroundColor Green
try { Stop-Transcript | Out-Null } catch { }
exit 0
