param(
    [ValidateSet("Ensure", "SyncPaths", "GetSubstDrive")]
    [string]$Action = "Ensure"
)

$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$RootDir = $PSScriptRoot
$VenvDir = Join-Path $RootDir ".venv"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"
$PortableDir = Join-Path $RootDir ".python_portable"
$PortablePython = Join-Path $PortableDir "python.exe"
$ReqFile = Join-Path $RootDir "requirements_all.txt"

$EmbedUrl = "https://www.python.org/ftp/python/3.11.9/python-3.11.9-embed-amd64.zip"
$GetPipUrl = "https://bootstrap.pypa.io/get-pip.py"

function Sync-YoloPaths {
    $yoloRoot = Join-Path $RootDir "yolo_morse_hand\yolo_morse_hand"
    $dataYaml = Join-Path $yoloRoot "dataset\data.yaml"
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)

    if (Test-Path -LiteralPath $dataYaml) {
        $datasetPath = (Join-Path $yoloRoot "dataset").Replace("\", "/")
        $lines = [System.IO.File]::ReadAllLines($dataYaml, $utf8NoBom)
        $updated = $false
        for ($i = 0; $i -lt $lines.Count; $i++) {
            if ($lines[$i] -match '^\s*path\s*:') {
                $lines[$i] = "path: $datasetPath"
                $updated = $true
                break
            }
        }
        if (-not $updated) {
            $lines = @("path: $datasetPath") + $lines
        }
        [System.IO.File]::WriteAllLines($dataYaml, $lines, $utf8NoBom)
    }

    $ultSettings = Join-Path $yoloRoot "Ultralytics\settings.json"
    if (Test-Path -LiteralPath $ultSettings) {
        $raw = [System.IO.File]::ReadAllText($ultSettings, $utf8NoBom)
        $obj = $raw | ConvertFrom-Json
        $targetDir = Join-Path $yoloRoot "datasets"
        if ($obj.datasets_dir -ne $targetDir) {
            $obj.datasets_dir = $targetDir
            $json = $obj | ConvertTo-Json -Depth 10
            [System.IO.File]::WriteAllText($ultSettings, $json, $utf8NoBom)
        }
    }
}

function Test-VcRuntime {
    $sys32 = Join-Path $env:SystemRoot "System32"
    $dll1 = Join-Path $sys32 "vcruntime140.dll"
    $dll2 = Join-Path $sys32 "vcruntime140_1.dll"
    if (-not (Test-Path -LiteralPath $dll1) -or -not (Test-Path -LiteralPath $dll2)) {
        Write-Host "[CANH BAO] Khong tim thay Microsoft Visual C++ Redistributable (vcruntime140.dll)." -ForegroundColor Yellow
        Write-Host "Neu PyTorch/OpenCV/MediaPipe loi DLL, hay tai ban x64 tai:" -ForegroundColor Yellow
        Write-Host "  https://aka.ms/vs/17/release/vc_redist.x64.exe" -ForegroundColor Yellow
    }
}

function Test-EnvPackages {
    param([string]$PythonExe)
    if (-not (Test-Path -LiteralPath $PythonExe)) { return $false }
    $code = "import sys, numpy, google.protobuf, cv2, mediapipe, torch, torchvision, ultralytics, PySide6, sklearn, matplotlib, yaml; sys.exit(0 if int(numpy.__version__.split('.')[0]) < 2 and int(google.protobuf.__version__.split('.')[0]) < 5 else 1)"
    try {
        & $PythonExe -c $code *> $null
        return ($LASTEXITCODE -eq 0)
    } catch {
        return $false
    }
}

function Test-CompatibleSystemPython {
    param([string]$ExePath, [string[]]$PrefixArgs = @())
    if (-not $ExePath) { return $false }
    if ($ExePath -match '\\WindowsApps\\') { return $false }
    try {
        $probe = "import sys, struct; ok = (3,10) <= sys.version_info[:2] <= (3,12) and struct.calcsize('P')*8 == 64; print(sys.executable if ok else '')"
        $out = & $ExePath @PrefixArgs -c $probe 2>$null
        if ($LASTEXITCODE -eq 0 -and $out) {
            $resolved = ($out | Select-Object -Last 1).Trim()
            if ($resolved -and (Test-Path -LiteralPath $resolved) -and ($resolved -notmatch '\\WindowsApps\\')) {
                return $resolved
            }
        }
    } catch {
        return $null
    }
    return $null
}

function Find-SystemPython {
    # 1. Windows Python launcher (py.exe)
    $pyCmd = Get-Command py -ErrorAction SilentlyContinue
    if ($pyCmd) {
        foreach ($ver in @("-3.11", "-3.12", "-3.10")) {
            $found = Test-CompatibleSystemPython -ExePath $pyCmd.Source -PrefixArgs @($ver)
            if ($found) { return $found }
        }
    }

    # 2. python / python3 on PATH (excluding WindowsApps stub)
    foreach ($name in @("python", "python3")) {
        $cmds = @(Get-Command $name -All -ErrorAction SilentlyContinue)
        foreach ($cmd in $cmds) {
            $found = Test-CompatibleSystemPython -ExePath $cmd.Source
            if ($found) { return $found }
        }
    }

    # 3. Common per-user and system install locations
    $candidates = @(
        (Join-Path $env:LOCALAPPDATA "Programs\Python\Python311\python.exe"),
        (Join-Path $env:LOCALAPPDATA "Programs\Python\Python312\python.exe"),
        (Join-Path $env:LOCALAPPDATA "Programs\Python\Python310\python.exe"),
        "C:\Python311\python.exe",
        "C:\Python312\python.exe",
        "C:\Python310\python.exe"
    )
    foreach ($cand in $candidates) {
        if (Test-Path -LiteralPath $cand) {
            $found = Test-CompatibleSystemPython -ExePath $cand
            if ($found) { return $found }
        }
    }
    return $null
}

function Install-PortablePython {
    Write-Host "[SETUP] Khong tim thay Python 3.10-3.12 (64-bit). Dang tai Python 3.11.9 Portable..." -ForegroundColor Cyan
    if (Test-Path -LiteralPath $PortableDir) {
        Remove-Item -LiteralPath $PortableDir -Recurse -Force
    }
    New-Item -ItemType Directory -Path $PortableDir -Force | Out-Null

    $zipPath = Join-Path $env:TEMP ("python-3.11.9-embed-" + [guid]::NewGuid().ToString("N") + ".zip")
    $getPipPath = Join-Path $env:TEMP ("get-pip-" + [guid]::NewGuid().ToString("N") + ".py")
    try {
        Invoke-WebRequest -Uri $EmbedUrl -OutFile $zipPath -UseBasicParsing
        Expand-Archive -LiteralPath $zipPath -DestinationPath $PortableDir -Force

        $pthFile = Join-Path $PortableDir "python311._pth"
        $pthLines = @(
            "python311.zip",
            ".",
            "Lib\site-packages",
            "import site"
        )
        $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
        [System.IO.File]::WriteAllLines($pthFile, $pthLines, $utf8NoBom)

        Write-Host "[SETUP] Dang cai dat pip cho Python Portable..." -ForegroundColor Cyan
        Invoke-WebRequest -Uri $GetPipUrl -OutFile $getPipPath -UseBasicParsing
        & $PortablePython $getPipPath --no-warn-script-location
        if ($LASTEXITCODE -ne 0) {
            throw "Cai dat pip cho Python Portable that bai (exit $LASTEXITCODE)."
        }
    } finally {
        Remove-Item -LiteralPath $zipPath -Force -ErrorAction SilentlyContinue
        Remove-Item -LiteralPath $getPipPath -Force -ErrorAction SilentlyContinue
    }
}

function Install-Dependencies {
    param([string]$PythonExe)
    Write-Host "[SETUP] Dang cap nhat pip..." -ForegroundColor Cyan
    & $PythonExe -m pip install --upgrade pip --no-warn-script-location
    if ($LASTEXITCODE -ne 0) {
        throw "Khong the cap nhat pip."
    }

    Write-Host "[SETUP] Dang cai PyTorch / TorchVision ban CPU (co the mat 1-3 phut lan dau)..." -ForegroundColor Cyan
    & $PythonExe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu --no-warn-script-location
    if ($LASTEXITCODE -ne 0) {
        throw "Cai dat PyTorch CPU that bai."
    }

    Write-Host "[SETUP] Dang cai cac thu vien tu requirements_all.txt..." -ForegroundColor Cyan
    & $PythonExe -m pip install -r $ReqFile --no-warn-script-location
    if ($LASTEXITCODE -ne 0) {
        throw "Cai dat thu vien tu requirements_all.txt that bai."
    }
}

function Get-SubstDrive {
    # Pure ASCII paths do not need a virtual drive mapping for MediaPipe C++
    $isAscii = $true
    foreach ($ch in $RootDir.ToCharArray()) {
        if ([int]$ch -gt 127) {
            $isAscii = $false
            break
        }
    }
    if ($isAscii) {
        return "NONE"
    }

    $normalizedRoot = $RootDir.TrimEnd('\').ToLowerInvariant()
    Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
using System.Text;
public static class DosDeviceHelper {
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    public static extern uint QueryDosDeviceW(string lpDeviceName, StringBuilder lpTargetPath, int ucchMax);
    public static string GetSubstTarget(string drive) {
        StringBuilder sb = new StringBuilder(1024);
        uint res = QueryDosDeviceW(drive, sb, sb.Capacity);
        if (res == 0) return null;
        string target = sb.ToString();
        if (target.StartsWith("\\??\\")) return target.Substring(4);
        return null;
    }
}
"@ -ErrorAction Stop

    foreach ($code in [int][char]'Z'..[int][char]'K') {
        $letter = [string][char]$code
        $target = [DosDeviceHelper]::GetSubstTarget("${letter}:")
        if ($target -and $target.TrimEnd('\').ToLowerInvariant() -eq $normalizedRoot) {
            return "REUSED:${letter}:"
        }
    }

    $used = @((Get-PSDrive -PSProvider FileSystem).Name | ForEach-Object { $_.ToUpperInvariant() })
    foreach ($code in [int][char]'Z'..[int][char]'K') {
        $letter = [string][char]$code
        if ($used -notcontains $letter) {
            & subst "${letter}:" $RootDir *> $null
            if ($LASTEXITCODE -eq 0) {
                return "CREATED:${letter}:"
            }
        }
    }

    throw "Khong tim thay ky tu o dia trong (K:-Z:) de tao duong dan ASCII tam thoi cho MediaPipe."
}

# Main flow
if ($Action -eq "GetSubstDrive") {
    Write-Output (Get-SubstDrive)
    exit 0
}

Sync-YoloPaths
if ($Action -eq "SyncPaths") {
    exit 0
}

Test-VcRuntime

if (Test-EnvPackages -PythonExe $VenvPython) {
    exit 0
}
if (Test-EnvPackages -PythonExe $PortablePython) {
    exit 0
}

Write-Host "==============================================================" -ForegroundColor Cyan
Write-Host "  KHOI TAO MOI TRUONG PYTHON DUNG CHUNG (CHI CHAY LAN DAU)" -ForegroundColor Cyan
Write-Host "==============================================================" -ForegroundColor Cyan

$targetPython = $null
if (Test-Path -LiteralPath $VenvPython) {
    Write-Host "[SETUP] Phat hien .venv chua day du thu vien, dang bo sung..." -ForegroundColor Yellow
    $targetPython = $VenvPython
} elseif (Test-Path -LiteralPath $PortablePython) {
    Write-Host "[SETUP] Phat hien .python_portable chua day du thu vien, dang bo sung..." -ForegroundColor Yellow
    $targetPython = $PortablePython
} else {
    $sysPython = Find-SystemPython
    if ($sysPython) {
        Write-Host "[SETUP] Tim thay Python: $sysPython" -ForegroundColor Green
        Write-Host "[SETUP] Dang tao moi truong ao .venv tai thu muc goc..." -ForegroundColor Cyan
        & $sysPython -m venv $VenvDir
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $VenvPython)) {
            throw "Khong the tao .venv bang $sysPython."
        }
        $targetPython = $VenvPython
    } else {
        Install-PortablePython
        $targetPython = $PortablePython
    }
}

Install-Dependencies -PythonExe $targetPython

Write-Host "[SETUP] Dang kiem tra lai cac thu vien..." -ForegroundColor Cyan
if (-not (Test-EnvPackages -PythonExe $targetPython)) {
    throw "Kiem tra thu vien sau khi cai dat khong thanh cong. Vui long kiem tra log o tren."
}

Sync-YoloPaths
Write-Host "[OK] Moi truong da san sang!" -ForegroundColor Green
exit 0

