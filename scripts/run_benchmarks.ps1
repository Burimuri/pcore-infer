[CmdletBinding()]
param(
    [string]$ModelsDir = "models",
    [string]$BuildDir = "build",
    [string[]]$Pairs = @("qwen3-30b", "qwen2.5-14b", "llama3.1-8b"),
    [switch]$Include70B,
    [switch]$SkipCore,
    [switch]$SkipBuild,
    [int]$Tokens = 96,
    [int]$Reps = 3,
    [int]$Ctx = 2048,
    [double]$Conf = 0.60,
    [string]$OutFile = "benchmark-results.md"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$EffectivePairs = New-Object System.Collections.Generic.List[string]
foreach ($p in $Pairs) {
    if (-not $EffectivePairs.Contains($p)) {
        $EffectivePairs.Add($p)
    }
}
if ($Include70B -and -not $EffectivePairs.Contains("llama3.3-70b")) {
    $EffectivePairs.Add("llama3.3-70b")
}

$Catalog = @{
    "qwen3-30b" = @{
        Label     = "Qwen3-30B-A3B (Q4_K_M) + Qwen3-0.6B (Q4_K_M) Draft [MoE ~3B active]"
        MainFile  = "Qwen3-30B-A3B-Q4_K_M.gguf"
        MainUrl   = "https://huggingface.co/unsloth/Qwen3-30B-A3B-GGUF/resolve/main/Qwen3-30B-A3B-Q4_K_M.gguf"
        DraftFile = "Qwen3-0.6B-Q4_K_M.gguf"
        DraftUrl  = "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf"
    }
    "qwen2.5-14b" = @{
        Label     = "Qwen2.5-14B-Instruct (Q4_K_M) + Qwen2.5-0.5B-Instruct (Q4_K_M) Draft [Dense ~28:1]"
        MainFile  = "Qwen2.5-14B-Instruct-Q4_K_M.gguf"
        MainUrl   = "https://huggingface.co/bartowski/Qwen2.5-14B-Instruct-GGUF/resolve/main/Qwen2.5-14B-Instruct-Q4_K_M.gguf"
        DraftFile = "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"
        DraftUrl  = "https://huggingface.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"
    }
    "llama3.1-8b" = @{
        Label     = "Llama-3.1-8B-Instruct (Q4_K_M) + Llama-3.2-1B-Instruct (Q4_K_M) Draft"
        MainFile  = "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"
        MainUrl   = "https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/resolve/main/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"
        DraftFile = "Llama-3.2-1B-Instruct-Q4_K_M.gguf"
        DraftUrl  = "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf"
    }
    "llama3.3-70b" = @{
        Label     = "Llama-3.3-70B-Instruct (Q4_K_M) + Llama-3.2-1B-Instruct (Q4_K_M) Draft [~70:1]"
        MainFile  = "Llama-3.3-70B-Instruct-Q4_K_M.gguf"
        MainUrl   = "https://huggingface.co/bartowski/Llama-3.3-70B-Instruct-GGUF/resolve/main/Llama-3.3-70B-Instruct-Q4_K_M.gguf"
        DraftFile = "Llama-3.2-1B-Instruct-Q4_K_M.gguf"
        DraftUrl  = "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf"
    }
}

$CoreModels = @(
    @{
        Name = "Qwen2.5-0.5B-Instruct (Q4_0)"
        File = "qwen2.5-0.5b-instruct-q4_0.gguf"
        Url  = "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_0.gguf"
    },
    @{
        Name = "Qwen2.5-0.5B-Instruct (Q8_0)"
        File = "qwen2.5-0.5b-instruct-q8_0.gguf"
        Url  = "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q8_0.gguf"
    }
)

foreach ($pair in $EffectivePairs) {
    if (-not $Catalog.ContainsKey($pair)) {
        throw "Unknown pair '$pair'. Valid values: $($Catalog.Keys -join ', ')"
    }
}

function Find-Binary {
    param([string]$Name)
    $candidates = @(
        (Join-Path $BuildDir "Release\$Name.exe"),
        (Join-Path $BuildDir "$Name.exe"),
        (Join-Path $BuildDir "Release\$Name"),
        (Join-Path $BuildDir "$Name")
    )
    foreach ($c in $candidates) {
        if (Test-Path $c) {
            return (Resolve-Path $c).Path
        }
    }
    throw "Binary '$Name' not found under '$BuildDir'. Run without -SkipBuild first."
}

function Download-IfMissing {
    param([string]$Url, [string]$DestPath)
    if (Test-Path $DestPath) {
        $sizeGB = [math]::Round((Get-Item $DestPath).Length / 1GB, 2)
        Write-Host "Using existing file: $DestPath ($sizeGB GB)"
        return
    }
    Write-Host "Downloading $Url -> $DestPath"
    & curl.exe -fL -C - $Url -o $DestPath
    if ($LASTEXITCODE -ne 0) {
        throw "Download failed for $Url (exit code $LASTEXITCODE)"
    }
}

$ReportLines = New-Object System.Collections.Generic.List[string]
function Add-ReportLine {
    param([string]$Line)
    $ReportLines.Add($Line)
}

function Save-Report {
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText((Join-Path (Get-Location).Path $OutFile), ($ReportLines -join "`r`n") + "`r`n", $utf8NoBom)
}

if (-not $SkipBuild) {
    Write-Host "Configuring CMake CPU Release build in '$BuildDir'..."
    & cmake -S . -B $BuildDir -DCMAKE_BUILD_TYPE=Release -DPCORE_ENABLE_VULKAN=OFF -DPCORE_ENABLE_CUDA=OFF
    if ($LASTEXITCODE -ne 0) { throw "CMake configure failed (exit $LASTEXITCODE)" }

    Write-Host "Building pcore-chat-bench, pcore-core-test, and pcore-core..."
    & cmake --build $BuildDir --config Release --target pcore-chat-bench pcore-core-test pcore-core
    if ($LASTEXITCODE -ne 0) { throw "CMake build failed (exit $LASTEXITCODE)" }
}

$BenchExe = Find-Binary "pcore-chat-bench"
$CoreTestExe = $null
$CoreExe = $null
if (-not $SkipCore) {
    $CoreTestExe = Find-Binary "pcore-core-test"
    $CoreExe = Find-Binary "pcore-core"
}

New-Item -ItemType Directory -Force -Path $ModelsDir | Out-Null

# Hardware summary
$cpuInfo = Get-CimInstance Win32_Processor | Select-Object -First 1
$osInfo = Get-CimInstance Win32_OperatingSystem
$totalRamGB = [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 1)
$gitSha = "unknown"
try { $gitSha = (& git rev-parse --short HEAD 2>$null).Trim() } catch {}

Add-ReportLine "# pcore-infer Benchmark Results"
Add-ReportLine ""
Add-ReportLine "- **Date (UTC):** $([DateTime]::UtcNow.ToString('yyyy-MM-dd HH:mm:ss'))"
Add-ReportLine "- **Commit:** ``$gitSha``"
Add-ReportLine "- **CPU:** $($cpuInfo.Name.Trim()) ($($cpuInfo.NumberOfCores) cores / $($cpuInfo.NumberOfLogicalProcessors) logical processors)"
Add-ReportLine "- **RAM:** $totalRamGB GB"
Add-ReportLine "- **OS:** $($osInfo.Caption) ($($osInfo.Version))"
Add-ReportLine "- **Settings:** ``--tokens $Tokens --reps $Reps --ctx $Ctx --conf $Conf``"
Add-ReportLine ""

Write-Host ""
Write-Host "=== Hardware ==="
Write-Host "CPU: $($cpuInfo.Name.Trim()) ($($cpuInfo.NumberOfCores) cores / $($cpuInfo.NumberOfLogicalProcessors) logical)"
Write-Host "RAM: $totalRamGB GB | OS: $($osInfo.Caption)"
Write-Host ""

Add-ReportLine "## pcore-infer (llama.cpp, Q4_K_M)"
Add-ReportLine ""

foreach ($pairKey in $EffectivePairs) {
    $entry = $Catalog[$pairKey]
    $mainPath = Join-Path $ModelsDir $entry.MainFile
    $draftPath = Join-Path $ModelsDir $entry.DraftFile

    Write-Host "=== Pair: $($entry.Label) ==="
    Download-IfMissing -Url $entry.MainUrl -DestPath $mainPath
    Download-IfMissing -Url $entry.DraftUrl -DestPath $draftPath

    $confStr = $Conf.ToString("0.00", [System.Globalization.CultureInfo]::InvariantCulture)
    $rawOutput = & $BenchExe $mainPath $draftPath --tokens $Tokens --reps $Reps --ctx $Ctx --conf $confStr --label $entry.Label 2>&1
    $exitCode = $LASTEXITCODE
    $textLines = @($rawOutput | ForEach-Object { $_.ToString() })
    foreach ($line in $textLines) {
        Write-Host $line
    }
    if ($exitCode -ne 0) {
        Add-ReportLine "### $($entry.Label)"
        Add-ReportLine ""
        Add-ReportLine "> FAILED (exit code $exitCode)"
        Add-ReportLine ""
        Add-ReportLine '```text'
        foreach ($line in $textLines) { Add-ReportLine $line }
        Add-ReportLine '```'
        Add-ReportLine ""
        Save-Report
        throw "Benchmark failed for '$pairKey' (exit code $exitCode)"
    }

    $mdIndex = -1
    for ($i = 0; $i -lt $textLines.Count; $i++) {
        if ($textLines[$i].StartsWith("### ")) {
            $mdIndex = $i
            break
        }
    }
    if ($mdIndex -ge 0) {
        for ($i = $mdIndex; $i -lt $textLines.Count; $i++) {
            Add-ReportLine $textLines[$i]
        }
        Add-ReportLine ""
        Add-ReportLine "<details><summary>Raw CSV ($pairKey)</summary>"
        Add-ReportLine ""
        Add-ReportLine '```csv'
        for ($i = 0; $i -lt $mdIndex; $i++) {
            if ($textLines[$i].Trim().Length -gt 0) { Add-ReportLine $textLines[$i] }
        }
        Add-ReportLine '```'
        Add-ReportLine "</details>"
        Add-ReportLine ""
    } else {
        Add-ReportLine '```text'
        foreach ($line in $textLines) { Add-ReportLine $line }
        Add-ReportLine '```'
        Add-ReportLine ""
    }
    Save-Report
}

if (-not $SkipCore) {
    Add-ReportLine "## pcore-core (Standalone Engine, Q4_0 / Q8_0)"
    Add-ReportLine ""
    foreach ($cm in $CoreModels) {
        $modelPath = Join-Path $ModelsDir $cm.File
        Write-Host "=== pcore-core: $($cm.Name) ==="
        Download-IfMissing -Url $cm.Url -DestPath $modelPath

        Add-ReportLine "### $($cm.Name)"
        Add-ReportLine ""
        Add-ReportLine '```text'

        $testOut = & $CoreTestExe $modelPath --compare-prefill 2>&1
        $testExit = $LASTEXITCODE
        foreach ($line in @($testOut | ForEach-Object { $_.ToString() })) {
            Write-Host $line
            Add-ReportLine $line
        }
        if ($testExit -ne 0) {
            Add-ReportLine '```'
            Save-Report
            throw "pcore-core-test failed for $($cm.Name) (exit $testExit)"
        }

        $coreOut = & $CoreExe $modelPath "The future of local AI on CPUs is" 32 2>&1
        $coreExit = $LASTEXITCODE
        foreach ($line in @($coreOut | ForEach-Object { $_.ToString() })) {
            Write-Host $line
            Add-ReportLine $line
        }
        Add-ReportLine '```'
        Add-ReportLine ""
        Save-Report
        if ($coreExit -ne 0) {
            throw "pcore-core failed for $($cm.Name) (exit $coreExit)"
        }
    }
}

Save-Report
Write-Host ""
Write-Host "Done! Results saved to: $OutFile"
