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
    [string]$OutFile = "benchmark-results.md",
    [switch]$Vulkan,
    [string]$VulkanBuildDir = "build-vulkan",
    [string[]]$Modes = @("cpu", "hybrid", "gpu")
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$EffectivePairs = New-Object System.Collections.Generic.List[string]
foreach ($p in $Pairs) {
    foreach ($part in ($p -split ",")) {
        $trimmed = $part.Trim()
        if ($trimmed.Length -gt 0 -and -not $EffectivePairs.Contains($trimmed)) {
            $EffectivePairs.Add($trimmed)
        }
    }
}
if ($Include70B -and -not $EffectivePairs.Contains("llama3.3-70b")) {
    $EffectivePairs.Add("llama3.3-70b")
}

$EffectiveModes = New-Object System.Collections.Generic.List[string]
foreach ($m in $Modes) {
    foreach ($part in ($m -split ",")) {
        $trimmed = $part.Trim().ToLowerInvariant()
        if ($trimmed.Length -gt 0 -and -not $EffectiveModes.Contains($trimmed)) {
            $EffectiveModes.Add($trimmed)
        }
    }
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
    param(
        [string]$Name,
        [string]$Dir = $BuildDir
    )
    $candidates = @(
        (Join-Path $Dir "Release\$Name.exe"),
        (Join-Path $Dir "$Name.exe"),
        (Join-Path $Dir "Release\$Name"),
        (Join-Path $Dir "$Name")
    )
    foreach ($c in $candidates) {
        if (Test-Path $c) {
            return (Resolve-Path $c).Path
        }
    }
    throw "Binary '$Name' not found under '$Dir'. Run without -SkipBuild first."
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

function Format-WinArg {
    param([string]$Arg)
    if ($null -eq $Arg -or $Arg.Length -eq 0) {
        return '""'
    }
    if ($Arg -notmatch '[\s"]') {
        return $Arg
    }
    $sb = New-Object System.Text.StringBuilder
    [void]$sb.Append('"')
    $backslashes = 0
    foreach ($ch in $Arg.ToCharArray()) {
        if ($ch -eq '\') {
            $backslashes++
        } elseif ($ch -eq '"') {
            [void]$sb.Append(('\' * ($backslashes * 2 + 1)))
            [void]$sb.Append('"')
            $backslashes = 0
        } else {
            if ($backslashes -gt 0) {
                [void]$sb.Append(('\' * $backslashes))
                $backslashes = 0
            }
            [void]$sb.Append($ch)
        }
    }
    if ($backslashes -gt 0) {
        [void]$sb.Append(('\' * ($backslashes * 2)))
    }
    [void]$sb.Append('"')
    return $sb.ToString()
}

function Invoke-NativeCapture {
    param(
        [string]$Exe,
        [string[]]$Arguments,
        [switch]$StreamStdout
    )
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $Exe
    $psi.Arguments = (($Arguments | ForEach-Object { Format-WinArg $_ }) -join ' ')
    $psi.WorkingDirectory = (Get-Location).Path
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.CreateNoWindow = $true

    $proc = New-Object System.Diagnostics.Process
    $proc.StartInfo = $psi
    $stdoutList = New-Object System.Collections.Generic.List[string]
    try {
        [void]$proc.Start()
        $stderrTask = $proc.StandardError.ReadToEndAsync()
        while ($null -ne ($line = $proc.StandardOutput.ReadLine())) {
            $stdoutList.Add($line)
            if ($StreamStdout) {
                Write-Host $line
            }
        }
        $proc.WaitForExit()
        $errText = $stderrTask.GetAwaiter().GetResult()
        $stderrLines = @()
        if ($errText -and $errText.Length -gt 0) {
            $stderrLines = @($errText -split "\r?\n" | Where-Object { $_ -ne $null })
        }
        return @{
            ExitCode = $proc.ExitCode
            Stdout   = @($stdoutList)
            Stderr   = $stderrLines
        }
    } finally {
        $proc.Dispose()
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
    if ($Vulkan) {
        if (-not $env:VULKAN_SDK -or $env:VULKAN_SDK.Trim().Length -eq 0) {
            throw "Vulkan SDK not found (set VULKAN_SDK / install LunarG SDK)."
        }
        Write-Host "Configuring CMake Vulkan Release build in '$VulkanBuildDir'..."
        & cmake -S . -B $VulkanBuildDir -DCMAKE_BUILD_TYPE=Release -DPCORE_ENABLE_VULKAN=ON -DPCORE_ENABLE_CUDA=OFF
        if ($LASTEXITCODE -ne 0) { throw "CMake Vulkan configure failed (exit $LASTEXITCODE)" }

        Write-Host "Building Vulkan pcore-chat-bench and pcore-infer..."
        & cmake --build $VulkanBuildDir --config Release --target pcore-chat-bench pcore-infer
        if ($LASTEXITCODE -ne 0) { throw "CMake Vulkan build failed (exit $LASTEXITCODE)" }
    }

    if (-not $Vulkan -or -not $SkipCore) {
        Write-Host "Configuring CMake CPU Release build in '$BuildDir'..."
        & cmake -S . -B $BuildDir -DCMAKE_BUILD_TYPE=Release -DPCORE_ENABLE_VULKAN=OFF -DPCORE_ENABLE_CUDA=OFF
        if ($LASTEXITCODE -ne 0) { throw "CMake configure failed (exit $LASTEXITCODE)" }

        Write-Host "Building pcore-chat-bench, pcore-core-test, and pcore-core..."
        & cmake --build $BuildDir --config Release --target pcore-chat-bench pcore-core-test pcore-core
        if ($LASTEXITCODE -ne 0) { throw "CMake build failed (exit $LASTEXITCODE)" }
    }
}

$BenchExe = $null
if (-not $Vulkan) {
    $BenchExe = Find-Binary "pcore-chat-bench"
}
$VkBenchExe = $null
if ($Vulkan) {
    $VkBenchExe = Find-Binary "pcore-chat-bench" -Dir $VulkanBuildDir
}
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

$settingsStr = "--tokens $Tokens --reps $Reps --ctx $Ctx --conf $Conf"
if ($Vulkan) {
    $settingsStr += " -Vulkan modes: $($EffectiveModes -join ',')"
}

Add-ReportLine "# pcore-infer Benchmark Results"
Add-ReportLine ""
Add-ReportLine "- **Date (UTC):** $([DateTime]::UtcNow.ToString('yyyy-MM-dd HH:mm:ss'))"
Add-ReportLine "- **Commit:** ``$gitSha``"
Add-ReportLine "- **CPU:** $($cpuInfo.Name.Trim()) ($($cpuInfo.NumberOfCores) cores / $($cpuInfo.NumberOfLogicalProcessors) logical processors)"
Add-ReportLine "- **RAM:** $totalRamGB GB"
Add-ReportLine "- **OS:** $($osInfo.Caption) ($($osInfo.Version))"
Add-ReportLine "- **Settings:** ``$settingsStr``"
Add-ReportLine ""

Write-Host ""
Write-Host "=== Hardware ==="
Write-Host "CPU: $($cpuInfo.Name.Trim()) ($($cpuInfo.NumberOfCores) cores / $($cpuInfo.NumberOfLogicalProcessors) logical)"
Write-Host "RAM: $totalRamGB GB | OS: $($osInfo.Caption)"
Write-Host ""

Add-ReportLine "## pcore-infer (llama.cpp, Q4_K_M)"
Add-ReportLine ""

$InvCulture = [System.Globalization.CultureInfo]::InvariantCulture
$confStr = $Conf.ToString("0.00", $InvCulture)

foreach ($pairKey in $EffectivePairs) {
    $entry = $Catalog[$pairKey]
    $mainPath = Join-Path $ModelsDir $entry.MainFile
    $draftPath = Join-Path $ModelsDir $entry.DraftFile

    Write-Host "=== Pair: $($entry.Label) ==="
    Download-IfMissing -Url $entry.MainUrl -DestPath $mainPath
    Download-IfMissing -Url $entry.DraftUrl -DestPath $draftPath

    if ($Vulkan) {
        $modeResults = @{}
        $scenarios = @("text", "code", "follow")
        foreach ($m in $EffectiveModes) {
            Write-Host "--- Mode: $m ---"
            $labelStr = "$($entry.Label) [$m]"
            $benchArgs = @($mainPath, $draftPath, "--tokens", "$Tokens", "--reps", "$Reps", "--ctx", "$Ctx", "--conf", $confStr, "--mode", $m, "--label", $labelStr)
            $res = Invoke-NativeCapture -Exe $VkBenchExe -Arguments $benchArgs -StreamStdout

            $summaryMap = @{}
            $vramInfo = $null
            if ($res.ExitCode -eq 0) {
                foreach ($line in $res.Stdout) {
                    if ($line.StartsWith("VRAM,")) {
                        $parts = $line -split ","
                        if ($parts.Count -ge 6) {
                            $vramInfo = @{
                                UsedMB   = [double]::Parse($parts[2], $InvCulture)
                                TotalMB  = [double]::Parse($parts[3], $InvCulture)
                                NglMain  = $parts[4]
                                NglDraft = $parts[5]
                            }
                        }
                    } elseif ($line.StartsWith("SUMMARY,")) {
                        $parts = $line -split ","
                        if ($parts.Count -ge 6 -and $parts[1] -eq "ngram+neural") {
                            $scName = $parts[2]
                            $summaryMap[$scName] = @{
                                TtftMs = [double]::Parse($parts[3], $InvCulture)
                                Tps    = [double]::Parse($parts[4], $InvCulture)
                                Accept = [double]::Parse($parts[5], $InvCulture)
                            }
                        }
                    }
                }
            } else {
                Write-Host "WARNING: Mode '$m' failed (exit $($res.ExitCode)). Continuing..."
            }

            $modeResults[$m] = @{
                ExitCode = $res.ExitCode
                Stdout   = $res.Stdout
                Stderr   = $res.Stderr
                Summary  = $summaryMap
                Vram     = $vramInfo
            }
        }

        Add-ReportLine "### $($entry.Label) - Compute Modes (Vulkan)"
        Add-ReportLine ""
        Add-ReportLine "Comparison uses the ``ngram+neural`` 2-stage speculative drafting configuration."
        Add-ReportLine ""
        Add-ReportLine "| Scenario | Compute Mode | GPU Layers (main/draft) | TTFT (ms) | Decode (tok/s) | Speedup vs CPU | VRAM Used (MB) |"
        Add-ReportLine "| --- | --- | --- | ---: | ---: | ---: | ---: |"

        $cpuRes = $null
        if ($modeResults.ContainsKey("cpu") -and $modeResults["cpu"].ExitCode -eq 0) {
            $cpuRes = $modeResults["cpu"]
        }

        foreach ($sc in $scenarios) {
            $cpuTps = 0.0
            if ($null -ne $cpuRes -and $cpuRes.Summary.ContainsKey($sc)) {
                $cpuTps = $cpuRes.Summary[$sc].Tps
            }
            foreach ($m in $EffectiveModes) {
                $mr = $modeResults[$m]
                if ($mr.ExitCode -ne 0 -or -not $mr.Summary.ContainsKey($sc)) {
                    $statusTxt = if ($mr.ExitCode -ne 0) { "FAILED" } else { "-" }
                    Add-ReportLine "| $sc | $m | - | $statusTxt | $statusTxt | - | - |"
                    continue
                }
                $row = $mr.Summary[$sc]
                $layersStr = "-"
                $vramStr = "-"
                if ($m -ne "cpu" -and $null -ne $mr.Vram) {
                    $layersStr = "$($mr.Vram.NglMain)/$($mr.Vram.NglDraft)"
                    $vramStr = $mr.Vram.UsedMB.ToString("0", $InvCulture)
                }
                $speedupStr = "-"
                if ($cpuTps -gt 0.0) {
                    $speedupStr = ($row.Tps / $cpuTps).ToString("0.00", $InvCulture) + "x"
                }
                $ttftStr = $row.TtftMs.ToString("0.1", $InvCulture)
                $tpsStr = $row.Tps.ToString("0.1", $InvCulture)
                Add-ReportLine "| $sc | $m | $layersStr | $ttftStr | $tpsStr | $speedupStr | $vramStr |"
            }
        }
        Add-ReportLine ""

        foreach ($m in $EffectiveModes) {
            $mr = $modeResults[$m]
            Add-ReportLine "<details><summary>Raw output ($pairKey / $m)</summary>"
            Add-ReportLine ""
            Add-ReportLine '```text'
            foreach ($line in $mr.Stdout) { Add-ReportLine $line }
            foreach ($line in $mr.Stderr) {
                if ($line.Length -gt 0) { Add-ReportLine $line }
            }
            Add-ReportLine '```'
            Add-ReportLine "</details>"
            Add-ReportLine ""
        }
        Save-Report
        continue
    }

    $benchArgs = @($mainPath, $draftPath, "--tokens", "$Tokens", "--reps", "$Reps", "--ctx", "$Ctx", "--conf", $confStr, "--label", $entry.Label)
    $res = Invoke-NativeCapture -Exe $BenchExe -Arguments $benchArgs -StreamStdout
    $exitCode = $res.ExitCode
    $textLines = $res.Stdout
    if ($exitCode -ne 0) {
        foreach ($line in $res.Stderr) {
            Write-Host $line
        }
        Add-ReportLine "### $($entry.Label)"
        Add-ReportLine ""
        Add-ReportLine "> FAILED (exit code $exitCode)"
        Add-ReportLine ""
        Add-ReportLine '```text'
        foreach ($line in $textLines) { Add-ReportLine $line }
        foreach ($line in $res.Stderr) { Add-ReportLine $line }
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

        $testRes = Invoke-NativeCapture -Exe $CoreTestExe -Arguments @($modelPath, "--compare-prefill") -StreamStdout
        foreach ($line in $testRes.Stdout) {
            Add-ReportLine $line
        }
        if ($testRes.ExitCode -ne 0) {
            foreach ($line in $testRes.Stderr) {
                Write-Host $line
                Add-ReportLine $line
            }
            Add-ReportLine '```'
            Save-Report
            throw "pcore-core-test failed for $($cm.Name) (exit $($testRes.ExitCode))"
        }

        $coreRes = Invoke-NativeCapture -Exe $CoreExe -Arguments @($modelPath, "The future of local AI on CPUs is", "32") -StreamStdout
        foreach ($line in $coreRes.Stdout) {
            Add-ReportLine $line
        }
        if ($coreRes.ExitCode -ne 0) {
            foreach ($line in $coreRes.Stderr) {
                Write-Host $line
                Add-ReportLine $line
            }
            Add-ReportLine '```'
            Add-ReportLine ""
            Save-Report
            throw "pcore-core failed for $($cm.Name) (exit $($coreRes.ExitCode))"
        }
        Add-ReportLine '```'
        Add-ReportLine ""
        Save-Report
    }
}

Save-Report
Write-Host ""
Write-Host "Done! Results saved to: $OutFile"
