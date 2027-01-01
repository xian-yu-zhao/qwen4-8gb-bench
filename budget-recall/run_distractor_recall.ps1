#Requires -Version 5.1
<#
.SYNOPSIS
  Distractor-recall experiment: the budget-recall task, but the repository
  snapshot also contains N archived (superseded) config snapshots under
  history/snapshot-NNN/orbit/*.py with the same constant names and old values.
  Sweeps N for:
    C) llama.cpp full KV (port 8085, -c 131072, q8_0 KV in VRAM)
    A) KVMem Budget 16384 (port 8084, posted config)
  to find where the two engines diverge.

.DESCRIPTION
  Ports 8081-8085 must be free (stop DSH autostart models 8081/8083 first if
  they are running; this script does not stop them).  Each (N, arm) runs the
  same seeds through budget_recall_bench.py with --stale-count N.

.EXAMPLE
  .\run_distractor_recall.ps1 -Model "D:\models\qwen4-35b-a3b\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" `
      -Gpu "GPU-xxxxxxxx" -LlamaServer "D:\llama\llama-server.exe" `
      -KvMemStart "D:\KVMem\kvmem-v0.20.poly2\scripts\windows\start-backend.ps1" `
      -Python "D:\py\python.exe" -StaleCounts 16,24,32,48 -Seeds 2
#>
[CmdletBinding()]
param(
    [string]$Model = "",
    [string]$Gpu = "",
    [string]$LlamaServer = "",
    [string]$KvMemStart = "",
    [string]$Python = "",
    [string]$OutDir = "",
    [string]$ModelAlias = "qwen4",
    [int[]]$StaleCounts = @(16, 24, 32, 48),
    [int]$Seeds = 2,
    [int]$TargetChars = 369000,
    [int]$MaxTokens = 768,
    [int]$Budget = 16384,
    [int]$LlamaPort = 8085,
    [int]$KvMemPort = 8084,
    [switch]$SkipLlamaCpp,
    [switch]$SkipKvMem,
    [switch]$CheckOnly
)

$ErrorActionPreference = "Stop"
if (-not $OutDir) { $OutDir = Join-Path $PSScriptRoot "data\distractor" }
$Bench = Join-Path $PSScriptRoot "budget_recall_bench.py"
$SeedSpec = "1-$Seeds"
$Ports = @(8081, 8082, 8083, 8084, 8085)

function Test-PortBusy([int]$Port) {
    return [bool](Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue)
}

function Wait-Health([string]$Url, [int]$TimeoutSeconds) {
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    while ((Get-Date) -lt $deadline) {
        try {
            $r = Invoke-WebRequest -Uri $Url -TimeoutSec 3 -UseBasicParsing
            if ($r.StatusCode -eq 200) { return }
        } catch { }
        Start-Sleep -Seconds 2
    }
    throw "Server did not become healthy within $TimeoutSeconds s: $Url"
}

function Stop-Port([int]$Port) {
    $conns = Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue
    foreach ($c in $conns) {
        Stop-Process -Id $c.OwningProcess -Force -ErrorAction SilentlyContinue
        Write-Host "stopped pid=$($c.OwningProcess) (port $Port)"
    }
    Start-Sleep -Seconds 4
}

function Invoke-Warmup([string]$BaseUrl) {
    $body = @{
        model = $ModelAlias
        messages = @(@{ role = "user"; content = "Reply with exactly: OK" })
        max_tokens = 8
        temperature = 0
        stream = $false
    } | ConvertTo-Json -Depth 5
    $r = Invoke-RestMethod -Uri "$BaseUrl/v1/chat/completions" -Method Post -ContentType "application/json" -Body $body -TimeoutSec 900
    Write-Host "warmup ok: $($r.usage | ConvertTo-Json -Compress)"
}

function Run-Bench([string]$Engine, [string]$BaseUrl, [string]$Arm, [int]$StaleCount, [string]$TokenizeUrl, [string]$OutFile) {
    if (Test-Path $OutFile) { Remove-Item $OutFile -Force }
    $argList = @($Bench, "--engine", $Engine, "--base-url", $BaseUrl, "--model", $ModelAlias,
        "--arm", $Arm, "--seeds", $SeedSpec, "--target-chars", "$TargetChars",
        "--stale-count", "$StaleCount",
        "--max-tokens", "$MaxTokens", "--out", $OutFile)
    if ($TokenizeUrl) { $argList += @("--tokenize-url", $TokenizeUrl) }
    & $Python @argList
    if ($LASTEXITCODE -ne 0) { throw "benchmark failed ($Arm, N=$StaleCount, $OutFile), exit=$LASTEXITCODE" }
}

# ---------- preflight ----------
if ($CheckOnly) {
    Write-Host "CheckOnly:"
    Write-Host "  bench script : $Bench  exists=$(Test-Path $Bench)"
    Write-Host "  python       : $(if ($Python) { $Python } else { '<required>' })  exists=$(if ($Python) { Test-Path $Python } else { 'n/a' })"
    Write-Host "  llama-server : $(if ($LlamaServer) { $LlamaServer } else { '<required>' })  exists=$(if ($LlamaServer) { Test-Path $LlamaServer } else { 'n/a' })"
    Write-Host "  KVMem start  : $(if ($KvMemStart) { $KvMemStart } else { '<required>' })  exists=$(if ($KvMemStart) { Test-Path $KvMemStart } else { 'n/a' })"
    Write-Host "  model        : $(if ($Model) { $Model } else { '<required>' })  exists=$(if ($Model) { Test-Path $Model } else { 'n/a' })"
    Write-Host "  Gpu          : $(if ($Gpu) { $Gpu } else { '<required at run time>' })"
    Write-Host "  out dir      : $OutDir"
    Write-Host "  stale counts : $($StaleCounts -join ', ')  seeds=$SeedSpec  target-chars=$TargetChars"
    foreach ($p in $Ports) { Write-Host "  port $p busy=$(Test-PortBusy $p)" }
    exit 0
}

foreach ($pair in @(@('Python', $Python), @('LlamaServer', $LlamaServer), @('KvMemStart', $KvMemStart), @('Model', $Model))) {
    if (-not $pair[1]) { throw "Provide -$($pair[0])" }
    if (-not (Test-Path $pair[1])) { throw "missing required path: $($pair[1])" }
}
if (-not $Gpu) { throw "Provide -Gpu" }
foreach ($p in $Ports) {
    if (Test-PortBusy $p) { throw "port $p is in use; stop other model servers first (8081/8083 are DSH autostart)" }
}
if (-not (Test-Path $Bench)) { throw "missing bench script: $Bench" }

New-Item -ItemType Directory -Force -Path $OutDir, (Join-Path $OutDir "logs") | Out-Null

foreach ($n in $StaleCounts) {
    Write-Host ""
    Write-Host "################ stale-count = $n ################"

    # ---------- arm C: llama.cpp full KV ----------
    if (-not $SkipLlamaCpp) {
        Write-Host "=== llama.cpp full KV: start on $LlamaPort (stale=$n) ==="
        $llamaOut = Join-Path $OutDir "logs\llamacpp-n$n.out.log"
        $llamaErr = Join-Path $OutDir "logs\llamacpp-n$n.err.log"
        $llamaArgs = @("-m", $Model, "-ngl", "99", "--n-cpu-moe", "40", "-c", "131072",
            "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-t", "8", "-np", "1",
            "--reasoning", "off", "--alias", $ModelAlias, "--host", "127.0.0.1", "--port", "$LlamaPort")
        $llamaProc = Start-Process -FilePath $LlamaServer -ArgumentList $llamaArgs -RedirectStandardOutput $llamaOut -RedirectStandardError $llamaErr -PassThru -WindowStyle Hidden
        Write-Host "llama.cpp pid=$($llamaProc.Id)"
        Wait-Health "http://127.0.0.1:$LlamaPort/health" 300
        Invoke-Warmup "http://127.0.0.1:$LlamaPort"
        $tokUrl = "http://127.0.0.1:$LlamaPort"
        $outFile = Join-Path $OutDir "llamacpp_fullkv_n$n.jsonl"
        Run-Bench "llamacpp" "http://127.0.0.1:$LlamaPort" "llamacpp_fullkv_n$n" $n $tokUrl $outFile
        Stop-Port $LlamaPort
        if (-not $llamaProc.HasExited) { Stop-Process -Id $llamaProc.Id -Force -ErrorAction SilentlyContinue }
    }

    # ---------- arm A: KVMem Budget ----------
    if (-not $SkipKvMem) {
        Write-Host "=== KVMem Budget=$Budget (stale=$n) ==="
        $out = Join-Path $OutDir "logs\kvmem-b$Budget-n$n.out.log"
        $err = Join-Path $OutDir "logs\kvmem-b$Budget-n$n.err.log"
        $kvArgs = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $KvMemStart,
            "-Backend", "polystrata", "-Model", $Model, "-Gpu", $Gpu,
            "-Port", "$KvMemPort", "-ListenHost", "127.0.0.1", "-ModelAlias", $ModelAlias,
            "-Context", "262144", "-Budget", "$Budget", "-HostMiB", "12288",
            "-Prefill", "1024", "-MtpDrafts", "3", "-ReasoningEffort", "none")
        $wrapper = Start-Process -FilePath "powershell.exe" -ArgumentList $kvArgs -RedirectStandardOutput $out -RedirectStandardError $err -PassThru -WindowStyle Hidden
        Write-Host "KVMem wrapper pid=$($wrapper.Id)"
        Wait-Health "http://127.0.0.1:$KvMemPort/health" 600
        Invoke-Warmup "http://127.0.0.1:$KvMemPort"
        $outFile = Join-Path $OutDir "kvmem_b${Budget}_n$n.jsonl"
        Run-Bench "kvmem" "http://127.0.0.1:$KvMemPort" "kvmem_b${Budget}_n$n" $n "" $outFile
        Stop-Port $KvMemPort
        if (-not $wrapper.HasExited) { Stop-Process -Id $wrapper.Id -Force -ErrorAction SilentlyContinue }
        Start-Sleep -Seconds 4
    }
}

Write-Host ""
Write-Host "done. Raw JSONL in $OutDir"
