#Requires -Version 5.1
<#
.SYNOPSIS
  Reproduce the Qwen4-35B-A3B 33K-context llama.cpp vs KVMem benchmark.

.DESCRIPTION
  Starts llama.cpp (port 8085), runs the 33K and short-context trials, stops it.
  Starts KVMem/PolyStrata (port 8084) with MTP=3, runs 33K count trials, stops it.
  Restarts KVMem with MTP=0, runs 33K count trials, stops it.
  Optional: -IncludeCode (33K Python-code task) and -Include231K (229K-token single turn)
  run during the MTP=3 session.

  Requirements:
  - Ports 8081, 8082, 8083, 8084, 8085 must be free. On the author's machine
    8081/8083 are DSH autostart model servers; stop them before running and
    restore them afterwards. Use -AllowBusyPorts only if you know what is running.
  - -GpuUuid is required (nvidia-smi --query-gpu=uuid --format=csv,noheader).
  - -Model, -LlamaServer, -KvMemStart and -Python have no defaults; pass them
    explicitly for your machine.

.EXAMPLE
  .\run_all.ps1 -CheckOnly -Model "<model.gguf>" -LlamaServer "<llama-server.exe>" -KvMemStart "<start-backend.ps1>" -Python "<python.exe>"

.EXAMPLE
  .\run_all.ps1 -GpuUuid "GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx" -Model "<model.gguf>" -LlamaServer "<llama-server.exe>" -KvMemStart "<start-backend.ps1>" -Python "<python.exe>"
#>
[CmdletBinding()]
param(
    [string]$Model = "",
    [string]$GpuUuid = "",
    [string]$LlamaServer = "",
    [string]$KvMemStart = "",
    [string]$Python = "",
    [string]$OutDir = "",
    [string]$ModelAlias = "qwen4",
    [int]$Trials = 3,
    [int]$MaxTokens = 256,
    [switch]$IncludeCode,
    [switch]$Include231K,
    [switch]$AllowBusyPorts,
    [switch]$CheckOnly
)

$ErrorActionPreference = "Stop"
if (-not $OutDir) { $OutDir = Join-Path $PSScriptRoot "data\rerun" }
$Bench = Join-Path $PSScriptRoot "bench_qwen4_ab.py"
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

function Run-Bench([string]$Engine, [string]$BaseUrl, [int]$RunTrials, [string]$Task, [int]$HexBlocks, [string]$Label, [string]$OutFile) {
    if (Test-Path $OutFile) { Remove-Item $OutFile -Force }
    $argList = @($Bench, "--engine", $Engine, "--base-url", $BaseUrl, "--model", $ModelAlias,
        "--trials", $RunTrials, "--max-tokens", $MaxTokens, "--task", $Task,
        "--hex-blocks", $HexBlocks, "--label", $Label, "--out", $OutFile)
    & $Python @argList
    if ($LASTEXITCODE -ne 0) { throw "benchmark failed ($Engine, $OutFile), exit=$LASTEXITCODE" }
}

# ---------- preflight ----------
if ($CheckOnly) {
    Write-Host "CheckOnly:"
    Write-Host "  bench script : $Bench  exists=$(Test-Path $Bench)"
    Write-Host "  python       : $(if ($Python) { $Python } else { '<required>' })  exists=$(if ($Python) { Test-Path $Python } else { 'n/a' })"
    Write-Host "  llama-server : $(if ($LlamaServer) { $LlamaServer } else { '<required>' })  exists=$(if ($LlamaServer) { Test-Path $LlamaServer } else { 'n/a' })"
    Write-Host "  KVMem start  : $(if ($KvMemStart) { $KvMemStart } else { '<required>' })  exists=$(if ($KvMemStart) { Test-Path $KvMemStart } else { 'n/a' })"
    Write-Host "  model        : $(if ($Model) { $Model } else { '<required>' })  exists=$(if ($Model) { Test-Path $Model } else { 'n/a' })"
    Write-Host "  GpuUuid      : $(if ($GpuUuid) { $GpuUuid } else { '<required at run time>' })"
    Write-Host "  out dir      : $OutDir"
    foreach ($p in $Ports) { Write-Host "  port $p busy=$(Test-PortBusy $p)" }
    exit 0
}

if (-not (Test-Path $Bench)) { throw "missing bench script: $Bench" }
foreach ($pair in @(@('Python', $Python), @('LlamaServer', $LlamaServer), @('KvMemStart', $KvMemStart), @('Model', $Model))) {
    if (-not $pair[1]) { throw "Provide -$($pair[0])" }
    if (-not (Test-Path $pair[1])) { throw "missing required path: $($pair[1])" }
}
if (-not $GpuUuid) { throw "Provide -GpuUuid (get it with: nvidia-smi --query-gpu=uuid --format=csv,noheader)" }
if (-not $AllowBusyPorts) {
    foreach ($p in $Ports) {
        if (Test-PortBusy $p) { throw "port $p is in use; stop the other model server first (or pass -AllowBusyPorts if intentional)" }
    }
}

New-Item -ItemType Directory -Force -Path $OutDir, (Join-Path $OutDir "logs") | Out-Null

# ---------- llama.cpp ----------
Write-Host "=== llama.cpp: start on 8085 ==="
$llamaOut = Join-Path $OutDir "logs\llamacpp.out.log"
$llamaErr = Join-Path $OutDir "logs\llamacpp.err.log"
$llamaArgs = @("-m", $Model, "-ngl", "99", "--n-cpu-moe", "40", "-c", "131072",
    "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-t", "8", "-np", "1",
    "--reasoning", "off", "--alias", $ModelAlias, "--host", "127.0.0.1", "--port", "8085")
$llamaProc = Start-Process -FilePath $LlamaServer -ArgumentList $llamaArgs -RedirectStandardOutput $llamaOut -RedirectStandardError $llamaErr -PassThru -WindowStyle Hidden
Write-Host "llama.cpp pid=$($llamaProc.Id)"
Wait-Health "http://127.0.0.1:8085/health" 300
Invoke-Warmup "http://127.0.0.1:8085"
Run-Bench "llamacpp" "http://127.0.0.1:8085" $Trials "count" 4220 "llama.cpp -c131072 --n-cpu-moe 40 q8 KV in VRAM, 33K" (Join-Path $OutDir "llamacpp-33k.jsonl")
Run-Bench "llamacpp" "http://127.0.0.1:8085" $Trials "count" 0 "llama.cpp -c131072 --n-cpu-moe 40 q8 KV in VRAM, short-context" (Join-Path $OutDir "llamacpp-short.jsonl")
Stop-Port 8085
if (-not $llamaProc.HasExited) { Stop-Process -Id $llamaProc.Id -Force -ErrorAction SilentlyContinue }

# ---------- KVMem MTP=3 ----------
function Start-KvMem([int]$Drafts, [string]$Tag) {
    $out = Join-Path $OutDir "logs\kvmem-$Tag.out.log"
    $err = Join-Path $OutDir "logs\kvmem-$Tag.err.log"
    $kvArgs = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $KvMemStart,
        "-Backend", "polystrata", "-Model", $Model, "-Gpu", $GpuUuid,
        "-Port", "8084", "-ListenHost", "127.0.0.1", "-ModelAlias", $ModelAlias,
        "-Context", "262144", "-Budget", "16384", "-HostMiB", "12288",
        "-Prefill", "1024", "-MtpDrafts", $Drafts, "-ReasoningEffort", "high")
    $wrapper = Start-Process -FilePath "powershell.exe" -ArgumentList $kvArgs -RedirectStandardOutput $out -RedirectStandardError $err -PassThru -WindowStyle Hidden
    Write-Host "KVMem (MTP=$Drafts) wrapper pid=$($wrapper.Id)"
    Wait-Health "http://127.0.0.1:8084/health" 300
    Invoke-Warmup "http://127.0.0.1:8084"
    return $wrapper
}

Write-Host "=== KVMem: MTP=3 ==="
$kvProc = Start-KvMem 3 "mtp3"
Run-Bench "kvmem" "http://127.0.0.1:8084" $Trials "count" 4220 "KVMem v0.20.poly2 Context262144 Budget16384 HostMiB12288 MtpDrafts3" (Join-Path $OutDir "kvmem-mtp3-33k.jsonl")
if ($IncludeCode) {
    Run-Bench "kvmem" "http://127.0.0.1:8084" 2 "code" 4220 "KVMem v0.20.poly2 MtpDrafts3 code-task" (Join-Path $OutDir "kvmem-mtp3-code.jsonl")
}
if ($Include231K) {
    Run-Bench "kvmem" "http://127.0.0.1:8084" 1 "count" 29410 "KVMem v0.20.poly2 MtpDrafts3 231K" (Join-Path $OutDir "kvmem-mtp3-231k.jsonl")
}
Stop-Port 8084
if (-not $kvProc.HasExited) { Stop-Process -Id $kvProc.Id -Force -ErrorAction SilentlyContinue }

# ---------- KVMem MTP=0 ----------
Write-Host "=== KVMem: MTP=0 ==="
$kvProc = Start-KvMem 0 "mtp0"
Run-Bench "kvmem" "http://127.0.0.1:8084" $Trials "count" 4220 "KVMem v0.20.poly2 Context262144 Budget16384 HostMiB12288 MtpDrafts0" (Join-Path $OutDir "kvmem-mtp0-33k.jsonl")
Stop-Port 8084
if (-not $kvProc.HasExited) { Stop-Process -Id $kvProc.Id -Force -ErrorAction SilentlyContinue }

Write-Host "done. Raw JSONL in $OutDir"
Write-Host "summarize: & `"$Python`" `"$(Join-Path $PSScriptRoot 'summarize.py')`" --data-dir `"$OutDir`" --out-dir `"$OutDir`""
