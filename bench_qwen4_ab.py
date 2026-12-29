r"""Controlled Qwen4-35B-A3B decode/prefill benchmark for llama.cpp vs KVMem.

Same model file, same synthetic ~33K-token prompt, unique run id per trial so the
prefix cache cannot serve the prompt. Uses only the Python standard library.

Usage:
  python bench_qwen4_ab.py --engine llamacpp --base-url http://127.0.0.1:8085 \
      --trials 3 --max-tokens 256 --out out\qwen4_ab_llamacpp.jsonl
  python bench_qwen4_ab.py --engine kvmem --base-url http://127.0.0.1:8084 \
      --trials 3 --max-tokens 256 --out out\qwen4_ab_kvmem.jsonl
"""
import argparse
import json
import os
import random
import subprocess
import threading
import time
import urllib.request
import uuid

HEADERS = {
    "count": (
        "Read the following hex dump carefully, then list the integers from 1 to 400, "
        "one per line, with no other text.\n\n"
    ),
    "code": (
        "Read the following hex dump, then write a complete Python program that "
        "implements a command-line calculator with add, subtract, multiply and divide, "
        "including input validation and a main loop. Output only code.\n\n"
    ),
}
HEADER = HEADERS["count"]
HEX_BLOCKS = 4220  # 33,001 raw tokens on the Qwen4 tokenizer; + chat template ~= 33,026


def build_prompt(run_id, hex_blocks, task="count"):
    rnd = random.Random(7)
    body = " ".join("%08x" % rnd.getrandbits(32) for _ in range(hex_blocks))
    return "Run id %s. %s%s" % (run_id, HEADERS[task], body)


def vram_used_mib():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            timeout=5,
        )
        return int(out.decode().strip().splitlines()[0])
    except Exception:
        return None


class VramSampler(threading.Thread):
    def __init__(self, interval=0.5):
        super().__init__(daemon=True)
        self.interval = interval
        self.samples = []
        self.stop_event = threading.Event()

    def run(self):
        while not self.stop_event.is_set():
            v = vram_used_mib()
            if v is not None:
                self.samples.append(v)
            self.stop_event.wait(self.interval)


def post_json(url, payload, timeout):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def get_json(url, timeout=30):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.load(r)


def fetch_kvmem_request(metrics_url, seen_ids, start_wall):
    # /metrics keeps a rolling list of finished requests; pick the newest unseen one
    # that finished after this trial started.
    for _ in range(10):
        m = get_json(metrics_url)
        reqs = m.get("requests") or []
        cands = [r for r in reqs if r.get("id") not in seen_ids and (r.get("time") or 0) >= start_wall - 5]
        if cands:
            r = max(cands, key=lambda x: x.get("time") or 0)
            seen_ids.add(r.get("id"))
            return r, m
        time.sleep(0.5)
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["llamacpp", "kvmem"], required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", default="qwen4")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--hex-blocks", type=int, default=HEX_BLOCKS)
    ap.add_argument("--task", choices=sorted(HEADERS), default="count")
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    seen_ids = set()
    rows = []
    for trial in range(1, args.trials + 1):
        run_id = uuid.uuid4().hex[:12]
        prompt = build_prompt(run_id, args.hex_blocks, args.task)
        payload = {
            "model": args.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": args.max_tokens,
            "temperature": 0,
            "stream": False,
            "ignore_eos": True,
        }
        sampler = VramSampler()
        sampler.start()
        start_wall = time.time()
        t0 = time.time()
        try:
            resp = post_json(args.base_url.rstrip("/") + "/v1/chat/completions", payload, args.timeout)
            wall = time.time() - t0
            err = None
        except Exception as e:
            resp = None
            wall = time.time() - t0
            err = repr(e)
        sampler.stop_event.set()
        sampler.join(timeout=3)

        row = {
            "engine": args.engine,
            "label": args.label,
            "task": args.task,
            "trial": trial,
            "run_id": run_id,
            "wall_s": round(wall, 2),
            "vram_peak_mib": max(sampler.samples) if sampler.samples else None,
            "vram_min_mib": min(sampler.samples) if sampler.samples else None,
            "error": err,
        }
        if resp is not None:
            usage = resp.get("usage") or {}
            timings = resp.get("timings") or {}
            msg = (resp.get("choices") or [{}])[0].get("message") or {}
            row["finish_reason"] = (resp.get("choices") or [{}])[0].get("finish_reason")
            row["prompt_tokens"] = usage.get("prompt_tokens")
            row["completion_tokens"] = usage.get("completion_tokens")
            row["content_chars"] = len(msg.get("content") or "")
            row["reasoning_chars"] = len(msg.get("reasoning_content") or "")
            if args.engine == "llamacpp":
                row["llama_prompt_n"] = timings.get("prompt_n")
                row["llama_prompt_ms"] = timings.get("prompt_ms")
                row["llama_prompt_tps"] = timings.get("prompt_per_second")
                row["llama_predicted_n"] = timings.get("predicted_n")
                row["llama_predicted_ms"] = timings.get("predicted_ms")
                row["llama_decode_tps"] = timings.get("predicted_per_second")
                row["llama_cache_n"] = timings.get("cache_n")
            else:
                m, metrics = fetch_kvmem_request(args.base_url.rstrip("/") + "/metrics", seen_ids, start_wall)
                if m:
                    row["kv"] = {
                        k: m.get(k)
                        for k in (
                            "id", "prompt_tokens", "prompt_read", "reused", "output_tokens",
                            "engine_generated", "finish", "prompt_ms", "decode_ms",
                            "prefill_compute_ms", "kvmem_ms", "kvmem_restore_ms",
                            "kvmem_paging_ms", "kvmem_checkpoint_ms", "kvmem_recall_ms",
                            "decode_tok_s", "hit_rate", "pcie_share", "ram_blobs",
                            "file_blobs", "drafts_offered", "drafts_accepted", "ttft_ms",
                            "cache_source", "restore_path", "actual_cached_tokens",
                        )
                    }
                    pt = m.get("prompt_tokens") or 0
                    pc = m.get("prefill_compute_ms") or 0
                    dm = m.get("decode_ms") or 0
                    ot = m.get("output_tokens") or 0
                    row["prompt_tokens"] = pt
                    row["completion_tokens"] = ot
                    row["kv_prefill_tps"] = round(pt / (pc / 1000.0), 2) if pc else None
                    row["kv_prompt_tps"] = round(pt / (m.get("prompt_ms") / 1000.0), 2) if m.get("prompt_ms") else None
                    row["kv_decode_tps"] = round(m.get("decode_tok_s") or (ot / (dm / 1000.0) if dm else 0), 2)
                    if metrics:
                        hw = metrics.get("hardware") or {}
                        row["kv_hw"] = {
                            k: hw.get(k)
                            for k in ("gpu_mem_used", "ram_used", "ram_total", "gpu_power",
                                      "gpu_temp", "gpu_sm_clock_mhz", "gpu_mem_clock_mhz")
                        }
        rows.append(row)
        with open(args.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps(row, ensure_ascii=False), flush=True)

    print("\n=== summary (%s) ===" % args.engine)
    for key in ("prompt_tokens", "llama_prompt_tps", "kv_prefill_tps", "llama_decode_tps", "kv_decode_tps", "wall_s", "vram_peak_mib"):
        vals = [r.get(key) for r in rows if r.get(key) is not None]
        if vals:
            print("%-18s n=%d mean=%.2f min=%.2f max=%.2f" % (key, len(vals), sum(vals) / len(vals), min(vals), max(vals)))


if __name__ == "__main__":
    main()
