r"""Summarize the Qwen4 llama.cpp vs KVMem benchmark JSONL files.

Usage:
  python summarize.py --data-dir data --out-dir data
Writes per_trial.csv, summary.csv (all trials) and summary_steady.csv
(excludes the first trial of each group when n > 1, because the first large
request after a KVMem server start is a cold-cache run).
"""
import argparse
import csv
import glob
import json
import os
import statistics as st


def infer_task(row, fname):
    if row.get("task"):
        return row["task"]
    if "code" in fname:
        return "code"
    return "count"


def infer_context(fname):
    if "231k" in fname:
        return "231K"
    if "short" in fname:
        return "short"
    return "33K"


def as_float(x):
    return None if x is None else float(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    data_dir = os.path.abspath(args.data_dir)
    out_dir = os.path.abspath(args.out_dir or args.data_dir)
    os.makedirs(out_dir, exist_ok=True)

    rows = []
    for path in sorted(glob.glob(os.path.join(data_dir, "*.jsonl"))):
        fname = os.path.basename(path)
        for line in open(path, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            engine = r.get("engine")
            prefill = r.get("llama_prompt_tps") if engine == "llamacpp" else r.get("kv_prefill_tps")
            decode = r.get("llama_decode_tps") if engine == "llamacpp" else r.get("kv_decode_tps")
            kv = r.get("kv") or {}
            offered = kv.get("drafts_offered")
            accepted = kv.get("drafts_accepted")
            acc = round(100.0 * accepted / offered, 1) if offered else None
            rows.append({
                "file": fname,
                "engine": engine,
                "label": r.get("label"),
                "task": infer_task(r, fname),
                "context": infer_context(fname),
                "trial": r.get("trial"),
                "run_id": r.get("run_id"),
                "prompt_tokens": r.get("prompt_tokens"),
                "prefill_tps": prefill,
                "decode_tps": decode,
                "vram_peak_mib": r.get("vram_peak_mib"),
                "wall_s": r.get("wall_s"),
                "ttft_ms": kv.get("ttft_ms"),
                "mtp_offered": offered,
                "mtp_accepted": accepted,
                "mtp_accept_pct": acc,
                "finish_reason": r.get("finish_reason"),
                "error": r.get("error"),
            })

    per_trial = os.path.join(out_dir, "per_trial.csv")
    cols = ["file", "engine", "label", "task", "context", "trial", "run_id", "prompt_tokens",
            "prefill_tps", "decode_tps", "vram_peak_mib", "wall_s", "ttft_ms",
            "mtp_offered", "mtp_accepted", "mtp_accept_pct", "finish_reason", "error"]
    with open(per_trial, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    def summarize(rows, steady=False):
        groups = {}
        for r in rows:
            key = (r["file"], r["engine"], r["label"], r["task"], r["context"])
            groups.setdefault(key, []).append(r)
        out = []
        for key, rs in sorted(groups.items()):
            # Only KVMem shows a large cold first-request effect; llama.cpp trials are all kept.
            if steady and len(rs) > 1 and rs[0]["engine"] == "kvmem":
                rs = rs[1:]
            def stats(field):
                vals = [float(x[field]) for x in rs if x[field] is not None]
                if not vals:
                    return (None, None, None, None)
                mean = st.mean(vals)
                sd = st.stdev(vals) if len(vals) > 1 else 0.0
                return (round(mean, 2), round(sd, 2), round(min(vals), 2), round(max(vals), 2))
            p = stats("prefill_tps")
            d = stats("decode_tps")
            v = stats("vram_peak_mib")
            accs = [float(x["mtp_accept_pct"]) for x in rs if x["mtp_accept_pct"] is not None]
            pts = [int(x["prompt_tokens"]) for x in rs if x["prompt_tokens"] is not None]
            out.append({
                "file": key[0], "engine": key[1], "label": key[2], "task": key[3], "context": key[4],
                "n": len(rs),
                "prompt_tokens_mean": round(st.mean(pts)) if pts else None,
                "prefill_tps_mean": p[0], "prefill_tps_sd": p[1], "prefill_tps_min": p[2], "prefill_tps_max": p[3],
                "decode_tps_mean": d[0], "decode_tps_sd": d[1], "decode_tps_min": d[2], "decode_tps_max": d[3],
                "vram_peak_mib_mean": v[0], "vram_peak_mib_max": v[3],
                "mtp_accept_pct_mean": round(st.mean(accs), 1) if accs else None,
            })
        return out

    summary_cols = ["file", "engine", "label", "task", "context", "n", "prompt_tokens_mean",
                    "prefill_tps_mean", "prefill_tps_sd", "prefill_tps_min", "prefill_tps_max",
                    "decode_tps_mean", "decode_tps_sd", "decode_tps_min", "decode_tps_max",
                    "vram_peak_mib_mean", "vram_peak_mib_max", "mtp_accept_pct_mean"]
    for name, steady in (("summary.csv", False), ("summary_steady.csv", True)):
        with open(os.path.join(out_dir, name), "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=summary_cols)
            w.writeheader()
            w.writerows(summarize(rows, steady=steady))
    print("wrote", per_trial, os.path.join(out_dir, "summary.csv"), os.path.join(out_dir, "summary_steady.csv"))


if __name__ == "__main__":
    main()
