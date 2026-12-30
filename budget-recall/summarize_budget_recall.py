#!/usr/bin/env python3
"""Summarize budget_recall_bench.py JSONL results into a table + CSV."""
import argparse
import csv
import json
import os
import statistics
import sys


def load_rows(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def mean(vals):
    vals = [v for v in vals if v is not None]
    return round(statistics.mean(vals), 2) if vals else None


def summarize(arm, rows):
    ok = [r for r in rows if r.get("error") is None and r.get("literal_hits")]
    err = [r for r in rows if r.get("error") is not None]
    n = len(rows)
    if not ok:
        return {
            "arm": arm, "runs": n, "errors": len(err), "literal_all": None,
            "functional_all": None,
        }
    return {
        "arm": arm,
        "runs": n,
        "errors": len(err),
        "prompt_tokens": mean([r.get("prompt_tokens") for r in ok]),
        "completion_tokens": mean([r.get("completion_tokens") for r in ok]),
        "literal_all": "%d/%d" % (sum(1 for r in ok if r.get("all_details")), len(ok)),
        "functional_all": "%d/%d" % (sum(1 for r in ok if r.get("functional_all")), len(ok)),
        "salt": "%d/%d" % (sum(1 for r in ok if r["literal_hits"]["salt"]), len(ok)),
        "timeout": "%d/%d" % (sum(1 for r in ok if r["literal_hits"]["timeout"]), len(ok)),
        "header": "%d/%d" % (sum(1 for r in ok if r["literal_hits"]["header"]), len(ok)),
        "tag": "%d/%d" % (sum(1 for r in ok if r["literal_hits"]["tag"]), len(ok)),
        "wall_s": mean([r.get("wall_s") for r in ok]),
        "vram_peak_mib": mean([r.get("vram_peak_mib") for r in ok]),
        "prefill_tps": mean([r.get("prefill_tps") for r in ok]),
        "decode_tps": mean([r.get("decode_tps") for r in ok]),
        "recall_ms": mean([(r.get("kv") or {}).get("kvmem_recall_ms") for r in ok]),
        "kvmem_ms": mean([(r.get("kv") or {}).get("kvmem_ms") for r in ok]),
        "hit_rate": mean([(r.get("kv") or {}).get("hit_rate") for r in ok]),
        "first_wall_s": ok[0].get("wall_s"),
        "steady_wall_s": mean([r.get("wall_s") for r in ok[1:]]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
    ap.add_argument("--out-csv", default="")
    args = ap.parse_args()

    files = sorted(f for f in os.listdir(args.data_dir) if f.endswith(".jsonl"))
    if not files:
        print("no JSONL files in", args.data_dir)
        sys.exit(1)

    summaries = []
    for fn in files:
        arm = fn[:-6]
        rows = load_rows(os.path.join(args.data_dir, fn))
        if not rows:
            continue
        summaries.append(summarize(arm, rows))

    keys = ["arm", "runs", "errors", "literal_all", "functional_all", "salt", "timeout",
            "header", "tag", "prompt_tokens", "completion_tokens", "wall_s", "steady_wall_s",
            "first_wall_s", "prefill_tps", "decode_tps", "recall_ms", "kvmem_ms", "hit_rate",
            "vram_peak_mib"]
    print(" | ".join(keys))
    for s in summaries:
        print(" | ".join(str(s.get(k, "")) for k in keys))

    out_csv = args.out_csv or os.path.join(args.data_dir, "summary.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for s in summaries:
            w.writerow({k: s.get(k, "") for k in keys})
    print("\nwrote", out_csv)


if __name__ == "__main__":
    main()
