#!/usr/bin/env python3
"""Summarize distractor-recall runs: group JSONL rows by stale_count x arm."""
import argparse
import glob
import json
import os
import statistics
import sys


def load_rows(paths):
    rows = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    r = json.loads(line)
                    r.setdefault("_file", os.path.basename(p))
                    rows.append(r)
    return rows


def fmt(v, nd=1):
    if v is None:
        return "-"
    if isinstance(v, float):
        return ("%." + str(nd) + "f") % v
    return str(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "distractor"))
    ap.add_argument("--glob", default="*.jsonl")
    ap.add_argument("--detail", action="store_true", help="print per-row detail for non-perfect rows")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.dir, args.glob)))
    rows = load_rows(files)
    if not rows:
        print("no rows found in %s" % args.dir)
        return 1

    groups = {}
    for r in rows:
        key = (r.get("stale_count") if r.get("stale_count") is not None else 0, r.get("engine") or r.get("arm"))
        groups.setdefault(key, []).append(r)

    print("stale_count | engine   | n | ok | literal_all | functional_all | avg_n_hits | stale_hits | prompt_tok | wall_s | recall_ms")
    print("------------|----------|---|----|-------------|----------------|------------|------------|------------|--------|----------")
    for key in sorted(groups, key=lambda k: (k[0], str(k[1]))):
        n, eng = key
        rs = groups[key]
        ok = [r for r in rs if not r.get("error")]
        lit = sum(1 for r in ok if r.get("all_details"))
        func = sum(1 for r in ok if r.get("functional_all"))
        nh = [r.get("n_hits") for r in ok if r.get("n_hits") is not None]
        sh = [r.get("n_stale_hits") for r in ok if r.get("n_stale_hits") is not None]
        pt = [r.get("prompt_tokens") for r in ok if r.get("prompt_tokens")]
        ws = [r.get("wall_s") for r in ok if r.get("wall_s") is not None]
        rm = []
        for r in ok:
            kv = r.get("kv") or {}
            if kv.get("kvmem_recall_ms") is not None:
                rm.append(kv["kvmem_recall_ms"])
        print("%11s | %-8s | %d | %s | %11s | %14s | %10s | %10s | %10s | %6s | %9s" % (
            n, eng, len(rs), sum(1 for r in ok if r.get("error") is None),
            "%d/%d" % (lit, len(ok)), "%d/%d" % (func, len(ok)),
            fmt(statistics.mean(nh)) if nh else "-",
            ("%s" % (sum(sh) / len(sh) if sh else "-")),
            fmt(statistics.mean(pt), 0) if pt else "-",
            fmt(statistics.mean(ws)) if ws else "-",
            fmt(statistics.mean(rm)) if rm else "-",
        ))

    if args.detail:
        print("\n=== non-perfect rows ===")
        bad = [r for r in rows if r.get("error") or not r.get("all_details") or not r.get("functional_all")]
        for r in bad:
            kv = r.get("kv") or {}
            print("N=%s arm=%s seed=%s err=%s hits=%s stale=%s func=%s fin=%s prompt_tok=%s recall_ms=%s file=%s" % (
                r.get("stale_count"), r.get("arm"), r.get("seed"), r.get("error"),
                r.get("literal_hits"), r.get("n_stale_hits"), r.get("functional_all"),
                r.get("finish_reason"), r.get("prompt_tokens"), kv.get("kvmem_recall_ms"),
                r.get("_file")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
