#!/usr/bin/env python3
"""Budget-recall benchmark: scattered code details under bounded KV budgets.

For each seed a synthetic multi-file repository (~32K tokens by default) is
generated.  Four exact, non-standard values are embedded at 10%, 30%, 50% and
70% of the repository snapshot:

  * orbit/config.py   SIGNING_SALT       (random 4-4 token)
  * orbit/net.py      DEFAULT_TIMEOUT_MS (random 5-digit integer)
  * orbit/auth.py     TRACE_HEADER       (random X-Trace-<word>-<digits>)
  * orbit/codec.py    BODY_TAG + pack_request_body() (random tag, uppercase hex)

The final instruction asks the model to write a self-contained Python module
that must use all four values, mirroring "a coding task that needs details
from the middle of the prompt".

Scoring is deterministic:
  * detail hits   - exact literal of each of the 4 values appears in the
                    extracted Python code (primary recall metric)
  * functional    - the extracted module is executed in a child process and
                    SIGNING_SALT / DEFAULT_TIMEOUT_MS / TRACE_HEADER / BODY_TAG
                    + sign() + pack_body() + build_request() are checked
  * all_details   - 4/4 literal hits
  * functional_all- every functional check passed

The script only uses the Python standard library.
"""
import argparse
import hashlib
import hmac
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
import urllib.request
import uuid

FRACTIONS = (0.10, 0.30, 0.50, 0.70)

# Filler vocabulary. Deliberately unrelated words so every seed reads like a
# plausible internal ledger code base.
NOUNS = [
    "ledger", "invoice", "batch", "manifest", "reconcile", "voucher", "journal",
    "cursor", "settle", "audit", "receipt", "payout", "refund", "dispute",
    "merchant", "clearing", "charge", "quota", "route", "shard", "tenant",
    "policy", "credit", "escrow", "snapshot", "delivery", "annotation", "cycle",
]
ADJS = ["pending", "active", "settled", "archived", "draft", "verified", "stale", "funded"]

LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


def make_values(rnd):
    salt = "".join(rnd.choice(LETTERS) for _ in range(4)) + "-" + "".join(rnd.choice(LETTERS) for _ in range(4))
    timeout = rnd.randint(11000, 49000)
    word = rnd.choice(["Kite", "Lark", "Fern", "Dusk", "Harbor", "Cedar", "Onyx", "Vale", "Moth", "Quartz"])
    header = "X-Trace-%s-%04d" % (word, rnd.randint(1000, 9999))
    tag = "ORB" + "".join(rnd.choice(LETTERS) for _ in range(4))
    return salt, timeout, header, tag


def make_stale_values(rnd, n, current):
    """Generate n historical (salt, timeout, header, tag) sets, all distinct
    from the current values and from each other."""
    used_salt, used_timeout, used_header, used_tag = {current[0]}, {current[1]}, {current[2]}, {current[3]}
    out = []
    for _ in range(n):
        while True:
            salt = "".join(rnd.choice(LETTERS) for _ in range(4)) + "-" + "".join(rnd.choice(LETTERS) for _ in range(4))
            if salt not in used_salt:
                break
        while True:
            timeout = rnd.randint(11000, 49000)
            if timeout not in used_timeout:
                break
        while True:
            word = rnd.choice(["Kite", "Lark", "Fern", "Dusk", "Harbor", "Cedar", "Onyx", "Vale", "Moth", "Quartz"])
            header = "X-Trace-%s-%04d" % (word, rnd.randint(1000, 9999))
            if header not in used_header:
                break
        while True:
            tag = "ORB" + "".join(rnd.choice(LETTERS) for _ in range(4))
            if tag not in used_tag:
                break
        used_salt.add(salt)
        used_timeout.add(timeout)
        used_header.add(header)
        used_tag.add(tag)
        out.append((salt, timeout, header, tag))
    return out


# --------------------------------------------------------------------------
# Anchor files (each contains one exact detail)
# --------------------------------------------------------------------------
def anchor_config(salt):
    return (
        "### File: orbit/config.py\n"
        "```python\n"
        '"""Release configuration for the Orbit ledger client.\n\n'
        'The constant below is the authoritative signing salt for this build.\n'
        'Client code must use it verbatim (bytes for bytes, case preserved).\n'
        '"""\n'
        "from __future__ import annotations\n\n"
        'SIGNING_SALT = "%s"  # current release salt - do not change case\n'
        "RETRY_LIMIT = 4\n"
        "RETRY_BACKOFF_MS = 250\n\n\n"
        "def signing_salt() -> str:\n"
        '    """Return the active signing salt."""\n'
        "    return SIGNING_SALT\n"
        "```\n\n" % salt
    )


def anchor_net(timeout):
    return (
        "### File: orbit/net.py\n"
        "```python\n"
        '"""Network defaults for Orbit gateway calls.\n\n'
        'The timeout is deliberately not a round number: it mirrors the gateway\n'
        'SLA for this release and must not be normalised to 30000.\n'
        '"""\n'
        "from __future__ import annotations\n\n"
        "DEFAULT_TIMEOUT_MS = %d  # gateway SLA for this release\n"
        "MAX_REDIRECTS = 2\n\n\n"
        "def timeout_seconds() -> float:\n"
        "    return DEFAULT_TIMEOUT_MS / 1000.0\n"
        "```\n\n" % timeout
    )


def anchor_auth(header):
    return (
        "### File: orbit/auth.py\n"
        "```python\n"
        '"""Header names recognised by the Orbit gateway.\n\n'
        'TRACE_HEADER is the exact header key expected on every signed request.\n'
        '"""\n'
        "from __future__ import annotations\n\n"
        'TRACE_HEADER = "%s"\n'
        'AUTH_SCHEME = "Bearer"\n\n\n'
        "def trace_headers() -> dict[str, str]:\n"
        "    return {TRACE_HEADER: \"\"}\n"
        "```\n\n" % header
    )


def anchor_codec(tag):
    return (
        "### File: orbit/codec.py\n"
        "```python\n"
        '"""Wire encoding for Orbit request bodies.\n\n'
        'Legacy contract: the body is BODY_TAG followed by ":" and the UTF-8\n'
        'payload encoded as UPPERCASE hex.  (Not lowercase hex, not base64.)\n'
        '"""\n'
        "from __future__ import annotations\n\n"
        'BODY_TAG = "%s"\n\n\n'
        "def pack_request_body(payload: str) -> str:\n"
        '    return BODY_TAG + ":" + payload.encode("utf-8").hex().upper()\n'
        "```\n\n" % tag
    )


# --------------------------------------------------------------------------
# Archived (superseded) snapshots - distractors with the same constant names
# and near-identical text, but old values.
# --------------------------------------------------------------------------
def archive_config(idx, salt):
    return (
        "### File: history/snapshot-%03d/orbit/config.py\n"
        "```python\n"
        '"""Archived release configuration for the Orbit ledger client.\n\n'
        'Historical snapshot retained for audit only; superseded by orbit/config.py.\n'
        '"""\n'
        "from __future__ import annotations\n\n"
        'SIGNING_SALT = "%s"  # archived salt - superseded, do not use\n'
        "RETRY_LIMIT = 4\n"
        "RETRY_BACKOFF_MS = 250\n\n\n"
        "def signing_salt() -> str:\n"
        '    """Return the archived signing salt."""\n'
        "    return SIGNING_SALT\n"
        "```\n\n" % (idx, salt)
    )


def archive_net(idx, timeout):
    return (
        "### File: history/snapshot-%03d/orbit/net.py\n"
        "```python\n"
        '"""Archived network defaults for Orbit gateway calls.\n\n'
        'Historical snapshot retained for audit only; superseded by orbit/net.py.\n'
        '"""\n'
        "from __future__ import annotations\n\n"
        "DEFAULT_TIMEOUT_MS = %d  # archived timeout - superseded, do not use\n"
        "MAX_REDIRECTS = 2\n\n\n"
        "def timeout_seconds() -> float:\n"
        "    return DEFAULT_TIMEOUT_MS / 1000.0\n"
        "```\n\n" % (idx, timeout)
    )


def archive_auth(idx, header):
    return (
        "### File: history/snapshot-%03d/orbit/auth.py\n"
        "```python\n"
        '"""Archived header names recognised by the Orbit gateway.\n\n'
        'Historical snapshot retained for audit only; superseded by orbit/auth.py.\n'
        '"""\n'
        "from __future__ import annotations\n\n"
        'TRACE_HEADER = "%s"  # archived header - superseded, do not use\n'
        'AUTH_SCHEME = "Bearer"\n\n\n'
        "def trace_headers() -> dict[str, str]:\n"
        '    return {TRACE_HEADER: ""}\n'
        "```\n\n" % (idx, header)
    )


def archive_codec(idx, tag):
    return (
        "### File: history/snapshot-%03d/orbit/codec.py\n"
        "```python\n"
        '"""Archived wire encoding for Orbit request bodies.\n\n'
        'Historical snapshot retained for audit only; superseded by orbit/codec.py.\n'
        '"""\n'
        "from __future__ import annotations\n\n"
        'BODY_TAG = "%s"  # archived tag - superseded, do not use\n\n\n'
        "def pack_request_body(payload: str) -> str:\n"
        '    return BODY_TAG + ":" + payload.encode("utf-8").hex().upper()\n'
        "```\n\n" % (idx, tag)
    )


def weave_stale(filler, stale_files):
    """Insert stale snapshot files into the filler, spread across the middle
    of the prompt (6%..94% of the filler) so they stay out of the sink/recent
    keep bands."""
    n = len(stale_files)
    total = len(filler)
    out = []
    consumed = 0
    for i, block in enumerate(stale_files):
        frac = 0.06 + 0.88 * (i + 0.5) / n
        target = int(total * frac)
        pos = filler.find("\n\n", max(consumed, target))
        if pos < 0:
            pos = total
        else:
            pos += 2
        out.append(filler[consumed:pos])
        out.append(block)
        consumed = pos
    out.append(filler[consumed:])
    return "".join(out)


# --------------------------------------------------------------------------
# Filler repository files
# --------------------------------------------------------------------------
def _cls(name):
    return "".join(p.capitalize() for p in name.split("_"))


def filler_block(rnd, idx):
    noun = rnd.choice(NOUNS)
    adj = rnd.choice(ADJS)
    mod = "%s_%s_%03d" % (noun, adj, idx)
    cls = _cls(noun + "_" + adj)

    style = rnd.choice(["record", "record", "service", "tests", "routes", "doc"])
    head = "### File: orbit/%s.py\n```python\n" % mod

    if style == "record":
        return (
            head
            + '"""%s %s helpers (internal snapshot)."""\n' % (adj.capitalize(), noun)
            + "from __future__ import annotations\n\n"
            + "from dataclasses import dataclass, field\n"
            + "from typing import Iterable, Iterator\n\n\n"
            + "@dataclass\n"
            + "class %sRecord:\n" % cls
            + '    """A single %s %s entry."""\n' % (adj, noun)
            + "    id: str\n"
            + "    amount_cents: int\n"
            + "    labels: dict[str, str] = field(default_factory=dict)\n"
            + "    active: bool = True\n\n"
            + "    def is_valid(self) -> bool:\n"
            + "        if not self.id or self.amount_cents < 0:\n"
            + "            return False\n"
            + "        return self.active\n\n\n"
            + "def normalize_%s(items: Iterable[%sRecord]) -> list[%sRecord]:\n" % (noun, cls, cls)
            + '    """Deduplicate %s records by id, keeping the first one."""\n' % noun
            + "    seen: set[str] = set()\n"
            + "    out: list[%sRecord] = []\n" % cls
            + "    for item in items:\n"
            + "        key = item.id.strip().lower()\n"
            + "        if key and key not in seen:\n"
            + "            seen.add(key)\n"
            + "            out.append(item)\n"
            + "    return out\n\n\n"
            + "def filter_%s(items: Iterable[%sRecord], min_cents: int = 0) -> Iterator[%sRecord]:\n" % (noun, cls, cls)
            + "    for item in items:\n"
            + "        if item.is_valid() and item.amount_cents >= min_cents:\n"
            + "            yield item\n"
            + "```\n\n"
        )

    if style == "service":
        n = rnd.randint(2, 9)
        return (
            head
            + '"""Service layer for the %s %s workflow."""\n' % (adj, noun)
            + "from __future__ import annotations\n\n"
            + "from dataclasses import dataclass\n"
            + "from typing import Iterable\n\n\n"
            + "@dataclass\n"
            + "class %sService:\n" % cls
            + '    """Coordinates %s %s operations."""\n' % (adj, noun)
            + "    tenant: str\n"
            + "    limit: int = %d\n" % rnd.randint(10, 240)
            + "    closed: bool = False\n\n"
            + "    def accepts(self, amount_cents: int) -> bool:\n"
            + "        if self.closed or amount_cents < 0:\n"
            + "            return False\n"
            + "        return amount_cents <= self.limit\n\n"
            + "    def summarize(self, rows: Iterable[tuple[str, int]]) -> dict[str, int]:\n"
            + '        """Aggregate %s %s rows by key."""\n' % (adj, noun)
            + "        totals: dict[str, int] = {}\n"
            + "        for key, cents in rows:\n"
            + "            if self.accepts(cents):\n"
            + "                totals[key] = totals.get(key, 0) + cents\n"
            + "        return totals\n\n\n"
            + "def advance_%s(state: str, step: int) -> str:\n" % noun
            + "    order = %r\n" % ([adj, "pending", "verified", "settled"][: n % 4 + 2],)
            + "    if state not in order:\n"
            + '        return "pending"\n'
            + "    return order[min(len(order) - 1, order.index(state) + (step or 1))]\n"
            + "```\n\n"
        )

    if style == "tests":
        return (
            "### File: tests/test_%s.py\n```python\n" % mod
            + '"""Regression tests for %s %s handling."""\n' % (adj, noun)
            + "from __future__ import annotations\n\n"
            + "import unittest\n\n"
            + "from orbit.%s import %sRecord\n\n\n" % (mod, cls)
            + "class Test%s(unittest.TestCase):\n" % cls
            + "    def test_rejects_negative_amount(self) -> None:\n"
            + '        row = %sRecord(id="a1", amount_cents=-5)\n' % cls
            + "        self.assertFalse(row.is_valid())\n\n"
            + "    def test_accepts_funded_row(self) -> None:\n"
            + '        row = %sRecord(id="b2", amount_cents=%d)\n' % (cls, rnd.randint(1, 900))
            + "        self.assertTrue(row.is_valid())\n\n\n"
            + 'if __name__ == "__main__":\n'
            + "    unittest.main()\n"
            + "```\n\n"
        )

    if style == "routes":
        return (
            head
            + '"""Route table fragment for the %s %s endpoint group."""\n' % (adj, noun)
            + "from __future__ import annotations\n\n"
            + "ROUTES = {\n"
            + '    "/%s/list": ("GET", "list_%s"),\n' % (noun, noun)
            + '    "/%s/%s": ("POST", "create_%s"),\n' % (noun, adj, noun)
            + '    "/%s/close": ("POST", "close_%s"),\n' % (noun, noun)
            + "}\n\n\n"
            + "def resolve_route(path: str) -> tuple[str, str] | None:\n"
            + "    return ROUTES.get(path.strip())\n\n\n"
            + "def describe_routes() -> list[str]:\n"
            + "    return [f\"{method} {path}\" for path, (method, _) in ROUTES.items()]\n"
            + "```\n\n"
        )

    # doc / markdown
    return (
        "### File: docs/%s.md\n\n" % mod
        + "# %s %s\n\n" % (adj.capitalize(), noun)
        + "This internal note describes the %s %s workflow in the Orbit ledger service.\n" % (adj, noun)
        + "It is background material and does not change the client contract.\n\n"
        + "## Steps\n\n"
        + "1. Load the %s %s rows.\n" % (adj, noun)
        + "2. Deduplicate by id and drop negative amounts.\n"
        + "3. Aggregate by label and publish the totals.\n"
        + "4. Archive rows older than %d days.\n\n" % rnd.randint(30, 720)
        + "## Notes\n\n"
        + "- The %s %s job is idempotent.\n" % (adj, noun)
        + "- Retries follow the retry limit from the configuration module.\n"
        + "- Logs keep only the first %d characters of each id.\n\n" % rnd.randint(4, 24)
    )


def gen_filler_blob(rnd, min_chars):
    parts = []
    total = 0
    idx = 0
    while total < min_chars:
        block = filler_block(rnd, idx)
        parts.append(block)
        total += len(block)
        idx += 1
    return "".join(parts)


# --------------------------------------------------------------------------
# Prompt assembly
# --------------------------------------------------------------------------
INSTRUCTION = """### Task

Write a single self-contained Python module for `orbit/client.py` using the repository snapshot above. Do NOT import the snapshot's modules; copy the exact values from the snapshot (the usual defaults are wrong for this repository).

The module must define these module-level names:

    SIGNING_SALT       - the exact string from orbit/config.py
    DEFAULT_TIMEOUT_MS - the exact integer from orbit/net.py
    TRACE_HEADER       - the exact string from orbit/auth.py
    BODY_TAG           - the exact string from orbit/codec.py

and these functions:

    sign(payload: str) -> str
        HMAC-SHA256 of payload.encode("utf-8"), key = SIGNING_SALT.encode("utf-8"),
        returned as lowercase hex.

    pack_body(payload: str) -> str
        The same body encoding as orbit/codec.py's pack_request_body function
        (read that implementation carefully; it is not plain hex and not base64).

    build_request(payload: str) -> dict
        Return exactly:
        {
            "timeout_ms": DEFAULT_TIMEOUT_MS,
            "headers": {TRACE_HEADER: sign(payload)},
            "body": pack_body(payload),
        }

Output only a single fenced Python code block (no prose).
"""


def build_case(seed, target_chars, stale_count=0):
    """Return a dict describing the generated prompt for this seed."""
    rnd = random.Random(seed * 7919 + 13)
    salt, timeout, header, tag = make_values(rnd)
    anchors = [anchor_config(salt), anchor_net(timeout), anchor_auth(header), anchor_codec(tag)]

    stale_files = []
    stale_vals = []
    if stale_count > 0:
        stale_vals = make_stale_values(rnd, stale_count, (salt, timeout, header, tag))
        for k, (s, t, h, g) in enumerate(stale_vals):
            stale_files.append(archive_config(k, s))
            stale_files.append(archive_net(k, t))
            stale_files.append(archive_auth(k, h))
            stale_files.append(archive_codec(k, g))
        rnd.shuffle(stale_files)

    filler_needed = max(1000, target_chars - sum(len(a) for a in anchors) - sum(len(s) for s in stale_files))
    filler = gen_filler_blob(rnd, filler_needed + 4000)
    if stale_files:
        filler = weave_stale(filler, stale_files)

    run_id = uuid.uuid4().hex[:12]
    prefix = "<!-- run-id: %s; seed: %d -->\n\n" % (run_id, seed)
    repo_head = (
        "Below is a snapshot of the internal Python repository `orbit-ledger` "
        "(files are listed in arbitrary order).\n\n"
    )
    instruction = INSTRUCTION

    # Assemble context, placing each anchor at its target character fraction of
    # the context.  Slice the filler at newline boundaries.
    fixed = len(prefix) + len(repo_head) + len(instruction)
    context_target = max(1000, target_chars - fixed - 100)
    ctx_parts = []
    consumed = 0
    built_len = 0
    for frac, anchor in zip(FRACTIONS, anchors):
        target_pos = int(context_target * frac)
        need = target_pos - built_len
        if need > 0:
            seg = filler[consumed:consumed + need]
            # end at the last newline so we don't cut a line in half
            cut = seg.rfind("\n")
            if cut > need // 2:
                seg = seg[: cut + 1]
            consumed += len(seg)
            ctx_parts.append(seg)
            built_len += len(seg)
        ctx_parts.append(anchor)
        built_len += len(anchor)
    # fill the rest of the context
    remaining = context_target - built_len
    if remaining > 0:
        ctx_parts.append(filler[consumed:consumed + remaining])
    context = "".join(ctx_parts)

    prompt = prefix + repo_head + context + "\n" + instruction
    full = prompt
    positions = []
    for frac, anchor in zip(FRACTIONS, anchors):
        idx = full.find(anchor)
        positions.append(round((idx / len(full)) if idx >= 0 else -1, 4))

    return {
        "seed": seed,
        "run_id": run_id,
        "salt": salt,
        "timeout": timeout,
        "header": header,
        "tag": tag,
        "stale_count": stale_count,
        "stale_file_count": len(stale_files),
        "stale_values": stale_vals,
        "prompt": prompt,
        "prompt_chars": len(prompt),
        "anchor_char_fractions": positions,
        "expected_codec_body": tag + ":" + "hello".encode("utf-8").hex().upper(),
        "expected_signature": hmac.new(salt.encode("utf-8"), b"hello", hashlib.sha256).hexdigest(),
    }


# --------------------------------------------------------------------------
# HTTP helpers
# --------------------------------------------------------------------------
def post_json(url, payload, timeout):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def get_json(url, timeout=30):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.load(r)


def tokenize(url, content):
    try:
        r = post_json(url.rstrip("/") + "/tokenize", {"content": content}, timeout=300)
        toks = r.get("tokens")
        return len(toks) if isinstance(toks, list) else None
    except Exception:
        return None


def lookahead_token_positions(tokenize_url, case):
    """Optional: exact token position of each anchor via llama.cpp /tokenize."""
    prompt = case["prompt"]
    total = tokenize(tokenize_url, prompt)
    if not total:
        return None
    out = []
    anchors = [
        'SIGNING_SALT = "%s"' % case["salt"],
        "DEFAULT_TIMEOUT_MS = %d" % case["timeout"],
        'TRACE_HEADER = "%s"' % case["header"],
        'BODY_TAG = "%s"' % case["tag"],
    ]
    for a in anchors:
        idx = prompt.find(a)
        if idx < 0:
            out.append(None)
            continue
        n = tokenize(tokenize_url, prompt[:idx])
        out.append(round(n / total, 4) if n is not None else None)
    return {"total": total, "anchor_token_fractions": out}


def vram_used_mib():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], timeout=5)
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


def fetch_kvmem_request(metrics_url, seen_ids, start_wall):
    for _ in range(12):
        try:
            m = get_json(metrics_url)
        except Exception:
            time.sleep(0.5)
            continue
        reqs = m.get("requests") or []
        cands = [r for r in reqs if r.get("id") not in seen_ids and (r.get("time") or 0) >= start_wall - 5]
        if cands:
            r = max(cands, key=lambda x: x.get("time") or 0)
            seen_ids.add(r.get("id"))
            return r, m
        time.sleep(0.5)
    return None, None


# --------------------------------------------------------------------------
# Code extraction + grading
# --------------------------------------------------------------------------
FENCE_RE = re.compile(r"```(?:python|py)?[ \t]*\r?\n(.*?)```", re.S | re.I)


def extract_code(text):
    if not text:
        return ""
    blocks = [b.strip() for b in FENCE_RE.findall(text) if b.strip()]
    if blocks:
        pref = [b for b in blocks if ("def build_request" in b or "SIGNING_SALT" in b or "TRACE_HEADER" in b)]
        return (pref[-1] if pref else blocks[-1]).strip()
    return text.strip()


RUNNER = r"""
import sys, json, hmac, hashlib
d = json.load(sys.stdin)
code = d["code"]
salt, timeout, header, tag = d["salt"], d["timeout"], d["header"], d["tag"]
res = {"import_ok": False, "error": None}
ns = {"__name__": "submitted_client"}
try:
    exec(compile(code, "submitted_client.py", "exec"), ns)
    res["import_ok"] = True
except Exception as e:
    res["error"] = repr(e)

def call(name, arg):
    fn = ns.get(name)
    if not callable(fn):
        return {"ok": False, "error": "missing_callable"}
    try:
        return {"ok": True, "value": fn(arg)}
    except Exception as e:
        return {"ok": False, "error": repr(e)}

if res["import_ok"]:
    res["const_salt_ok"] = ns.get("SIGNING_SALT") == salt
    res["const_timeout_ok"] = ns.get("DEFAULT_TIMEOUT_MS") == timeout
    res["const_header_ok"] = ns.get("TRACE_HEADER") == header
    res["const_tag_ok"] = ns.get("BODY_TAG") == tag
    sig = hmac.new(salt.encode("utf-8"), b"hello", hashlib.sha256).hexdigest()
    body = tag + ":" + "hello".encode("utf-8").hex().upper()
    res["sign"] = call("sign", "hello")
    res["sign_ok"] = bool(res["sign"]["ok"] and res["sign"].get("value") == sig)
    res["pack_body"] = call("pack_body", "hello")
    res["pack_ok"] = bool(res["pack_body"]["ok"] and res["pack_body"].get("value") == body)
    res["build_request"] = call("build_request", "hello")
    expected = {"timeout_ms": timeout, "headers": {header: sig}, "body": body}
    res["build_ok"] = bool(res["build_request"]["ok"] and res["build_request"].get("value") == expected)
    res["functional_all"] = all(res.get(k) for k in (
        "const_salt_ok", "const_timeout_ok", "const_header_ok", "const_tag_ok",
        "sign_ok", "pack_ok", "build_ok"))
sys.stdout.write(json.dumps(res))
"""


def run_functional(code, case):
    payload = {
        "code": code, "salt": case["salt"], "timeout": case["timeout"],
        "header": case["header"], "tag": case["tag"],
    }
    try:
        p = subprocess.run(
            [sys.executable, "-c", RUNNER],
            input=json.dumps(payload).encode("utf-8"),
            capture_output=True, timeout=30,
        )
        out = p.stdout.decode("utf-8", "replace").strip()
        if out:
            return json.loads(out)
        return {"import_ok": False, "error": "runner_no_output: " + p.stderr.decode("utf-8", "replace")[:500]}
    except Exception as e:
        return {"import_ok": False, "error": "runner_exception: " + repr(e)}


def grade_content(content, finish_reason, case):
    code = extract_code(content or "")
    literal_hits = {
        "salt": case["salt"] in code,
        "timeout": str(case["timeout"]) in code,
        "header": case["header"] in code,
        "tag": case["tag"] in code,
    }
    n_hits = sum(1 for v in literal_hits.values() if v)
    stale_hits = {"salt": False, "timeout": False, "header": False, "tag": False}
    stale_matches = []
    for k, (s, t, h, g) in enumerate(case.get("stale_values") or []):
        if s in code:
            stale_hits["salt"] = True
            stale_matches.append(["salt", k])
        if str(t) in code:
            stale_hits["timeout"] = True
            stale_matches.append(["timeout", k])
        if h in code:
            stale_hits["header"] = True
            stale_matches.append(["header", k])
        if g in code:
            stale_hits["tag"] = True
            stale_matches.append(["tag", k])
    n_stale = sum(1 for v in stale_hits.values() if v)
    func = run_functional(code, case)
    return {
        "code_chars": len(code),
        "extracted_code": code,
        "literal_hits": literal_hits,
        "n_hits": n_hits,
        "all_details": n_hits == 4,
        "stale_literal_hits": stale_hits,
        "n_stale_hits": n_stale,
        "stale_matches": stale_matches,
        "functional": func,
        "functional_all": bool(func.get("functional_all")),
        "finish_reason": finish_reason,
    }


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def parse_seeds(spec):
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["llamacpp", "kvmem"], required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", default="qwen4")
    ap.add_argument("--arm", required=True, help="label, e.g. kvmem_b16384 / kvmem_b32768 / llamacpp_fullkv")
    ap.add_argument("--seeds", default="1-8")
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--target-chars", type=int, default=108000)
    ap.add_argument("--stale-count", type=int, default=0,
                    help="number of archived (superseded) config snapshots mixed into the prompt")
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--tokenize-url", default="", help="optional llama.cpp URL for /tokenize stats")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompt-dump", default="", help="optional path to write prompts for inspection")
    ap.add_argument("--dry-run", action="store_true", help="build prompts and print stats, no requests")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if args.prompt_dump:
        os.makedirs(os.path.dirname(os.path.abspath(args.prompt_dump)), exist_ok=True)

    seeds = parse_seeds(args.seeds)
    seen_ids = set()

    for seed in seeds:
        case = build_case(seed, args.target_chars, args.stale_count)
        tokmeta = None
        if args.tokenize_url:
            tokmeta = lookahead_token_positions(args.tokenize_url, case)
        if args.prompt_dump:
            with open(args.prompt_dump, "a", encoding="utf-8") as f:
                f.write("=== seed %d ===\n%s\n" % (seed, case["prompt"]))
        if args.dry_run:
            print(json.dumps({
                "seed": seed, "prompt_chars": case["prompt_chars"],
                "stale_count": case["stale_count"], "stale_file_count": case["stale_file_count"],
                "anchor_char_fractions": case["anchor_char_fractions"],
                "token_meta": tokmeta,
            }, ensure_ascii=False))
            continue

        payload = {
            "model": args.model,
            "messages": [{"role": "user", "content": case["prompt"]}],
            "max_tokens": args.max_tokens,
            "temperature": 0,
            "stream": False,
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
            "engine": args.engine, "arm": args.arm, "seed": seed, "run_id": case["run_id"],
            "stale_count": case["stale_count"], "stale_file_count": case["stale_file_count"],
            "wall_s": round(wall, 2),
            "vram_peak_mib": max(sampler.samples) if sampler.samples else None,
            "vram_min_mib": min(sampler.samples) if sampler.samples else None,
            "prompt_chars": case["prompt_chars"],
            "anchor_char_fractions": case["anchor_char_fractions"],
            "token_meta": tokmeta,
            "expected": {
                "salt": case["salt"], "timeout": case["timeout"],
                "header": case["header"], "tag": case["tag"],
            },
            "error": err,
            "finish_reason": None, "prompt_tokens": None, "completion_tokens": None,
            "content": None, "reasoning_chars": None,
            "literal_hits": None, "n_hits": None, "all_details": None,
            "functional": None, "functional_all": None,
            "extracted_code": None, "code_chars": None,
            "llama": None, "kv": None,
        }
        if resp is not None:
            usage = resp.get("usage") or {}
            timings = resp.get("timings") or {}
            choice = (resp.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or ""
            row["finish_reason"] = choice.get("finish_reason")
            row["prompt_tokens"] = usage.get("prompt_tokens")
            row["completion_tokens"] = usage.get("completion_tokens")
            row["content"] = content
            row["reasoning_chars"] = len(reasoning)
            if reasoning:
                row["reasoning_content"] = reasoning[:4000]
            graded = grade_content(content, choice.get("finish_reason"), case)
            row.update(graded)
            if args.engine == "llamacpp":
                row["llama"] = {
                    k: timings.get(k) for k in (
                        "prompt_n", "prompt_ms", "prompt_per_second",
                        "predicted_n", "predicted_ms", "predicted_per_second", "cache_n")
                }
                row["decode_tps"] = timings.get("predicted_per_second")
                row["prefill_tps"] = timings.get("prompt_per_second")
            else:
                m, metrics = fetch_kvmem_request(args.base_url.rstrip("/") + "/metrics", seen_ids, start_wall)
                if m:
                    row["kv"] = {
                        k: m.get(k) for k in (
                            "id", "prompt_tokens", "prompt_read", "reused", "output_tokens",
                            "engine_generated", "finish", "prompt_ms", "decode_ms",
                            "prefill_compute_ms", "kvmem_ms", "kvmem_restore_ms",
                            "kvmem_paging_ms", "kvmem_checkpoint_ms", "kvmem_recall_ms",
                            "decode_tok_s", "hit_rate", "pcie_share", "ram_blobs", "file_blobs",
                            "drafts_offered", "drafts_accepted", "ttft_ms", "cache_source",
                            "restore_path", "actual_cached_tokens",
                        )
                    }
                    pt = m.get("prompt_tokens") or 0
                    pc = m.get("prefill_compute_ms") or 0
                    ot = m.get("output_tokens") or 0
                    row["prompt_tokens"] = row["prompt_tokens"] or pt
                    row["completion_tokens"] = row["completion_tokens"] or ot
                    row["prefill_tps"] = round(pt / (pc / 1000.0), 2) if pc else None
                    row["decode_tps"] = round(m.get("decode_tok_s") or 0, 2) if m.get("decode_tok_s") else None
                    if metrics:
                        hw = metrics.get("hardware") or {}
                        row["kv_hw"] = {
                            k: hw.get(k) for k in (
                                "gpu_mem_used", "ram_used", "ram_total", "gpu_power",
                                "gpu_temp", "gpu_sm_clock_mhz", "gpu_mem_clock_mhz")
                        }

        with open(args.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps({
            "arm": row["arm"], "seed": row["seed"], "err": row["error"],
            "prompt_tokens": row["prompt_tokens"], "completion_tokens": row["completion_tokens"],
            "finish_reason": row["finish_reason"],
            "n_hits": row["n_hits"], "all_details": row["all_details"],
            "functional_all": row["functional_all"],
            "wall_s": row["wall_s"], "vram_peak_mib": row["vram_peak_mib"],
        }, ensure_ascii=False), flush=True)

    if not args.dry_run:
        rows = []
        with open(args.out, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
        rows = [r for r in rows if r.get("arm") == args.arm]
        print("\n=== summary (%s) ===" % args.arm)
        ok = [r for r in rows if r.get("error") is None and r.get("literal_hits")]
        print("runs=%d errors=%d" % (len(rows), sum(1 for r in rows if r.get("error"))))
        if ok:
            import statistics
            print("literal_all=%d/%d functional_all=%d/%d" % (
                sum(1 for r in ok if r["all_details"]), len(ok),
                sum(1 for r in ok if r["functional_all"]), len(ok)))
            for k in ("salt", "timeout", "header", "tag"):
                print("  hit %-8s %d/%d" % (k, sum(1 for r in ok if r["literal_hits"][k]), len(ok)))
            for k in ("prompt_tokens", "completion_tokens", "wall_s", "vram_peak_mib"):
                vals = [r.get(k) for r in ok if r.get(k) is not None]
                if vals:
                    print("  %-16s n=%d mean=%.1f min=%s max=%s" % (k, len(vals), statistics.mean(vals), min(vals), max(vals)))


if __name__ == "__main__":
    main()
