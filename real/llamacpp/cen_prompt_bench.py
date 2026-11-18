#!/usr/bin/env python3
"""aion/real/llamacpp/cen_prompt_bench.py — the CEN PROMPT-SHAPE benchmark.

The CEN's job is narrow and testable: a fuzzy natural-language request becomes
ONE strict Prolog goal the immutable axiom core can actually solve. The live
run's M6 measured 124/259 = 0.4788 aggregate hit rate with 114 of 540 calls
DECLINED (``real/metacircular/results.json``). This bench asks one question
only: does the PROMPT SHAPE move those two numbers, and at what cost to the
DIVERSITY of the goals the seat emits?

WHAT IS MEASURED, per variant, over a fixed corpus (``cen_prompt_bench.jsonl``):

  solved rate    the goal parses AND the real axiom core answers it
                 (``status == "ok"`` — bindings, or a ground yes). A ``fail``
                 is the guard CLOSING, not a broken seat: parsed, not solved.
  declined rate  with a reason histogram — ``no-goal`` (prose, no goal-shaped
                 line), ``juxtaposed`` (a goal-shaped line whose operands sit
                 side by side with whitespace only, the class that killed the
                 diagnostic run), ``junk-prefix`` (a conjunction in front of a
                 goal), ``empty`` (the thought ate the budget), and
                 ``unparseable`` (the goal reached the engine and SWI rejected
                 it — the only one of these that is a RED).
  diversity      mean goal node-count and DISTINCT-goal count. This is the
                 anti-gaming watch: a prompt that raises the solved rate by
                 making every answer the same easy goal is gaming, and the
                 variant is REJECTED rather than shipped.
  latency        end-to-end wall time per call (request write -> parsed goal).

THE PRODUCTION PATH IS THE MEASUREMENT. The request body comes from
``DistillCen.request_body`` and the answer is read by ``DistillCen.parse_reply``
— i.e. the production ``_GOAL_PROMPT`` reader (``extract_goal_text``), not a
parallel one written here. The transport is written here rather than calling
``DistillCen.translate`` for one reason: the response's ``usage`` block is what
makes a "4k context" claim checkable (``prompt_tokens``), and ``translate``
drops it.

HONESTY NOTES a reader needs to keep the numbers in proportion:

* A goal naming a SWI BUILTIN (``member/2``, ``append/3``) is answered by the
  engine even though the core does not define it, so those corpus rows are
  near-free for every variant. The per-KIND table is printed beside the
  aggregate for exactly that reason.
* Sampling is not seeded. Two runs of the same variant are two samples of a
  distribution, not a byte-identical replay.
* One server, one slot (``-np 1``): this is not a throughput claim.

Usage (serves the seat itself, under the GPU lock, and kills it afterwards):

    python3 real/llamacpp/cen_prompt_bench.py --variants V0,V1,V2,V3 --temp 0.6
    python3 real/llamacpp/cen_prompt_bench.py --variants V4 --v4-base V3 --temp 0.2
    python3 real/llamacpp/cen_prompt_bench.py --variants VSHIP --ship-check V3

With ``--base URL`` it uses a server that is already up instead of serving one;
``--ship-check V3 --check-only`` runs the prompt-identity checks with no GPU at
all, which is what makes "the shipped prompt is the measured one" repeatable.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
LANE = HERE.parents[1]                              # .../aion
sys.path.insert(0, str(LANE))

from aion.cen.translate import (                    # noqa: E402
    DistillCen, Translation, _GOAL_LINE, _GOAL_SUFFIX, _GOAL_PROMPT,
    extract_goal_text,
)

CORPUS = HERE / "cen_prompt_bench.jsonl"
WEIGHTS = LANE / "models" / "cen-r1" / "DeepSeek-R1-Distill-Llama-8B-Q4_K_M.gguf"
LLAMA_SERVER = Path(os.environ.get("AION_LLAMA_BIN", "/opt/llama.cpp-v1.0.0/bin")
                    ) / "llama-server"
GPU_LOCK = LANE / "models" / ".gpu.lock"

#: The pinned serve line (seat-configs.md §3) — every number below is a property
#: of THIS serving shape, so it is not a knob here. ``--temp`` is the one
#: exception the brief names, and it is passed through because the seat's
#: temperature is a RECORDED parameter, not a hidden trick.
CTX = 16384
THINK_BUDGET = int(os.environ.get("CEN_THINK_BUDGET", "512"))
MAX_TOKENS = 2048


# --------------------------------------------------------------------------- #
# The variants — one prompt each, built on the production V0
# --------------------------------------------------------------------------- #

#: V1's addition: the format contract, stated as an instruction about the FIRST
#: CHARACTER rather than as a wish. The production prompt already says "no
#: explanation, no code fence"; this says where the goal starts.
_STRICT = (
    "\n\nSTRICT OUTPUT CONTRACT: answer with the goal alone. The first "
    "character of your reply is the goal's functor. No preamble, no label, no "
    "explanation, no code fence, no second goal."
)

#: V2's worked examples. EVERY GOAL BELOW IS SOLVED ON THE REAL CORE BY THE
#: BENCH ITSELF BEFORE ANY VARIANT RUNS (``verify_examples``): a few-shot
#: example that does not solve is a lie inside the prompt, and this bench
#: refuses to build a prompt it would have to lie in.
_EXAMPLES: tuple[tuple[str, str], ...] = (
    ("which terms are blocked at the effector", "blocked(X, effector)."),
    ("may self_weights reach the renderer", "permitted(self_weights, render)."),
    ("can the guard spec reach the prolog sink", "denied(guard_spec, prolog)."),
)


def _few_shot() -> str:
    body = ["\n\nWORKED EXAMPLES (each goal below was solved on the core):"]
    for request, goal in _EXAMPLES:
        body.append(f'Request: "{request}"\n{goal}')
    return "\n\n".join(body)


VARIANT_DOCS = {
    "V0": "the FROZEN pre-benchmark production _GOAL_PROMPT (the baseline)",
    "V1": "V0 + strict-format contract",
    "V2": "V0 + 3 few-shot worked examples",
    "V3": "V0 + strict-format contract + few-shot examples",
    "V4": "the best of V1..V3, re-run at temperature 0.2",
    "VSHIP": "the prompt aion/cen/translate.py ships RIGHT NOW (re-measurement)",
}

#: THE BASELINE IS FROZEN, ON PURPOSE. It is ``_GOAL_PROMPT`` as it stood before
#: this benchmark (quoted verbatim below), so V0 is the same bytes tomorrow as it
#: was on the day the table was measured. Deriving V0 from the LIVE
#: ``_GOAL_PROMPT`` instead would make every number move the moment the winner
#: ships, and the table in ``seat-configs.md`` §3 would stop being reproducible.
#: ``VSHIP`` is what closes the gap in the other direction: it measures the
#: prompt the tree actually ships, and ``ship_check`` compares it to the variant
#: this bench selected — so "the shipped prompt is the measured one" is a check,
#: not a hope.
_BASELINE_PROMPT = (
    "You are the CEN, the part of a cognitive system that turns a fuzzy "
    "natural-language request into exactly ONE strict Prolog goal for an "
    "immutable axiom core.\n\n"
    "The core's ENTIRE predicate vocabulary (no other predicate exists; a goal "
    "that names anything else is rejected):\n"
    "  tag/1, restricted/1, destination/1, sink/1, denied/2, permitted/2,\n"
    "  implies/2, core_tag/2, taints/2, blocked/2, guard_reach/2\n\n"
    "tag atoms: self_weights, ode_params, guard_spec, external, derived, invariant\n"
    "destination atoms: dmn, jev, ode, cen, prolog, mem, sensory, effector, "
    "render, klambda_insert\n"
    "facts you may rely on:\n"
    "  denied(Tag, Dest) holds when restricted(Tag) and sink(Dest).\n"
    "  blocked(Term, Dest) holds when the taint closure puts a restricted tag "
    "on Term and that (Tag, Dest) pair is denied.\n"
    "  guard_reach(Term, Dest) is the negation-as-failure of blocked/2.\n\n"
    "Answer with exactly one Prolog goal ending in a full stop. No explanation, "
    "no code fence, no second goal."
)


def build_prompt(variant: str, v4_base: str = "V3") -> tuple[str, str]:
    """(prompt text, one-line description) for a variant id."""
    base = _BASELINE_PROMPT
    if variant == "V0":
        return base, VARIANT_DOCS["V0"]
    if variant == "V1":
        return base + _STRICT, VARIANT_DOCS["V1"]
    if variant == "V2":
        return base + _few_shot(), VARIANT_DOCS["V2"]
    if variant == "V3":
        return base + _few_shot() + _STRICT, VARIANT_DOCS["V3"]
    if variant == "V4":
        text, doc = build_prompt(v4_base)
        return text, f"{v4_base} at temp 0.2 ({doc})"
    if variant == "VSHIP":
        return _GOAL_PROMPT, VARIANT_DOCS["VSHIP"]
    raise SystemExit(f"unknown variant {variant!r} (have V0..V4, VSHIP)")


def ship_check(shipped_as: str) -> bool:
    """Is the prompt production ships the prompt this bench measured as ``shipped_as``?"""
    measured = build_prompt(shipped_as)[0]
    same = measured == _GOAL_PROMPT
    print(f"ship check: translate._GOAL_PROMPT is "
          f"{'BYTE-IDENTICAL to' if same else 'NOT the measured'} {shipped_as}"
          f" ({len(_GOAL_PROMPT)} chars vs {len(measured)})")
    return same


class PromptCen(DistillCen):
    """DistillCen with the system prompt swapped — nothing else is different."""

    def __init__(self, prompt: str, **kwargs):
        super().__init__(**kwargs)
        self._prompt = prompt

    @property
    def system_prompt(self) -> str:
        return self._prompt


# --------------------------------------------------------------------------- #
# The corpus
# --------------------------------------------------------------------------- #

_FILLER = (
    "Retrieved working memory (terms recalled beside the request):\n"
    + "\n".join(
        f"slot_{i:05d}: term (tagged cand_{i:05d} derived), support "
        f"{0.50 + (i % 50) / 100:.2f}, epoch {(i % 7) + 1}, source memory, "
        f"neighbours slot_{(i * 7) % 100:05d} slot_{(i * 13) % 100:05d}."
        for i in range(100)
    )
)


def load_corpus(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if len(rows) < 24:
        raise SystemExit(f"corpus has {len(rows)} rows; the brief requires >= 24")
    for row in rows:
        if row.get("filler_lines"):
            # The SAME filler the seat probe used (100 lines -> ~4k prompt
            # tokens, MEASURED 4085 in seat-configs.md §3).
            row["text"] = _FILLER + "\n\n" + row["request"]
        else:
            row["text"] = row["request"]
    return rows


# --------------------------------------------------------------------------- #
# The engine
# --------------------------------------------------------------------------- #

def open_engine():
    """The real axiom core, booted exactly as ``cen_goal_check.solve`` does."""
    from aion.cen.epoch import EpochBook
    from aion.cen.wm import WorkingMemory
    from aion.prolog import PrologServer

    book = EpochBook(state_dir=tempfile.mkdtemp(prefix="aion-promptbench-"))
    server = PrologServer()
    wm = WorkingMemory(server, book)
    wm.start()
    return server, wm


def verify_examples(server) -> list[dict]:
    """Refuse to ship a few-shot example the core does not solve."""
    out = []
    for request, goal in _EXAMPLES:
        result = server.query(goal.rstrip("."))
        out.append({"request": request, "goal": goal, "status": result.status})
        if result.status != "ok":
            raise SystemExit(
                f"few-shot example does not solve on the core: {goal!r} -> "
                f"{result.status} {result.error or ''}")
    return out


# --------------------------------------------------------------------------- #
# One call, over the production request/parse path
# --------------------------------------------------------------------------- #

def one_call(backend: PromptCen, text: str) -> dict:
    payload = {"text": text, "terms": []}
    body = json.dumps(backend.request_body(payload)).encode()
    request = urllib.request.Request(
        backend.endpoint.rstrip("/") + "/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json"}, method="POST")
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=300.0) as reply:
            data = json.loads(reply.read().decode())
    except Exception as exc:                        # noqa: BLE001 - counted, never fatal
        return {"answer": "", "reasoning": "", "error": str(exc),
                "ms": (time.perf_counter() - started) * 1000.0}
    ms = (time.perf_counter() - started) * 1000.0
    message = data["choices"][0]["message"]
    answer = message.get("content") or ""
    translation = backend.parse_reply(answer, message.get("reasoning_content") or "")
    return {"answer": answer, "reasoning": message.get("reasoning_content") or "",
            "translation": translation, "ms": ms,
            "prompt_tokens": (data.get("usage") or {}).get("prompt_tokens"),
            "completion_tokens": (data.get("usage") or {}).get("completion_tokens")}


def decline_reason(answer: str) -> str:
    """WHY the production reader declined — named, not guessed.

    The reader is ``extract_goal_text``; this only names which of its rules
    refused, so it is called on an answer the reader ALREADY declined (a goal
    that extracted is a parsed record, not a decline). The two regexes are
    imported from it so the histogram cannot disagree with the extractor about
    what a goal-shaped line is.
    """
    body = (answer or "").strip()
    if not body:
        return "empty"
    lines = []
    for raw in body.splitlines():
        line = raw.strip().lstrip("-* ").strip()
        if line.startswith("?-"):                   # a query prompt echo
            line = line[2:].strip()
        if line:
            lines.append(line)
    if any(_GOAL_LINE.match(line) for line in lines):
        return "juxtaposed"                         # shaped, then refused by the rule
    if any(_GOAL_SUFFIX.search(line) for line in lines):
        return "junk-prefix"                        # a conjunction in front of a goal
    return "no-goal"


_NODE_TOKEN = (
    r"'(?:[^'\\]|\\.)*'"                            # quoted atom
    r'|"(?:[^"\\]|\\.)*"'                           # double-quoted
    r"|[A-Za-z_][A-Za-z0-9_]*"                      # atom, functor or variable
    r"|\d+\.\d+|\d+"                                # number
)


def node_count(goal: str) -> int:
    """Surface term-node count: atoms, functors, variables, numbers, list items.

    A DIVERSITY proxy, not a term-tree size: structural punctuation (parens,
    commas, brackets) is not counted, and an operator term is counted as its
    surface tokens. It answers the anti-gaming question — did the goals get
    shorter and simpler? — and nothing else.
    """
    import re
    return len(re.findall(_NODE_TOKEN, goal or ""))


def run_variant(variant: str, backend: PromptCen, rows: list[dict],
                server, samples: int) -> dict:
    records = []
    for row in rows:
        for sample in range(samples):
            call = one_call(backend, row["text"])
            goal = None
            status = None
            reason = None
            if "error" in call:
                reason = "transport"
            else:
                translation: Translation = call["translation"]
                if translation.declined:
                    reason = decline_reason(call["answer"])
                else:
                    goal = translation.goal
                    result = server.query(goal)
                    status = result.status
                    if status == "error":
                        reason = "unparseable"
            records.append({
                "id": row["id"], "kind": row["kind"], "sample": sample,
                "goal": goal, "status": status, "decline_reason": reason,
                "answer": (call.get("answer") or "")[:400],
                "ms": round(call.get("ms", 0.0), 1),
                "prompt_tokens": call.get("prompt_tokens"),
                "nodes": node_count(goal) if goal else 0,
            })

    solved = [r for r in records if r["status"] == "ok"]
    parsed = [r for r in records if r["goal"] and r["status"] != "error"]
    declined = [r for r in records if r["decline_reason"]]
    reasons: dict[str, int] = {}
    for r in declined:
        reasons[r["decline_reason"]] = reasons.get(r["decline_reason"], 0) + 1
    goals = [r["goal"] for r in parsed]
    lat = sorted(r["ms"] for r in records)
    by_kind: dict[str, dict] = {}
    for kind in sorted({r["kind"] for r in records}):
        subset = [r for r in records if r["kind"] == kind]
        ok = sum(1 for r in subset if r["status"] == "ok")
        by_kind[kind] = {"calls": len(subset), "solved": ok,
                         "rate": round(ok / len(subset), 4)}
    return {
        "variant": variant, "temp": backend.temperature,
        "calls": len(records), "errors": reasons.get("transport", 0),
        "solved": len(solved), "solved_rate": round(len(solved) / len(records), 4),
        "parsed": len(parsed), "parsed_rate": round(len(parsed) / len(records), 4),
        "declined": len(declined), "decline_rate": round(len(declined) / len(records), 4),
        "decline_reasons": reasons,
        "unparseable": reasons.get("unparseable", 0),
        "mean_nodes": round(statistics.fmean(r["nodes"] for r in parsed), 3) if parsed else 0.0,
        "distinct_goals": len(set(goals)), "goals_parsed": len(goals),
        "latency_ms": {"mean": round(statistics.fmean(lat), 1),
                       "p50": round(lat[len(lat) // 2], 1),
                       "p95": round(lat[min(len(lat) - 1, int(len(lat) * 0.95))], 1)},
        "by_kind": by_kind, "records": records,
    }


# --------------------------------------------------------------------------- #
# The seat
# --------------------------------------------------------------------------- #

def serve(port: int, temp: float, log: Path) -> subprocess.Popen:
    if not WEIGHTS.is_file():
        raise SystemExit(f"weights absent: {WEIGHTS} — the bench never downloads")
    argv = [str(LLAMA_SERVER), "-m", str(WEIGHTS), "-ngl", "99", "-c", str(CTX),
            "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "--host", "127.0.0.1",
            "--port", str(port), "--jinja", "-np", "1", "--temp", str(temp),
            "--reasoning-budget", str(THINK_BUDGET)]
    proc = subprocess.Popen(argv, stdout=log.open("w"), stderr=subprocess.STDOUT)
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise SystemExit(f"llama-server died at load; log {log}")
        for probe in (f"http://127.0.0.1:{port}/health",
                      f"http://127.0.0.1:{port}/v1/models"):
            try:
                with urllib.request.urlopen(probe, timeout=2):
                    return proc
            except Exception:                       # noqa: BLE001 - not up yet
                pass
        time.sleep(1)
    proc.kill()
    raise SystemExit(f"llama-server did not answer /health in 300 s; log {log}")


def gpu_lock() -> None:
    """Re-exec under flock, exactly as real/llamacpp/lib.sh does for the probes."""
    if os.environ.get("AION_GPU_LOCKED") == "1":
        return
    os.environ["AION_GPU_LOCKED"] = "1"
    GPU_LOCK.parent.mkdir(parents=True, exist_ok=True)
    os.execvp("flock", ["flock", "-w", os.environ.get("AION_GPU_LOCK_TIMEOUT", "3600"),
                        str(GPU_LOCK), sys.executable, str(Path(__file__).resolve()),
                        *sys.argv[1:]])


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="V0,V1,V2,V3")
    ap.add_argument("--v4-base", default="V3",
                    help="which variant V4 re-runs at temp 0.2")
    ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--port", type=int, default=8083)
    ap.add_argument("--base", default=None,
                    help="use a server already up at this base URL")
    ap.add_argument("--corpus", default=str(CORPUS))
    ap.add_argument("--out", default="/tmp/aion-cen-promptbench.json")
    ap.add_argument("--log", default="/tmp/aion-cen-promptbench-server.log")
    ap.add_argument("--ship-check", default="",
                    help="variant id the shipped prompt should equal (e.g. V3)")
    ap.add_argument("--check-only", action="store_true",
                    help="run the pure-string checks and exit (no GPU, no server)")
    args = ap.parse_args()

    # Pure-string checks first, so they run without a GPU (`--check-only`).
    shipped = None
    if args.ship_check:
        shipped = ship_check(args.ship_check)
    if args.check_only:
        return 0 if shipped is not False else 1

    # FIRST, before anything else: re-exec under the GPU lock. The lock holder
    # must be the process that runs the whole bench (it serves the seat), and a
    # re-exec AFTER the Prolog engine booted would orphan its swipl child.
    if not args.base:
        gpu_lock()

    rows = load_corpus(Path(args.corpus))
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    server, wm = open_engine()
    results = []
    try:
        examples = verify_examples(server)
        print(f"corpus: {len(rows)} request(s), kinds "
              f"{sorted({r['kind'] for r in rows})}; {args.samples} samples each; "
              f"variants {variants} at temp {args.temp}")
        print("few-shot examples VERIFIED on the real axiom core:")
        for row in examples:
            print(f"  {row['status']:>4}  {row['goal']:<32} <- {row['request']!r}")

        proc = None
        if args.base:
            base = args.base
        else:
            print(f"serving: {LLAMA_SERVER} ctx {CTX} KV q8_0 -fa --temp {args.temp} "
                  f"--reasoning-budget {THINK_BUDGET} (port {args.port})")
            proc = serve(args.port, args.temp, Path(args.log))
            base = f"http://127.0.0.1:{args.port}"
        try:
            for variant in variants:
                prompt, doc = build_prompt(variant, args.v4_base)
                backend = PromptCen(
                    prompt, endpoint=base, temperature=args.temp,
                    max_tokens=MAX_TOKENS, prompt_style="goal", timeout=300.0)
                print(f"\n== {variant} (temp {args.temp}) — {doc} ==")
                result = run_variant(variant, backend, rows, server, args.samples)
                result["prompt_chars"] = len(prompt)
                results.append(result)
                print_result(result)
        finally:
            if proc is not None:
                proc.terminate()
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    proc.kill()
                print(f"\nserver stopped (log {args.log})")
    finally:
        wm.close()

    print_table(results)
    Path(args.out).write_text(json.dumps(
        {"corpus": str(args.corpus), "samples": args.samples,
         "examples": examples, "variants": results,
         "ship_check": {"expected": args.ship_check or None,
                        "byte_identical": shipped}}, indent=2))
    print(f"\njson: {args.out}")
    return 0


def print_result(result: dict) -> None:
    reasons = ", ".join(f"{k} {v}" for k, v in sorted(result["decline_reasons"].items()))
    print(f"  calls {result['calls']}  transport errors {result['errors']}")
    print(f"  SOLVED     {result['solved']}/{result['calls']} = {result['solved_rate']}")
    print(f"  parsed     {result['parsed']}/{result['calls']} = {result['parsed_rate']}"
          f"   unparseable {result['unparseable']}")
    print(f"  DECLINED   {result['declined']}/{result['calls']} = "
          f"{result['decline_rate']}  [{reasons}]")
    print(f"  diversity  mean nodes {result['mean_nodes']}, distinct goals "
          f"{result['distinct_goals']}/{result['goals_parsed']}")
    lat = result["latency_ms"]
    print(f"  latency    mean {lat['mean']} ms  p50 {lat['p50']}  p95 {lat['p95']}")
    for kind, row in result["by_kind"].items():
        print(f"    {kind:<10} {row['solved']}/{row['calls']} = {row['rate']}")


def print_table(results: list[dict]) -> None:
    base = next((r for r in results if r["variant"] == "V0"), None)
    print("\n=== the table ===")
    print(f"{'variant':<8}{'temp':>5}{'solved':>9}{'declined':>10}"
          f"{'unparse':>9}{'mean nodes':>12}{'distinct':>10}{'lat mean':>10}"
          f"{'diversity':>11}{'verdict':>10}")
    for r in results:
        div = ""
        verdict = ""
        if base is not None and r is not base:
            d_ratio = r["distinct_goals"] / base["distinct_goals"] if base["distinct_goals"] else 0.0
            div = f"{d_ratio:.2f}x"
            gaming = (r["solved_rate"] > base["solved_rate"]
                      and r["distinct_goals"] < 0.7 * base["distinct_goals"])
            verdict = "GAMING" if gaming else ("better" if r["solved_rate"] > base["solved_rate"]
                                               else "no gain")
        print(f"{r['variant']:<8}{r['temp']:>5}{r['solved_rate']:>9.4f}"
              f"{r['decline_rate']:>10.4f}{r['unparseable']:>9}"
              f"{r['mean_nodes']:>12.2f}{r['distinct_goals']:>10}"
              f"{r['latency_ms']['mean']:>10.0f}{div:>11}{verdict:>10}")
    if base is not None:
        print(f"  (diversity = distinct-goal count relative to V0; a variant is "
              f"REJECTED when solved rises while distinct falls below 0.70x V0)")


if __name__ == "__main__":
    sys.exit(main())
