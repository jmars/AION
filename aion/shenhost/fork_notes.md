# The shen-scheme fork — patch-series SPEC (not applied, not built)

**Status: SPEC ONLY.** No clone, no fetch, no patch application, no build of
shen-scheme happens in this unit (network fetch of the fork is explicitly out of
scope for the a0-lean brief). This file is the contract the patch series must
satisfy, written so that whoever applies it knows exactly what "done" means and
which artifact decides it: the validator is the Lean-compiled `guard-check`
binary (`aion/lean`, see `klambda_subset.md`), and it is the ONLY
implementation.

**Upstream pin: `UNPINNED`.** Base repository `github.com/tizoc/shen-scheme`
(Shen 43.4 on Chez Scheme, the maintained backend). The exact sha is deliberately
a placeholder — `UNPINNED` — and MUST be filled in when the fork is actually cut,
before any patch is applied. Do not read any patch below as applying cleanly to
"latest": a pin is the first task of the fork, not a detail of it.

---

## 1. Patch 1 — the `defun` → function-table hook (the guard's only door)

**What it does.** When a `defun` arrives in the AGENT namespace, the host does
not install the function into the klambda function table until the validator has
accepted it. Rejected definitions leave the table untouched and raise a Shen
error carrying the validator's reason string.

**Where it goes.** The single place where the function table is written on a
`defun` (in shen-scheme this is the `defun` special form's compilation path, not
the reader). One hook, one call site — a second write path is the hole this
patch exists to close.

**How it talks to the validator — v1: subprocess pipe.** The hook writes one
JSON line (the unit, `klambda_subset.md` §3) to a long-lived `guard-check`
process and reads one verdict line back. Rationale: no FFI risk, no Chez
foreign-procedure ABI work, and the SAME binary the CI gate runs — the
enforcement path and the test path cannot drift, because they are the same
executable. Cost: one pipe round trip per `defun` (the plan's G3 budget:
≤100 ms per insertion validation; a projection, not a measurement — the binary
sees one line and answers, and the fixture run in the gate is the evidence the
work per unit is microseconds).

**v2 (only if the latency budget demands it).** Chez `foreign-procedure` against
a static library built from the same Lean sources (`libaion_guard.a` exposing a
C-callable `aion_guard_check(const char* unitJson) -> const char* verdictJson`).
Same JSON in, same JSON out, no protocol change above the call. Do NOT write a
second checker in Scheme to satisfy latency: that is exactly the drift Rev 2
forbids.

**Failure modes the patch must handle, explicitly:**

- validator binary missing / not executable → REFUSE the insert (fail closed),
  with a distinct reason, never fall through to "unvalidated";
- validator exits nonzero (protocol error, `klambda_subset.md` §5) → REFUSE the
  insert and report `protocol: …`; do not retry the same unit silently;
- validator killed mid-stream → restart it once and re-send the unit; a second
  failure is a refusal (fail closed);
- verdict line unparseable → REFUSE (fail closed).

## 2. Patch 2 — the restricted primitive table for the AGENT namespace

**What it does.** In the agent namespace, the primitive table is the whitelist
(`Guard.lean` §1) — literally the same list, and the patch must generate the
table from it or from a checked copy (`klambda_subset.md` §2 is the prose
mirror; `whitelist_banned_disjoint` is the Lean-checked fact that the lists do
not overlap). Every banned name is absent, not merely "guarded at call time":
an absent primitive is ungrammatical, which is stronger than a runtime check.

**Two namespaces, one process.** Shen's own bootstrap NEEDS `set`/`value`; the
host namespace keeps them. The agent namespace is entered exactly where the
`defun` hook lives, and it never sees host primitives. Symptoms to watch for in
review: (a) the fork fails to boot (someone restricted the host namespace by
mistake); (b) an agent function reaches a host primitive (someone left a hole in
the table, or the hook's namespace switch is late).

## 3. Patch 3 — the line-protocol host bridge

**What it does.** The same JSONL discipline the payload path needs anyway
(`aion/aion/shenhost/bridge.py` is the client for the validator; the host bridge
is the sibling for Cmd envelopes): newline-delimited JSON over a pipe, one
request per line, one reply per line, no framing tricks. It exists in the same
patch series because the validator's protocol and the Cmd channel must not
diverge into two dialects.

**Out of scope for this patch.** The Cmd interpreter (TEA-style update in the
Python orchestrator), the effector allowlist, and the routing guard all live
outside the fork (`klambda_subset.md` §6).

---

## 4. The cross-check the fork must ship

There is no Python checker to cross-check against any more (Rev 2). The check
is therefore:

1. the gate (`aion/scripts/check-lean-guard.sh`) runs the committed fixtures
   (`aion/fixtures/klambda/{clean,mutating}`) through `guard-check` and asserts
   every clean unit is accepted and every mutating unit is rejected;
2. the FORK's hook, once patched, must produce the same verdict per fixture as
   step 1 — by construction (same binary), so the acceptance test is that the
   hook passes the fixture through unmodified and reports the identical reason
   string. A difference means the hook altered the unit before validating it
   (reader-level rewriting is the failure mode to look for).

## 5. What this file is not

Not a patch. Not a diff. Not a build recipe. No sha is pinned, no code is
fetched, and nothing here has been run against shen-scheme in this unit
(report this as NOT VERIFIED, not as "works").
