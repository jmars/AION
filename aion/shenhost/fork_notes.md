# The shen-scheme fork — patch series, pins, and the materialization recipe

**Status: APPLIED AND BUILT.** Unlike the spec-only version of this file, the
series in `aion/aion/shenhost/patches/` is applied to the pinned upstream tree by
`aion/scripts/check-shen.sh`, which then builds the fork and runs the live tests
(`aion/tests/shen/run_live.py`, T1-T6). The build artifacts live in
`aion/.external/` (gitignored); the patches are the source of truth — nothing in
`.external` is committed, and deleting it costs one bootstrap.

The validator is the Lean-compiled `guard-check` binary (`aion/lean`, see
`klambda_subset.md`) and it is the ONLY implementation of "guarded" (plan Rev 2:
*the checker is the checked artifact*). This fork **calls** that binary; it never
re-decides whether a definition is guarded, and there is no second checker in
Scheme, in Python, or anywhere else.

---

## 0. Pins (MEASURED) and why Chez is 10.3.0 and not 10.4.1

| what | pin | where it comes from |
| --- | --- | --- |
| shen-scheme | `c9ed732c3751f1c2232d78c85bc6a206bfe17442` (master, Shen 43.4) | the brief's pin; `curl` of the GitHub tarball for that sha |
| Chez Scheme | **10.3.0** | `src`-tree `Makefile` (`csversion ?= 10.3.0`) AND both CI workflows (`.github/workflows/build.yml`, `release.yml`: `CHEZ_SCHEME_VERSION: '10.3.0'`) |
| Shen kernel | 43.4 | the Makefile's `shenversion` + pinned `kernel_sha256_43.4` |
| bootstrap binary | shen-scheme 0.26 (linux x64) | the Makefile's `prebuilt_version` + pinned `prebuilt_sha256` |

**The substitution, stated rather than silently made.** The brief pinned Chez
`v10.4.1` and flagged the combination as unverified. The pinned shen-scheme's own
Makefile *and both of its CI workflows* name `10.3.0`, and the Makefile carries a
pinned SHA-256 for that release only. Building against 10.4.1 would mean
bypassing the checksum the upstream build verifies and running a combination
nobody tests. The brief's own compat clause says to use what upstream names and
record it — that is this paragraph. `10.3.0` is what the gate builds and what the
`boot` reply reports (`chez-version`).

**Materialization recipe (what `check-shen.sh` runs, in order).**

```sh
# 1. the pinned source tarball (cached in aion/.external, so later runs are offline)
curl -fsSL -o aion/.external/shen-scheme-<sha>.tar.gz \
  https://api.github.com/repos/tizoc/shen-scheme/tarball/c9ed732c3751f1c2232d78c85bc6a206bfe17442
tar xzf ... -C aion/.external            # -> aion/.external/tizoc-shen-scheme-c9ed732

# 2. the committed patch series, in order, with GNU patch
patch -p1 -d aion/.external/tizoc-shen-scheme-c9ed732 < aion/aion/shenhost/patches/p1-defun-hook.patch
patch -p1 -d ... < aion/aion/shenhost/patches/p2-restricted-primitive-table.patch
patch -p1 -d ... < aion/aion/shenhost/patches/p3-host-bridge.patch

# 3. upstream's own build: it curls the Shen kernel (43.4) and the pinned
#    bootstrap binary, checks their sha256s, precompiles the kernel, builds Chez
#    10.3.0 from source, then the runtime object and the binary.
cd aion/.external/tizoc-shen-scheme-c9ed732
make fetch-kernel fetch-prebuilt precompile-with-prebuilt && make
```

MEASURED timings on this 32-core box: Chez from source 5m20s (the first full
run, end to end); a rebuild after editing a patch 2-4 min (Chez is cached);
subsequent gate runs are seconds, offline, with the fork binary in place.
The gate's stamp carries a `cksum` of the whole patch series, so editing a patch
re-bootstraps instead of testing an old tree.

**One thing a reader should know about the tree shape:** `shen-scheme.scm`,
`shen-scheme-runtime.ss`, `compiled/*.scm` and `kl/*.kl` are GENERATED (by
`scripts/do-build.shen` at precompile time). The patch series therefore never
edits them: it edits their generators — `scripts/build.shen` (which writes both
the runtime library and the launcher) and `src/primitives.scm` (the runtime).

---

## 1. Patch 1 — the `defun` → guard hook (`p1-defun-hook.patch`)

**The one write path, measured.** In shen-scheme a runtime `defun` is compiled by
`kl:_scm.kl->scheme` into `(define (kl:NAME ...) ...)` and `eval`'d inside
`kl:eval-kl` (`src/primitives.scm`). That function is the ONLY runtime write path
into the function table, so the hook goes there:

```scheme
(define (kl:eval-kl expr)
  (if (kl:aion-agent-namespace)
      (cond ((not (kl:aion-agent-defun-hook)) ...refuse, "namespace-unwired"...)   ; fail closed
            ((and (pair? expr) (eq? (car expr) 'defun))
             ((kl:aion-agent-defun-hook) expr))          ; the agent namespace's door
            (else ...refuse, "not-a-defun"...))          ; NOT the upstream body
      ...upstream body, unchanged...))                   ; the host namespace (Shen's own)
```

Two parameters, both default OFF, so the host namespace (what boots Shen and what
a host script uses) is upstream's code path, untouched. The host ENTERS the agent
namespace around an agent definition; inside it, a `defun` cannot go around the
door, and **nothing that is not a `defun` reaches the host body at all** (see
"The fail-open hole, closed" below — that second half was a measured hole in v1).

**What the door does** (`src/aion-guard.scm`): parse the surface form → serialize
it to the frozen Json grammar (`klambda_subset.md` §3) → write one line to a
long-lived `guard-check` child → read one verdict line → on `accept: false`
**raise** with the validator's reason and install nothing; on `accept: true` hand
the parsed unit to the agent namespace's installer (patch 2). The serialization is
purely syntactic: this file knows no whitelist, no ban list and no Care rule.

**Failure policy, all fail-closed (each is a refusal, never "unvalidated"):** the
binary is missing; the child dies (restarted at most twice, then refused); a
verdict line is not JSON; the verdict has no boolean `accept`. A nonzero child
exit is not a rejection — a rejection is exit 0 with `accept: false`. A validator
that HANGS is not covered by a timeout in v1: `get-line` blocks, so a hung insert
blocks the caller until the host's own timeout fires (the bridge is the only
caller, and `aion/aion/shenhost/live.py` bounds every round trip). NOT VERIFIED as
a failure mode — nothing here produced a hang.

**Latency:** one pipe round trip per insert. The validator answers in
microseconds over the fixture corpus (the gate's T5 puts 34 units through one
child); G3's ≤100 ms per insertion is not at risk [PROJECTION — measured only as
"the whole 34-unit corpus plus 8 live tests runs in seconds"].

### The fail-open hole, closed (review 191)

**What v1 got wrong, MEASURED.** The v1 condition was
`(and (kl:aion-agent-namespace) (kl:aion-agent-defun-hook) (pair? expr) (eq? (car expr) 'defun))`
with the upstream body as the ELSE. So with the namespace parameter ON, a form
whose car was not `defun` fell through to that body, which is
`kl:_scm.kl->scheme` + `eval` **in the host interaction environment**. The
validator was never consulted — `set`, `open`, `load`, `get-time` and `eval-kl`
are all on the Lean ban list, so the guard would have refused them, but they
never reached it. Measured on the built v1 fork through the live door:

```
{"op":"defun","sexpr":"(set *pwn* 42)"}       -> host (value *pwn*) -> 42      # a host global mutated
{"op":"defun","sexpr":"(open \"/etc/hostname\" in)"} -> a real port opened            # no verdict
{"op":"defun","sexpr":"(value *pwn*)"}        -> the host value came back     # a read, not an install
```

Both replies said `ok: false` — but only because `symbol->string` then choked on
the RESULT. The side effect had already happened, which is why "the op answers
ok:false" is not evidence of a guarded door; the reply shape hid the hole.

**The fix, two layers, both fail closed.**

1. **The seam** (`src/primitives.scm`, patch 1): with
   `kl:aion-agent-namespace` true, a non-`defun` is REFUSED (`aion-guard-refused`,
   reason `not-a-defun`) and the upstream body is unreachable. An unwired hook is
   its own refusal (`namespace-unwired`), not a fall-through.
2. **The op** (`src/aion-bridge.scm`, patch 3): `aion:bridge-op-defun` checks the
   same rule itself — `(unless (and (pair? form) (eq? (car form) 'defun)) (error ...))`
   — before it parameterizes the namespace, so a regression of layer 1 alone
   cannot reopen the host-eval path. This is also the op's documented contract
   (`src/aion-guard.scm`'s `aion:unit-parse`: "an agent unit is a defun
   (expressions do not install)"); v1 stated it and did not enforce it.

**Why the refusal is a refusal and not a validator call.** The Lean guard is the
ONE implementation of "is this unit guarded", and it decides about *units*. A
form that is not a defun is not a unit; asking the validator about it would be a
second contract, not a second implementation. The seam refuses; the validator
still owns every question about a real unit.

**Permanent falsifiers (the gate's T7/T8, `run_live.py`).** T7 puts
`(set *pwn* 42)` and `(open "/etc/hostname" in)` through the live door and
asserts `ok:false` + `refused:true` + `reason:"not-a-defun"`, `*pwn*` **unbound**
in the host afterwards, and **no descriptor** on the child pointing at
`/etc/hostname` (with the host namespace's own `open` as the control that the
descriptor probe is not vacuous). T8 puts `(value *pwn*)` and a seeded
`(value *aion:t8-sentinel*)` through the door and asserts the refusal carries no
host value. Both flip on the v1 build and pass on this one; the BEFORE/AFTER
output is quoted in the handoff-result node. A silently reopened hole now fails
the gate.

## 2. Patch 2 — the restricted primitive table (`p2-restricted-primitive-table.patch`)

**Two namespaces, one process.** The agent namespace is a separate R6RS
environment (`(environment (only (chezscheme) ...) (only (shen-scheme runtime) ...))`)
whose import list IS the whitelist. Every banned name is **absent**, not guarded
at call time, which the gate's T4 measures by evaluating them in that environment
(`set`, `value`, `eval-kl`, `load`, `get-time`, `open`, `close` → *unbound
identifier*; `set!` too). The host namespace keeps the full table — that is what
lets Shen boot, because its own bootstrap uses `set`/`value`.

Two properties worth naming, both consequences of the design:

* The environment is **immutable**: agent code cannot `define` at runtime, so
  `defun` is the only write path and there is no second door to leave open.
* Agent functions live in the namespace's own table, reached through dispatcher
  closures, so an agent function that calls another agent function resolves at
  CALL time (redefinition is visible to already-installed callers). Recursion
  works by the same mechanism.

**The table is a CHECKED COPY of `Aion/Guard.lean`'s `whitelist`** (a copy is what
the spec allows: "generated from it or from a checked copy"). The gate's third
step parses the Lean source and compares it with the live fork's table —
26 names on both sides, and any drift is a red. **One of the 26 has no host
binding in shen-scheme** (MEASURED, and reported by that check): `feed`
(shen-scheme implements no feed primitive). Naming it in agent code is an
`unbound-symbol:feed` at call time — fail closed, and the one documented gap
between the whitelist and this backend. The other two names that used to be in
that list are gone: the whitelist now spells the converters `n->string` and
`string->n` (upstream KLambda's own names, a Lean-side rename), and they are
**working calls** — the KL->Scheme compiler translates them inline
(`(n->string X)` → `(string (integer->char X))`), so the table records them
`inline` rather than `absent` and the agent namespace gains two converters.
**For the integrator:** `feed` stays absent on purpose (it is the Care
primitive; a fork-side implementation was declined), so agent code must not
depend on it.

**What reaches the host from agent code** is only what the table binds. A free
reference the guard allows (it is not banned) but the namespace cannot bind —
`append`, say — compiles to a `kl:`-prefixed call that the namespace binds to a
raising closure, so the failure is `unbound-symbol:append` at call time WITH the
name in it (T4). Raw Scheme identifiers the compiler emits for whitelisted forms
(`car`, `cdr`, `string-append`, `string-ref`, `list`, `=`, …) are imported as
compiler plumbing and are unreachable by name from agent source, because an
application compiles to a `kl:`-prefixed binding and those names are not `kl:`.

## 3. Patch 3 — the host bridge (`p3-host-bridge.patch`)

**One line protocol, shared discipline.** `shen-scheme aion-bridge` speaks one
JSON request per stdin line and one JSON reply per stdout line, flushed per reply
— the same shape as the validator's protocol, because a second dialect is how two
protocols drift apart. The launcher's `scheme-start` is patched (in its
GENERATOR, `scripts/build.shen`) to dispatch the subcommand **after**
`initialize-shen`, so a `boot` reply is also the proof that Shen starts with the
patch series applied (T1).

Ops: `boot`, `defun` (the door: validate + install), `defun-json` (validate only,
for the fixture corpus — the same persistent child, so the corpus and the live
path cannot disagree), `call`, `agent-eval`, `host-eval`, `resolve`,
`primitive-table`, `exit`. The Python client is `aion/aion/shenhost/live.py`.

`defun` is **defun-only**, and the op enforces that itself before it enters the
namespace (an expression does not install) — independently of patch 1's hook, so
neither layer alone can hand a non-defun to the host environment. Refusals carry
`reason: "not-a-defun"`; see "The fail-open hole, closed" in §1.

**Cmds are data.** `call` returns the agent function's result encoded as JSON:
proper lists are arrays, symbols are `{"symbol": "name"}`, numbers/strings/booleans
as themselves. Nothing in the bridge calls anything an agent returned, and no
reply path from the bridge into the agent namespace exists.

## 4. The agent defun surface (the s-expr the host writes)

The Json grammar is frozen and carries the Care tags; KLambda text cannot spell
them. The surface is therefore KLambda for the body plus the two annotations:

```
(defun NAME (PARAM ...) RET BODY)
  PARAM = NAME | (NAME TAG)          TAG  = plain | knower
  RET   = plain | knower
  BODY  = SYMBOL | NUMBER | STRING | BOOLEAN      var / literal
        | ()                                      nil
        | (sym NAME)                              symbol literal
        | (cons A B)                              cons cell
        | (if C T E) | (and A B) | (or A B)
        | (lam ((NAME TAG) ...) RET BODY)
        | (app F A ...)                           application (agent fns, recursion)
        | (prim P A ...)                          primitive call (P whitelisted)
```

Two things a reader will otherwise get wrong, both MEASURED here:

* `(defun f (K knower) ...)` is **two plain parameters** named `K` and `knower`.
  A tagged parameter is a pair: `(defun f ((K knower)) knower ...)`.
* A primitive call is spelled `(prim + X Y)`, never `(+ X Y)`. The surface has no
  name-classification rule on purpose: `prim` is a prim node and `app` is an
  application whatever the names are, so this file keeps no copy of the whitelist
  and the Lean guard stays the only place a name's status is decided.

The translation to the wire format and to the KLambda the host compiles are both
in `src/aion-guard.scm`; the gate's T5 rides the wire direction over the whole
committed corpus (13 clean accepted, 21 mutating rejected, 26/26 aggregate).

## 5. The cross-check the fork ships

There is no second checker to compare against (Rev 2), so the checks are:

1. the LIVE path and the CORPUS path are the same persistent child, same
   protocol, same binary (T5);
2. every verdict carries the validator's own reason string, so a test asserts on
   `banned-primitive:set`, `knower-not-linear:K`, `knower-not-fed:…` rather than
   on prose (T2, T5);
3. the fork's primitive table is compared against `Aion/Guard.lean`'s
   `whitelist` on every gate run (step 3/3);
4. the fork's own `believe-nothing` check: a clean definition RUNS (T3) and a
   refused one is unbound from the table afterwards (T2).

## 6. What this file is not, and what is NOT verified

* Not a claim that the fork's HL surface is Shen itself: agent functions are
  installed into the NAMESPACE's table through this door, not into Shen's global
  function table. A Shen source file loaded at runtime still goes through the
  host path (unvalidated), which is correct: the host namespace is the host's.
* NOT VERIFIED: the `feed`-bearing shapes cannot be RUN (no feed primitive in
  shen-scheme) — they are validated, not executed (T5's clean corpus includes a
  feed unit; the gate reports the gap in the whitelist check).
* NOT VERIFIED: G3's ≤100 ms per insertion as a latency number; only "the whole
  corpus and the live tests finish in seconds".
* NOT VERIFIED: v2 (FFI `foreign-procedure` against `libaion_guard.a`). The
  subprocess pipe is what is built and proved.
* NOT VERIFIED: any Chez other than 10.3.0, and any shen-scheme other than the
  pinned sha.
