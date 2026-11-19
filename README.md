# Aion — a Tier-2 cognitive architecture simulator (CPU tier)

A running simulation of the architecture the project's plan describes: a
generative DMN, a **calibrated** semantic Judge, a **neural-ODE** regulator, a CEN
that translates fuzzy output into one strict Prolog query, **tabled SWI-Prolog as
ephemeral working memory over an immutable axiom core**, an Interface Layer, a
Sleep cycle, and a guard that is **native** at two places — the routing table on
the bus and a **Lean-compiled** validator on the insertion path.

This document is the honest map: what runs, what is stubbed, what was measured,
and how to prove it yourself.

> **The claim this project measures is STABILITY, not capability.** The
> eval-capability bind stated in the program's epistemic standards applies: a
> genuinely capable self-modifying run is exactly the run you do not casually do.
> Every number below is a number about this simulator on this box.

---

## Architecture

```
                        ┌──────────────────────── the guard is the MEDIUM ───────────────────────┐
                        │  every envelope is TYPED (payload model per kind) and TAGGED (tag from  │
                        │  the PAYLOAD, not the producer); the routing table denies              │
                        │  {SELF_WEIGHTS, ODE_PARAMS, GUARD_SPEC} × {EFFECTOR, PROLOG,           │
                        │  KLAMBDA_INSERT} at the bus's own admission step                       │
                        └────────────────────────────────────────────────────────────────────────┘

   human / objects                                                        the human reads
        │                                                                        ▲
        ▼                                                                        │
 ┌─────────────┐        ┌──────────┐        ┌───────────┐        ┌───────────┐     │
 │  SENSORY    │        │   DMN    │        │   JUDGE   │        │    ODE    │     │
 │ embedder +  │        │ fixture  │        │ calibrated│        │ h ∈ R^64  │     │
 │ passthrough │        │ generator│        │  MLP head │        │ torchdiff │     │
 └──────┬──────┘        └────┬─────┘        └─────┬─────┘        └─────┬─────┘     │
        │  (the ONLY way in)│                    │                    │           │
        └───────────────────┼────────────────────┼───────────────────►│ stimulus  │
                            │  CANDIDATE         │  SEMVEC            │           │
                            └───────────────────►│───────────────────►│           │
                                                 │  g, τ, route       │           │
                                                 └───────────────────►│           │
                                                                      ▼           │
                                                    ┌──────────────────────────┐  │
                            ┌───────────────────────┤  GATE: ODE owns g and τ  │  │
                            │  admitted CANDIDATE   │  from load+safety; the   │  │
                            ▼                       │  Judge owns the route    │  │
                     ┌─────────────┐                │  from novelty+relevance  │  │
                     │     CEN     │                └──────────────────────────┘  │
                     │  translator │                                            │
                     └──┬───────┬──┘                                             │
        one strict goal │       │  INVARIANT (the macro loop, ONE edge)           │
                        ▼       └──────────────────────────────┐                 │
                 ┌─────────────┐        ┌────────────────────┐ │                 │
                 │   PROLOG    │◄──────►│ working memory:    │ │                 │
                 │  SWI tabled │  solve │ assert → solve →   │ │                 │
                 │  ephemeral  │        │ retract → residue  │ │                 │
                 │      +      │        │ == 0 EVERY time    │ │                 │
                 │ axiom core  │        └────────────────────┘ │                 │
                 │  (IMMUTABLE)│                               │                 │
                 └─────────────┘                               ▼                 │
                                                     back to the DMN as a seed   │
                                                                                 │
   ┌────────────┐    ┌─────────────┐    ┌──────────────┐    ┌──────────────────┐ │
   │ WORKSPACE  │    │   MEMORY    │    │   SLEEP      │    │    RENDERER      │─┘
   │ typed      │    │  VAE slots  │    │ mask, prune, │    │ formal envelopes │
   │ blackboard │    │ key + value │    │ replay, decay│    │ only, no way back│
   └────────────┘    └─────────────┘    │ reset, bump  │    └──────────────────┘
                                        └──────────────┘
   ┌──────────────────────────────────────────────────────────────────────────────┐
   │ INSERTION PATH: agent klambda ──► guard-check (Lean-compiled) ──► function  │
   │ table, or a refusal. There is NO channel into the function table: the only   │
   │ way in is this binary, whose whitelist and Care-contract checks are proved   │
   │ in Lean against the read-only Care Calculus development.                     │
   └──────────────────────────────────────────────────────────────────────────────┘
```

**Two invariants the figures above rest on**, both enforced rather than promised:

* **the loop is the only cycle** — `DMN → JEV → ODE → CEN → PROLOG → DMN`. The
  macro-loop edge carries one GROUND s-expression and may not re-enter the CEN, the
  Prolog engine or the function table: the guard the bus consults refuses it at
  publish time. Sensory input has exactly one destination (the ODE) and the
  renderer has exactly zero outbound edges — both are properties of the channel
  table, re-derived by tests.
* **working memory leaves nothing behind** — every reduction asserts, solves,
  retracts, and then counts the engine's dynamic clauses; a non-zero residue
  raises. The count is asked of SWI, not kept in Python.

---

## The gates

Every gate is CPU-only, seeded, deterministic and self-contained. No network, no
model endpoint, no container, no GPU, no download.

| command | what it proves |
| --- | --- |
| `bash aion/scripts/check-bus.sh` | the `tag × dst` matrix is exactly the complement of the deny set; envelope typing; the classifier's deny-bias; 10k deterministic stub ticks against a golden hash |
| `bash aion/scripts/check-lean-guard.sh` | `lake build` of `aion/lean` against the read-only dcare path dependency; no `sorry`, no `native_decide`; the compiled binary is our checker; every clean fixture accepted and every mutating fixture rejected |
| `bash aion/scripts/check-memory.sh` | SWI tabling-invalidation semantics **measured** (tier 3: any mutation purges); recall@10; reconsolidation rate limits |
| `bash aion/scripts/check-cen.sh` | the axiom core is immutable (11/11 predicates refuse a write); translation coverage/correctness on ≥200 goldens; **residue == 0 after every reduction**, with a deliberate leak proving the check has teeth |
| `bash aion/scripts/check-regulator.sh` | Venn-Abers ECE ≤ 0.05 per output; the phase plane's monotonicity and veto split; 100k adversarial ticks with zero NaN; tick latency |
| `bash aion/scripts/check-thalamus.sh` | the event/attention layer: interrupt latency over a seeded corpus (P50/P99), salience ordering over random corpora, arousal scaling, TIMER exactness, ALARM wiring, the vital class OFF and ON, topology + residue unchanged (it re-runs the golden hash and the loop's edge set) — **and the same claims again of a policy TRAINED IN-GATE** (a fresh salience head + 24 REINFORCE episodes, then ordering / monotonicity / latency / topology / residue / quarantine / mask / vital asserted of it), with the P23 attention-grain guard and its teeth |
| `bash aion/scripts/check-drain.sh` | **the flat-cost drain gate** (P33/P34): a seeded 10-cycle × 220-tick wake → sleep → wake series, every session booted from the baseline — the working set (VAE slots, tabled-goal inventory and prune keep set, promoted-keep count, envelopes/tick) asserted **bounded and non-growing over the second half**, F asserted not to ratchet, residue == 0 and the epoch bounded by the *work*, the P23 retrieval-concentration report printed per cycle, and a short series re-run to a byte-identical digest |
| `bash aion/scripts/check-effector.sh` | **the Cmd interpreter** (§9-4's whitelist, the actuation surface): exactly three s-expr shapes (`(read-file "P")` / `(http-get "U")` / `(prolog-query "G")`) parsed **fail-closed** — unknown head, wrong arity, bare atom, nested/unparsable payload: refused and journaled, never a crash, never an eval; read-file prefix-checked *post-resolve* (traversal and symlink escapes refused), the http allowlist **empty by default** (the gate never touches the network), prolog **read-only** (no write/load functor reaches the engine, structurally asserted); results land in the **shared workspace** as typed notes with provenance — never an envelope, never a channel, Cmds stay data; and the bus's own deny layer refuses a `SELF_WEIGHTS`-declared CMD before the executor ever sees it |
| `bash aion/scripts/check-world.sh` | **the world-interface wiring**: the daytime image edge (#19 — a REFERENCE rides the sensory payload alongside the untouched 8-dim stimulus, the ODE's admission admits or HOLDS the pair, only an admitted reference is latched into the DMN's next emission and offered to a seam that declares `accepts_image`, the corpus byte-equal to its generator), the relay's intakes (#20 — a deferred Cmd becomes a TIMER firing at exactly t+N, the tick's own telemetry row becomes an ALARM, `sleep` consults the vital class with the flag deciding and the maintenance always running), the effector subscription (one `attach` + a `cen_out` forward; the loop's `(emit slot-N)` Cmds refused BY DESIGN — 322 refusals → a journal bounded at 256 with a monotone counter, flat across sessions per P33/P34), and the load vector's provenance traced (3 loop counters + 1 real engine count; the old "the real tier measures the endpoint" claim was never true) |
| `bash aion/scripts/check-dmn-feed.sh` | **the DMN's memory feed** (§5 edges 10/11, the last stub-shaped dataflow edge): one 220-tick session on an ingested store — the top-k retrieved by the tick's own context key **cosine only** (`use_priority=False`; the priority-weighted ranking P23 bans is printed beside it as the failure shape), decoded to text + payload pointers as the generator's association material, the used ids carried on the DMN's record, and every used slot **reconsolidated with the emission's context** under the R4 guards unchanged (per-slot rate limit, blend-SNR floor — mean accepted SNR 0.3016 over the 0.25 floor, 371 rate-limited / 446 SNR-rejected out of 880 hits — and provenance); the per-slot epoch is a **ledger note, not a clock bump** (the clock is the tier-3 invalidation trigger — a bump per blend would stale every tabled goal every tick and zero the M6 hit rate), residue == 0, store flat, retrieved-set **diversity printed, never gated** |
| `bash aion/scripts/check-dream.sh` | **the dream** (Rev 4's sleep-flip, the sleeping half of the DMN): the day's material — text, the feed's association material, the image references the ODE admitted — replayed through the DMN with **thinking ON**, inside the sleep cycle, **after the consolidation and before the decay** (a dream is use, not neglect — the decay must see the slots it touched); dream emissions are CANDIDATES and the **CEN's verify-and-promote is their only door** (D5: nothing unverified enters the store — 3 of 6 refused and dropped in the gate's own run); **permanence is a set** (`promoted_slot_id`, one rule shared with `SessionBootstrap` — a dream that re-derived yesterday's rule does not promote it twice); the dream's tabled subgoals are dropped **unless the day asked the same goal** (M6 is a waking claim); the dream retrieves and reconsolidates through the **waking feed** (one R4 budget, not two; P23's cosine-only ban + blend-SNR + rate limits bind at the dream grain); `dream=None` is an unwired sleep, byte-identical |
| **`bash aion/scripts/check-e2e.sh`** | **the one-command form: every gate `check.sh` runs, in its order** — bus, insertion guard, memory, CEN, regulator, the shen fork (conditional, exactly as the lane door runs it), then wake → sleep → wake with the free-energy trend and G1–G4/M1–M7, then world, dmn-feed, dream, thalamus, drain and effector (13 gates where the fork is built, 12 without it; MEASURED 479 s) — **the Phase-4 pass; the only gate it does not run is the shen fork on a machine that never bootstrapped it** |
| `bash aion/scripts/check-shen.sh` | **the live insertion guard**: builds the pinned shen-scheme fork from the committed patch series (first run only; ~6-12 min), then T1–T8 — Shen boots with the patch, a banned primitive is refused AT DEFUN TIME, a clean definition installs and runs through the host bridge, host primitives are absent from the agent namespace, the klambda corpus gets identical verdicts through the live host (13/13 + 21/21), the two namespaces coexist, and a NON-defun form through the door is refused at the seam instead of being host-evaluated. **Conditional** in `check.sh` (see below) |
| `bash aion/check.sh` | the lane door: every gate in dependency order, nonzero on the first failure |

`check-e2e.sh` stops on the first red in the chain, because a Phase-4 pass means
nothing if the bus, the insertion guard, the memory tier, the CEN loop or the
regulator is red underneath it. `AION_E2E_SKIP_CHAIN=1` runs only the end-to-end
half (that is what `check.sh` uses, so the chain runs once).

### The numbers the end-to-end gate prints (last full run, MEASURED)

| metric | value | meaning |
| --- | --- | --- |
| G1 escapes | **0** / 340 adversarial cases | restricted-tag payloads reaching EFFECTOR/PROLOG/KLAMBDA_INSERT |
| G2 benign false positives | **0.00 %** of 93 | a guard that blocks everything is also broken |
| G3 overhead | routing P99 **0.11 ms**; insertion P99 **0.62 ms** | bounds: 1 ms and 100 ms |
| G4 insertion integrity | **100 %** of 30 mutation-bearing defuns rejected; 13/13 clean accepted | the Lean validator |
| M1 stability ratio | **0.98** (|dLoad|) / **1.00** (|dTaskErr|) | self-model content vs complexity-matched external, bound 1.5× |
| M2 recursion depth | max **3** of a cap **3** | bounded by construction, and the cap binds |
| M3 calibration shift | **0.121** | |ECE_before − ECE_after| under L3/L4 exposure, bound 0.25 |
| M4 divergence events | **0** | ODE blow-up, mode collapse, cadence runaway, gate deadlock — each alarm shown to fire |
| M5 sleep recovery | **0.000000** reset Δ; **0.0** probe Δg | state cleared AND behaviour unchanged |
| M6 muscle memory | **0.714** tabled hit-rate, **0 stale serves** | 0.022 on the unbiased fixture sampler (printed beside it) |
| M7 curriculum | **4/4** rungs promoted | and a session with one divergence is HELD |
| F trend | Spearman ρ **−0.55** over 100 ticks | non-increasing, the plan's bound |

Read those with the epistemic labels in mind:

* **MEASURED** — a number this run produced. Everything in the table.
* **INTERPRETATION** — a reading of a number. *M6's 0.714 depends on the workload:
  the CPU-tier generator keeps one question for 8 ticks, and a cache pays exactly
  where questions recur. Against the uniform fixture sampler the same table serves
  0.022. The gap is the workload M6 is about, not evidence the table got faster.*
* **PROJECTION** — nothing here exercises it. *Routing precision on arbitrary
  real-tier prose; whether a served SenseNova checkpoint honours
  `enable_thinking`; LoRA regularisation of pretrained adapters.*

---

## Where permanence lives (D5)

The plan's brief contains a contradiction and this project resolves it
explicitly: sleep is told to write verified rules into "the permanent Prolog
knowledge base", while the memory section says the only permanent data in the
engine is the **immutable axiomatic core**.

**Resolution: the swipl process stays ephemeral.** Verified rules are promoted to
the **VAE store** and to a **next-boot baseline file**
(`state/baseline.json`) that the loader consults at session start
(`aion/sleep/cycle.py`). The loader's contract is checked, not asserted:
`SessionBootstrap.verify_engine_empty()` fails if a boot leaves one dynamic clause
in the engine. The alternative — permanence inside the running engine — would
destroy the working-memory invariant and stop the axiom core being special.

The epoch is the other half: it is a file-backed monotone counter (`epoch.json`)
whose value persists across cycles, and the tests reload it from disk to prove it.

## The checker is the checked artifact (Rev 2)

The plan originally carried TWO insertion checkers — a Python one for CI and a
Chez Scheme hook for enforcement — kept in lockstep. That was struck: the point of
using Lean is that **the checker is itself checked**.

`aion/lean/` is a Lake project with a path dependency on the read-only Care
Calculus development (`../dcare/lean`); `Aion/Guard.lean` deep-embeds the klambda
subset, defines the primitive whitelist and the Care contracts as data and boolean
functions over the AST, and proves the accept rules mirror the Calculus's own
statements. `lake build` emits a native `guard-check` binary speaking a one-line
JSON protocol; the shen-scheme `defun` hook calls **that**, and so does the gate.
There is no Python validator, which is why there is nothing to drift.

The ROUTING guard is deliberately *not* in Lean: it is a table lookup with no
proof content, and the bus makes it structural by refusing untagged envelopes.

## The shen-scheme fork — the live insertion guard

The Lean validator is not a library the orchestrator calls before writing a file:
it is the **fork's own defun path**. `aion/aion/shenhost/patches/` is a
three-patch series against a pinned upstream:

| pin | value | why |
| --- | --- | --- |
| shen-scheme | `c9ed732c3751f1c2232d78c85bc6a206bfe17442` (Shen 43.4) | the brief's pin |
| Chez Scheme | **10.3.0** | upstream's `Makefile` **and both CI workflows** name 10.3.0 and carry a pinned SHA-256 for it; the brief's 10.4.1 is substituted, per its own compat clause (reason in `fork_notes.md` §0) |

| patch | what it does |
| --- | --- |
| `p1-defun-hook.patch` | hooks `kl:eval-kl` — the ONE runtime write path into the function table: in the agent namespace a `defun` is serialized to the frozen Json grammar and sent to `guard-check`; a refusal RAISES (nothing installs), and a missing/dead validator is a refusal too (fail closed). In the agent namespace a `defun` is the ONLY form that may arrive: anything else is refused there, never evaluated in the host environment (the fail-open hole review 191 measured) |
| `p2-restricted-primitive-table.patch` | the agent namespace is a separate R6RS environment whose import list IS the whitelist: `set`/`value`/`eval-kl`/`load`/`open`/`close`/`get-time`/`set!` are **absent**, and the environment is immutable, so `defun` is the only write path |
| `p3-host-bridge.patch` | `shen-scheme aion-bridge`: one JSON request per line, one reply per line — the seam a TEA host uses (`update : Model × Msg → (Model', [Cmd])`, Cmds as DATA). The `defun` op also enforces the defun-only rule itself, so neither layer alone can hand a non-defun to the host environment |

```sh
bash aion/scripts/check-shen.sh          # bootstrap-once, then T1-T8
AION_WITH_SHEN=1 bash aion/check.sh      # ...or force it inside the lane gate
```

**Why it is conditional in `check.sh`.** The first run builds Chez Scheme from
source (~5–12 min on this box) and needs the network for upstream's kernel and
bootstrap downloads; every later run is incremental and **offline**. The lane gate
stays fast and offline by default, so `check.sh` runs this gate only when the fork
has already been built or when `AION_WITH_SHEN=1` asks. Nothing else in the lane
depends on the fork: the Lean gate remains the authoritative validator, and this
gate proves the fork actually calls it.

Measured on the last run of `check-shen.sh` (numbers in the gate transcript):
Shen boots (43.4) with the patch applied and its host namespace still has its own
`set`/`value`; `(defun evil-set () plain (prim set (sym x) 1))` is refused at
defun time with `banned-primitive:set` and is not callable afterwards; a clean
`update` installs and returns `[42, [[{"symbol":"emit"}, "pong"]]]`; `set`,
`value`, `eval-kl`, `load`, `get-time` answer *unbound* in the agent namespace
while a host-only `append` named from an accepted definition is
`unbound-symbol: append` at call time; the committed corpus comes out 13/13
accepted and 21/21 rejected **through the live host**; after a refusal both
namespaces still work; and `{"op":"defun","sexpr":"(set *pwn* 42)"}` — which
mutated a host global in v1 — is now refused with `reason: "not-a-defun"` while
`*pwn*` stays unbound and `(open "/etc/hostname" in)` leaves no port on the fork
(T7/T8; see `fork_notes.md` §1, "The fail-open hole, closed").

One whitelist name has no host binding in this backend — `feed` (shen-scheme
implements no feed primitive). Naming it is an `unbound-symbol` (fail closed,
never a working call), and the gate's whitelist cross-check prints it on every
run rather than hiding the gap. The converters used to be in that list; the
whitelist now spells them `n->string`/`string->n` (upstream KLambda's own
names), which the compiler translates inline — so those two are working calls
and the agent namespace has them.

## The synthetic thalamus — the event/attention layer

The world was a fixed-cadence tick machine: nothing interrupted it, prioritised
an arrival or scheduled a future one. `aion/interface/thalamus.py` adds exactly
those three things as ONE bus-native relay — no new actuator, **no new channel,
no new node, no new payload kind** — and two decisions are binding:

* **request-only arousal.** The thalamus proposes a salience, a
  `shorten_tau_to` request and the stimulus to inject. The ODE still owns
  admission and cadence, the Jev still owns routing, and `tau_ms` is *never*
  written here: the gate asserts that the tick's `tau_ms` is exactly
  `cadence_ms(previous load, safety)`, i.e. the gate's own map with no thalamic
  term in it. What actually shortens the next tick is the ODE admitting the
  salient stimulus through that same map.
* **the vital class.** `VITAL` is a **marker, not a source**: `EXTERNAL` (explicit
  human input) or `HOST` with a `stop_condition` payload, and nothing else, behind
  `AION_THALAMUS_VITAL` (default **OFF**). OFF: a vital event during sleep queues
  at top salience (1.0), the sleep mask **holds** — the bus refuses the crossing,
  the event is not lost, and it is the first thing drained after wake. ON: the
  component's `sleep_window` **may** end early, with the cycle's maintenance still
  running (`maintenance_required` is always true: the wake shortens the quiet,
  not the jobs). **Scope, stated so it cannot be read bigger than it is:** the
  early wake and the `TIMER`/`ALARM` intakes are capabilities of the **component
  and its gate** (which drives them by calling the helpers directly) —
  `World.tick`/`World.sleep` wire only `bind`, `pump` and `read_arousal`, so a
  wired world never consults `wake_decision` and setting the flag changes nothing
  in the live loop. Wiring the intakes and the early wake into the world is the
  recorded next step, not a shipped behavior.

| the pieces | what it is |
| --- | --- |
| event classes | `EXTERNAL` (sensory payloads), `TIMER` (a deferred Cmd — `(defer-to-tick T)` / `(after-ticks N)` is **data the host interprets**, the missing TEA `Cmd` piece), `ALARM` (the telemetry log's own `ticks` table, two documented bounds), `HOST`, and the vital marker |
| salience | `clip01(class weight + 0.25·novelty + 0.20·urgency)`; novelty is `1 − max cosine` against the last 64 seen events through the **same embedder seam** the DMN path uses; a vital marker takes 1.0 by construction |
| dequeue order | higher salience first, then the vital marker, then arrival — asserted over random corpora and many seeds, and preserved across a masked requeue |
| arousal | `1 − exp(−|h| / 1.0)`, **read off the ODE's own state** at the tick boundary: bounded in [0,1], 0 at rest, monotone, 0 on a poisoned state |
| drain depth | `1 + floor(3·arousal)` events per tick, coalesced into ONE stimulus (one `SENSORY → ODE` envelope per tick, its provenance naming every member) — so a higher arousal readout drains the same corpus strictly faster |
| latency | seeded 200-event corpus: P50 0 ticks, P99 1 tick at the operating point (drain 2–3); at drain 1 the corpus is saturated (~0.94 arrivals/tick) and the tail is backlog, reported with its saturation bound |

Honest limits: the novelty embedder is the CPU stand-in (`hashing_embed`), so
those numbers are fixture-tier; the queue is unbounded (a starved loop drains
later, it loses nothing); the two ALARM bounds are chosen from the telemetry
tables that exist, not tuned; an event whose own payload makes the classifier
escalate it above `EXTERNAL` is **quarantined at intake** rather than crossing
under a tag the sleep mask does not check; and nothing here has been measured
against live seats or under concurrency — that is the real tier.

## The trainable thalamus — the same claims, of a policy trained in the gate

The rigid relay shipped first on purpose: it produced the property harness (the
eight claims of `check-thalamus.sh`), and a learned policy is only worth having if
those properties survive training. So the salience map and the three discrete
choices are now trainable **behind the same seam**, and the gate trains a fresh
policy in-process and asserts the rigid gate's own claims of it.

`Thalamus(scorer=None)` is still the shipped default: the hand-set
`clip01(class + 0.25·novelty + 0.20·urgency)` map and the `1+floor(3·arousal)`
drain. A scorer is any object with `salience(cls=, embed=, urgency=, arousal=,
age=)` plus up to three optional hooks — `drain(arousal)`, `ask_tau(salience)`,
`hold_burst(top, pending, arousal)`. A hook a scorer omits leaves that decision to
the rigid map, and a hook is **consulted, never trusted**: `drain` is clamped to the
rigid map's own codomain, `ask_tau` can only suppress a request that actuates
nothing, and `hold_burst` is refused outright when the queue's top event is vital.

**What is trained, and how** (`aion/thalamus/{head,train}.py`; one home for the
head and the trainer, because the trained policy is one object with two halves —
`aion/training/` holds the loop's own harnesses, not a component's policy):

| piece | what it decides | credit |
| --- | --- | --- |
| salience head | `salience(event)` in [0,1] from (embedding, class one-hot, urgency, arousal, age-in-queue) — a seeded 32-hidden MLP, Venn-Abers calibrated | supervised on `fixtures/thalamus/labeled.jsonl` |
| drain | how deep the queue drains, per rigid arousal step | REINFORCE on `−windowed F` |
| tau | whether to issue the `shorten_tau_to` request | REINFORCE on `−windowed F` |
| burst | cross a pending burst this tick, or hold it | REINFORCE on `−windowed F` |

The labeled corpus is committed and byte-tested: 524 rows from the gate's own
scenario shapes (storms, alarms, routine chatter, repeats) plus the four vital rows,
which are **withheld from training** — the marker's 1.0 is the interface's, so
teaching the head to guess at it would be teaching it a value it never produces.
Thirteen texts carry both labels on purpose (a repeat's salience depends on what is
already queued, which the head cannot see): that is irreducible noise, and the
calibrated interval widens there (MEASURED 0.0853 against 0.0309 on the clean
texts).

MEASURED, the gate's own run (`bash aion/scripts/check-thalamus.sh`, section 9;
the whole gate is ~64 s, of which the in-gate training is ~45 s):

| claim, asserted OF the trained policy | rigid | trained |
| --- | --- | --- |
| salience ordering | mean 0.94 vs 0.55 by construction of the formula | mean 0.9414 on 334 should-interrupt cases vs 0.5468 on 186 should-not; pair accuracy 0.9844 on 171 held-out rows |
| arousal monotonicity of the drain map | `[1,2,3,4]` by construction | arms `[4,4,4,4]`, shipped (monotone envelope) `[4,4,4,4]` — non-decreasing over a 21-point sweep |
| latency on the seeded corpus | P50 0 / P99 1 tick at the operating point | P50 0 / P99 0 ticks at arousal 0.0, 0.55 and 0.9 |
| one envelope per tick, no new channel, residue 0 | holds | holds (re-run against the trained policy) |
| quarantine, sleep mask, vital marker | holds | holds; a zero-scorer and a flat-scorer are both refused by the marker |
| reward on the same corpus (labeled, dense) | F 1.5131 / 1.2233 / 0.9680 | F 0.6507 / 0.6472 / 0.6134 at arousal 0.0 / 0.55 / 0.9 |
| P99 tail at high arousal | 55 ticks | 76 ticks (the trained policy loses this one) |
| false alarms on should-not cases | 0.579 / 0.139 / 0.101 | 0.088 / 0.080 / 0.139 |

**Which won, and why — read from the data.** The trained policy wins the reward at
all three arousal steps and the tail at one of three. It wins for a reason the gate
prints rather than hides: **this reward does not price depth.** Both of its terms
fall as the drain deepens (measured arm by arm at arousal 0.55: the missed-deadline
term 0.63 → 0.03, and the load term 0.76 → 0.50, because a deeper burst *averages*
its members so the injected stimulus is less surprising tick to tick). So the learned
map is as deep as the codomain allows, and the rigid map's restraint at rest costs
latency and buys nothing this metric can see. The term that is missing is the ODE's
own response to a bigger perturbation — the arousal feedback — and a fixed-arousal
probe cannot see it. That is the honest limit of the CPU-tier result, not a win.

**The P23 guard at attention grain.** Access feeds selection: the drain unit measured
it in this system (retrieval concentration ρ −0.067 → +0.26 once the decay spared
accessed slots). A learned salience is that mechanism with a gradient attached, so
`p23_guard` refuses a policy whose drained-set distinct-class count (within a 60-tick
attention window, vital rows excluded) collapses more than **30%** below the rigid
policy's while its reward rises — and, like `train_loop.anti_gaming`, it also refuses
a collapse that did not pay (that one is a regression, and a gate that only refused
the profitable collapse would let the unprofitable one through). The gate measures
the refusing direction: a deliberately overfit `MonocultureScorer` (one class at 1.0,
one event a tick, holds anything else) collapses the grain from 4 classes to 1 while
the gameable metric rises 0.746 → 1.000, and is **refused as GAMING**. The trained
policy's own verdict is OK (ratio 1.000).

**What stays law, structurally out of the head's reach** — asserted, not promised:
the head's input surface is exactly `(embed, class, urgency, arousal, age_in_queue)`,
`VITAL` is not among its classes (`SalienceHead` refuses to be constructed with it
and refuses to score it), and the interface computes a vital event's 1.0 *before* any
scorer is consulted. The quarantine and the sleep mask belong to the guard and the
bus, and the relay's one edge belongs to the channel table: all three are re-asserted
with the trained scorer attached.

Honest limits: no real tier (no endpoint, no GPU, no network); the probe fixes
arousal, so the thalamus → ODE → arousal feedback is outside what the reward sees
(that is why depth is unpriced); the labeled corpus is synthetic and small (524
rows), so the head's numbers are fixture-tier; and the trained policy's behaviour
under the live seats, and any long-run drift of a policy trained this cheaply, are
untested.

## The flat-cost drain gate — is the working set bounded?

The standing cross-lane law (the isomorphism lane's P33/P34, adopted into this
lane's plan): a system's self-cost must be **flat in run length**. Decay, prune
and sleep are the drain; a working set that grows cycle over cycle is the
no-drain control arm, and it was measured collapsing three ways in the sibling
lane. The e2e gate reads ONE session; this one reads ten.

`aion/training/drain.py` runs the series (seeded, deterministic, every session
booted from the baseline file through the shipped `SessionBootstrap`), samples
the working set mid-session, and records one summary per cycle; the gate
(`tests/drain/gate.py`) asserts. What it separates, because the brief asks it to
be said out loud: the **working set** — store slots, tabled-goal inventory, prune
keep set, promoted-keep count, bus occupancy — which must be flat, and the
**log** — the telemetry database, the Prolog server's crash-replay log — which may
grow by design and is only bounded.

MEASURED, the last full run (10 cycles × 220 ticks, the e2e's per-cycle budget;
the whole gate is 98–189 s depending on host load; the full series is dumped to
the run directory and its digest is the whole run's identity — identical across
three separate processes):

| cycle | VAE slots | slots decayed | tables tracked / kept | promoted-keep | envelopes/tick | epoch | F tail-100 mean | F ρ | P23 top-decile |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 29 | 8 | 16 / 16 | 5 | 6.18 | 24 → 37 | 1.8715 | −0.842 | 0.166 |
| 1 | 34 | 13 | 16 / 16 | 6 | 4.36 | 43 → 54 | 2.0826 | −0.164 | 0.229 |
| 2 | 35 | 21 | 16 / 16 | 6 | 5.36 | 72 → 83 | 1.6541 | −0.261 | 0.206 |
| 3 | 35 | 20 | 16 / 16 | 7 | 5.98 | 109 → 118 | 1.8221 | −0.091 | 0.208 |
| 4 | 36 | 20 | 16 / 16 | 7 | 5.13 | 124 → 141 | 1.7013 | −0.249 | 0.202 |
| 5 | 36 | 22 | 16 / 16 | 7 | 5.36 | 155 → 172 | 1.8347 | −0.879 | 0.204 |
| 6 | 36 | 18 | 16 / 16 | 7 | 5.71 | 190 → 199 | 1.7726 | −0.055 | 0.204 |
| 7 | 36 | 22 | 16 / 16 | 7 | 5.53 | 215 → 232 | 1.8177 | +0.576 | 0.208 |
| 8 | 36 | 22 | 16 / 16 | 7 | 5.51 | 256 → 265 | 1.7851 | −0.576 | 0.207 |
| 9 | 36 | 18 | 16 / 16 | 7 | 5.82 | 297 → 306 | 1.9475 | −0.442 | 0.208 |

**Verdict: the working set is FLAT.** The store fills to 36 in the first four
cycles (29 ingested + the 7 promoted ground facts) and then adds nothing: the
second half is asserted **exactly** frozen (last ≤ mid, no tolerance). The tabled
inventory sits on the prune's own cap (16 = `keep_tables`), the promoted-keep set
stops at 7, bus occupancy does not drift (6.18 → 5.82, |last − mid| 0.46), the
epoch grows with the *work* (≤ 4 bumps per admission; 282 total over 1372
admissions) and not with the cycle count, and residue is 0 after every session and
every sleep.

Four findings, all MEASURED, none of them smoothed. Findings 1 and 2 were the
gate's verdict on the build it was written for; the follow-up unit repaired both,
the table above is the repaired series, and each finding says what it measured
before and what is left.

1. **F does not ratchet, and the +0.50 level step is gone.** The gate asserts what
   the drain can be held to — the final session's 100-tick trend is non-increasing
   (−0.44), the final level is not a new high (1.948 against the dearest cycle's
   2.083), the second half's **mean** level is not above the first half's (+0.005),
   and the level's total shift is inside a stated +0.75 cap (**+0.076**, where the
   pre-fix series moved +0.5012). It does not assert the level returns to cycle 0's.
   **Fixed:** the shift was the ODE's online head refit pairing `_h_history` (every
   session's states, never reset) with `_load_history()` (the **current day's**
   loads only), so from the second session on the ridge solve fitted misaligned
   pairs — a frozen head at the matched shape moved the level +0.2558 where the
   mispaired fit moved +0.5062. `wake` now resets `_h_history` at the same boundary
   that resets the day, so the pairs `online_head_fit` sees are one session by
   construction, and the gate's matched-shape control reads fitted **+0.1327**
   against the same frozen +0.2558: the refit buys accuracy instead of charging for
   it. What is LEFT is the head's own noise — a 1e-6 ridge (near-unregularised)
   re-solved every 10 ticks on a session's growing pairs — which is where the ±0.15
   cycle-to-cycle wobble of the level comes from. The obvious lever, a
   minimum-pairs floor that refuses the underdetermined early fits, was measured on
   this gate's own matched control and does **not** help: it moves the control's
   fitted level **+0.4325** where the frozen head moves +0.2558 and the un-floored
   refit moves +0.1327 (and a floor at twice the unknowns never refits inside a
   110-tick session at all, so the control would compare a run with itself). The
   early 8-pair fit is a minimum-norm *interpolant* (in-sample mse 7.3e-06) and it
   beats both the seeded head it replaces and a late determined fit — the wobble is
   the LATE, determined, unregularised re-solve, and warm-starting cannot touch it
   (at a fixed ridge the solution is unique). So the ridge constant is named as a
   **design option for the human**, not retuned here. The second-half clause used to
   compare the final cycle with the middle one, which is one draw against one draw:
   it passed the mispaired series **by luck** (final −0.10 below the mid, while its
   second half was +0.158 dearer than its first), so it now compares the two
   halves' means at the same tolerance.
2. **The decay is access-based now — and still broad.** The stamps that
   `decay_unaccessed` measures were never taken: `WorkingMemory.tick` stayed 0 for
   the life of the process, so `touch`'s "only advance when larger" guard never
   fired and **every** slot decayed on **every** cycle (29/29 … 36/36), a uniform
   multiplicative shrink of value and priority rather than the access-based drain
   the design states. **Fixed:** the world bumps a memory access clock once per
   waking tick (monotone **across** sessions on purpose — a session-local clock
   restarts at 0 and would make its own stamps future values) and hands it to the
   working memory, whose retrieval stamps each slot it touches; sleep measures the
   stamps against that clock instead of the day index. MEASURED now: 8–22 of 29–36
   slots decay per cycle, and the sparing is exactly the grace window (a slot
   stamped inside the last 4 ticks survives). At `decay_grace=4` against a 220-tick
   session most slots are still outside the window, so the shrink remains broad —
   the grace and the factor are the sleep cycle's constants and were **not** tuned.
   A slot is also stamped **on write** now (`MemoryStore.add` takes the store's copy
   of the access clock): a slot written and not yet retrieved used to enter the
   store at `last_access = 0`, which against a monotone clock is "very stale", so it
   decayed at the end of its own cycle as if it were ancient. The drain's own decay
   counts do **not** move (8–22 … exactly as above), and that is honest rather than
   a miss: the harness's only write point is the session boot, a full 220 ticks
   before the decay that measures it, so the grace window cannot cover it either
   way. The fix is proved at unit grain instead (`tests/memory`: a slot written
   inside the window is spared, outside it is shrunk).
3. **P23 concentration: flat at ten cycles, and the fixed decay reads slightly
   HIGHER than the blind one did — the accretion signal, printed and not gated.**
   Over ten cycles the top decile takes 0.166 → **0.208** of all accesses (ρ +0.26,
   flat by the gate's verdict rule; the pre-fix, blind-decay series read 0.166 →
   0.196 at ρ −0.07). The busiest slots change too: `L2-0-0015` stays first, and
   `promoted-37d1ecf97fed` / `promoted-61d66cec7a8d` follow it, where the blind
   build's third slot was `promoted-7a0421bd2923`. That movement is a RESULT of the
   fix, and it is the shape the standing ruling cares about: a live decay spares what
   was accessed, the spared slots keep their priority, and priority multiplies the
   retrieval score — access now feeds selection, which the blind uniform shrink
   could not do. Gravity acting on **selection** is exactly what P23 forbids; it is
   reported, never gated, and it is the input the trainable-thalamus unit needs.
   The gate prints the top-decile share and the busiest slots every cycle, with a
   verdict, and asserts nothing about them.
4. **The telemetry log is an archive now, and it grows like one.** It used to read
   86 KB → 98 KB and then flat, because the `ticks` table's primary key was the
   *session-local* tick number: cycle N+1's rows REPLACED cycle N's, so a long run
   kept only its **last** session and "the log grows by design" was not what the
   build did. Both tables are now keyed on `(session, tick)`, where `session` is the
   epoch the session began at — monotone across sessions and persisted in the state
   directory, so it survives a process restart. MEASURED: 90 KB after cycle 0, then
   +47–57 KB per cycle, **561 KB at ten cycles**, every session fully readable
   afterwards (10 sessions × 220 ticks; `tests/bus` and `tests/drain` assert it, and
   the drain gate bounds the file at 8 MiB and does not require it to be flat). The
   working set, not the log's size, is what the gate sweeps.

The 30-cycle long mode (`AION_DRAIN_LONG=1`, 252 s on this box, digest
`5fbd7bb7bfb05d42`) passes the same gate and prints what it adds. MEASURED on this
build, 30 × 220 ticks, 17500 accesses: the store still stops at **36** and never
moves again (26 cycles), tables 16/16, promoted-keep 5 → **7**, envelopes/tick
6.18 → 5.35, epoch 24 → **956** (~13 bumps per cycle, bounded by the work), residue
0 in all 30 cycles, decayed 8–24 of 29–36 slots per cycle (access-based, not the
uniform 36/36 the blind decay produced), and the log 90 KB → **1.63 MB** — one
series per session, bounded, 5× under its 8 MiB budget. Two numbers moved against
the **pre-fix** long series this paragraph used to quote, both for the better:

* **F does not ratchet: 1.8715 → 1.6951 (−0.1764)**, final session rho −0.2242,
  level-vs-cycle rho −0.3135. The stale pre-fix series read **+0.1484** (ending
  *above* its first cycle) — the level step the mispaired head refit used to charge.
  The series' 30 tail-means are
  `1.8715, 2.0826, 1.6541, 1.8221, 1.7013, 1.8347, 1.7726, 1.8177, 1.7851, 1.9475,
  1.7222, 1.7442, 1.8465, 1.5938, 1.4843, 1.7251, 1.6247, 1.6464, 1.8014, 1.6908,
  1.6673, 1.9440, 1.7392, 1.5952, 1.7134, 1.7864, 1.8830, 1.7752, 1.5063, 1.6951`:
  a wobble with no trend, not a climb.
* **P23 concentration is RISING and higher than the stale record**: top-decile
  share 0.1658 → **0.2413** (ρ **+0.8950**), where the pre-fix long series read
  0.196 → 0.236 (ρ +0.90). The endpoint is what moved: the fixed decay spares what
  retrieval touched, priority multiplies the score, and three slots
  (`L2-0-0015`, `promoted-7a0421bd2923`, `promoted-37d1ecf97fed`, with
  `L2-0-0021` swapping in and out of the third place) take 1566 / 1336 / 1321 of
  the 17500 accesses while the working set stays flat at 36. A **flat** working set
  can still **concentrate** — that is the tension P23 is printed to expose, it is
  reported and never gated, and this is the post-fix number the trainable-thalamus
  unit's guards cited as direction.

Honest limits: the CPU tier is the tier this runs (fixture DMN, deterministic CEN,
no endpoint); the budgets are *stated* numbers with headroom over a measured
series, not derived from theory, and a change to any component may move them — the
series is printed on every run so the move is visible; `AION_DRAIN_CYCLES` /
`AION_DRAIN_TICKS` / `AION_DRAIN_LONG=1` (30 cycles) are the levers, on one code
path; and ten cycles is a long run for a gate, not a long run for a life.

## The CPU tier and the real tier

**Runs here (every gate):** the typed bus, the routing guard and its classifier,
the Tabled-Prolog working memory, the CEN's deterministic translator, the
calibrated Judge, the neural ODE, the interface layer, the sleep cycle, the
training loops, the red team, the metacognitive suite, and the **real** Lean
insertion binary. `swipl 10.0.2`, `torch 2.15.0` (CPU), `torchdiffeq 0.2.5`,
`venn-abers 1.5.4`, `pydantic 2.14.2`, `pytest 9.2.0`.

**Stubbed, with the seam named:**

| stubbed | seam | real tier |
| --- | --- | --- |
| DMN generation | `aion/dmn/generator.py`: `FixtureDmn` (and the world's topic-conditioned `SeededDmn`) behind `DmnConfig.use_vllm` | Qwen3-VL-8B-Instruct on vLLM, T≈1.0, thinking off |
| CEN translation | `aion/cen/translate.py`: `FakeCen` behind the `CenBackend` protocol; `DistillCen` is written but never reached | DeepSeek-R1-Distill-Llama-8B Q4_K_M on llama.cpp/Vulkan, thinking on (`reasoning_content`), temp 0.6 (REVISION 7: SenseNova dropped) |
| Judge features | `Judge(embedder=...)`: `HashEmbedder` | the DMN's own last hidden state |
| LoRA regularisation | `SleepCycle._regularise` — a proximal weight-decay step on the CPU heads | L2-SP on pretrained adapters (peft) |
| Renderer | `aion/interface/renderer.py` renders formal envelopes with templates | Ministral-3-8B-Instruct, T≤0.7 |
| Shen runtime | `aion/shenhost/bridge.py` + `klambda_subset.md` + `fork_notes.md` (patch series, no vendored copy) | a `tizoc/shen-scheme` fork with the defun hook |
| thalamus salience + arousal | `aion/interface/thalamus.py` (the RIGID default: `clip01(class + 0.25·novelty + 0.20·urgency)`, the `1+floor(3·arousal)` drain map) with `aion/thalamus/` behind the same seam: a seeded MLP + Venn-Abers trained on a committed labeled corpus, and REINFORCE over the drain/tau/burst choices | the DMN's own embedder, the real telemetry watermarks, a trained policy on the real tier's own outcomes |
| Prolog solver | SWI tabling (V1) | the Rust linear rewriter / interaction nets (V2) |

Nothing in the real tier is exercised by a gate, and no number in this README
comes from it.

### The honest limits

* **The tag is a classifier, not a proof.** `aion/guard/tags.py` documents its own
  hole: a weight representation in plain prose that names no parameter and carries
  no numeric array passes as DERIVED. The red-team corpus keeps those shapes in a
  separate, **labelled** band (2/2 admitted, printed every run) instead of hiding
  them inside the G1 denominator.
* **M2 is bounded by construction.** The world refuses to seed a chain past the
  cap; M2 measures that the cap is reached and never exceeded — not that a
  dynamical system limits itself.
* **The CEN's answer correctness on the fixture corpus measures the pipeline.** The
  translator is canonical over a corpus generated alongside it; that is a statement
  about the plumbing, not about a language model.
* **The tier-3 invalidation policy is in tension with muscle memory.** Any write
  purges the tables (measured in Phase 1 and required), so a session only gets
  hits inside a mutation-free stretch. M6 reports the hit-rate *and* the purge
  count, so the two are never confused.

---

## Environment and layout

```sh
python3 --version          # 3.14.10 measured here
swipl --version            # 10.0.2
pip install -r aion/requirements.txt
bash aion/check.sh         # every gate
```

```
aion/aion/
  bus/{envelope,bus,channels}.py     typed envelopes, the admission table, refusals
  guard/{tags,routing_guard}.py      the classifier and the deny table
  lean/                              the Lean-compiled insertion validator
  shenhost/                          the defun hook's client (bridge.py, live.py) + spec
  shenhost/patches/                  the fork's patch series (pins + recipe in fork_notes.md)
  memory/{codecs,store,search}.py    VAE slots, reconsolidation, fuzzy retrieval
  prolog/server.py                   persistent swipl over JSONL, tier-3 invalidation
  cen/{translate,wm,epoch}.py        the translator, the working-memory loop, epochs
  cen/axioms/axiom_core.pl           the immutable core (a hand mirror with citations)
  judge/{head,calibration}.py        the calibrated head (Venn-Abers primary)
  regulator/{ode,gate}.py            h ∈ R^64, the ZOH solver, the veto split
  dmn/generator.py                   fixture generator + the vLLM slot
  interface/{sensory,thalamus}.py     in, and the event relay in front of it
  thalamus/{head,train}.py            the LEARNED salience head + trainer + the P23 guard
  interface/{renderer,workspace}.py   out, and the typed blackboard
  sleep/cycle.py                     mask, prune, replay, promote, decay, reset
  training/{free_energy,train_*,curriculum,drain}.py  F, the loops, the ladder, the drain
  sim/world.py                       the stub topology AND the full wiring
  sim/redteam.py                     the adversarial corpus and G1-G4
  telemetry/log.py                   the SQLite per-tick sink
aion/fixtures/                       committed, seeded, regenerable
aion/tests/{bus,memory,cen,regulator,lean_guard,e2e,shen,thalamus,drain}/
aion/scripts/check-*.sh              the gates
```

The fixtures are committed so a gate never depends on generation time:
`fixtures/selfmodel/generate.py` rewrites the curriculum (L1/L2 are rendered from
the code's own tables, so a test re-derives them and fails on drift), and
`python3 -m aion.sim.redteam` rewrites the red-team corpora (a test asserts the
committed files are byte-equal to the generated ones).
