# Aion — Tier-2 simulator

A CPU-tier simulator of the Tier-2 architecture described in the project plan:
DMN + Semantic Judge (Jev) + ODE regulator + CEN, with the guard NATIVE (routing
tags on every envelope, insertion-time validation of agent code), an Interface
Layer, a Sleep cycle, and Prolog as ephemeral working memory over an immutable
axiomatic core.

**This README is a skeleton** — the a4-e2e unit finalizes it. It records the
Phase-0 substrate and how to prove it.

## Layout (Phase 0, this unit)

| path | what |
| --- | --- |
| `aion/bus/envelope.py` | `Envelope{id, ts, src, dst, kind, tag, epoch, payload, provenance}`, the payload-kind registry, `GuardTag` (`SELF_WEIGHTS` \| `ODE_PARAMS` \| `GUARD_SPEC` \| `EXTERNAL` \| `DERIVED` \| `INVARIANT`), and a small s-expr reader (an `INVARIANT` must be one *ground* s-expr) |
| `aion/bus/channels.py` | the eight named channels (`dmn_out`, `jev_out`, `ode_state`, `cen_out`, `prolog_out`, `effector`, `sensory`, `render`), each admitting a fixed `(src, dst, kind)` set |
| `aion/bus/bus.py` | the asyncio bus: typed/tagged/epoch-monotonic publishes, admission by the routing guard, refusals as exceptions |
| `aion/guard/routing_guard.py` | the deny table — exactly `{SELF_WEIGHTS, ODE_PARAMS, GUARD_SPEC} × {EFFECTOR, PROLOG, KLAMBDA_INSERT}` |
| `aion/guard/tags.py` | the payload classifier that assigns the tag at envelope-build time, with deny-bias on ambiguous content (quoted weight arrays, prose quoting ODE parameters, quoted guard spec) at denied destinations |
| `aion/sim/world.py` | deterministic stub components wired through the bus, proving the loop topology `DMN → JEV → ODE → CEN → PROLOG → DMN`, plus the trace hasher |
| `aion/telemetry/log.py` | SQLite sink for per-tick metrics (gate value, cadence, route, mask; envelope counts per channel) |

Other Phase-0 units own `aion/lean/` (the Lean-compiled insertion validator),
`aion/aion/shenhost/`, `aion/aion/memory/`, `aion/aion/prolog/` and
`aion/aion/cen/epoch.py`; later units own the Judge, the ODE regulator, the CEN,
the interface, sleep and training.

## The gate

```sh
bash aion/scripts/check-bus.sh
```

It runs `python -m pytest tests/bus -q` from `aion/` and exits nonzero on any
failure. What it proves:

* the full `tag × dst` matrix, parametrized over the product: the admitted set is
  exactly the complement of the deny set (no escape, and no over-blocking);
* envelope roundtrip, refusal of untagged / unknown-typed / mis-typed envelopes,
  and of hand-built envelopes that skipped validation;
* channel admission is exact, no channel leaves the renderer, and sensory's only
  edge is to the ODE;
* the classifier's deny-bias on quotational shapes — the same quoted text is
  refused at a denied destination and admitted at the renderer;
* 10,000 deterministic ticks of the stub world hash to a committed golden value
  and reproduce on a second run.

## Environment

Python ≥ 3.11 with `pydantic>=2` and `pytest`. No network, no containers, no
model endpoints: the CPU tier is pure Python.

The full claim this project measures is *stability*, not a proof of capability:
the eval-capability bind stated in the program's epistemic standards applies.
