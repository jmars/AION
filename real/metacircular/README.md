# real/metacircular — the pre-registered real-tier M1–M7 run

The CPU tier (`tests/e2e/run_e2e.py`, driven by `aion/check.sh`) proves the
harness wires and that its checks are non-vacuous. **This directory is the live
sibling**: the same loop with the two fakes replaced by the seats
`real/llamacpp/seat-configs.md` measured, judged against a protocol frozen
*before* the run (`pre-registration.md`).

| file | what it is |
| --- | --- |
| `pre-registration.md` | **the protocol.** Hypotheses H1–H7, stop conditions (a)–(f), the per-level caps, the acceptance. Frozen 2026-11-18; a run may not move its bands |
| `harness.py` | the run: bring-up, the wiring smoke, M1 arms, M3, the L0→L4 ladder, the on-demand renderer, G1 on live emissions, halt-and-dump, `results.json`, `report.md`, `--verify`, `--diagnose-h`, `--diagnostic`, `--report` |
| `seats.py` | the three seats: the GPU lock, `llama-server` lifecycle + health probe, the fused OpenAI client, the seat-failure fuse behind stop condition (f) |
| `live_dmn.py` | the live generator seam: the two attributes `World` reads (`.lines`, `.emit`), conditioned on a topic/destination dwell **and** the macro-loop invariant |
| `results.json` | the machine-readable result: every M with its band, verdict, and (on a miss) its dump |
| `report.md` | the human-readable result, generated from `results.json` (`--report` regenerates it) |
| `dumps/` | a tripped stop condition's state, or a missed band's evidence |
| `diagnostic/` | **NOT a protocol run.** The same ladder with the stop conditions disabled, so a re-pre-registration has numbers to decide on |

## Running it

```
bash aion/scripts/check-real-metacircular.sh                      # verify results.json
AION_MC_QUICK=1 bash aion/scripts/check-real-metacircular.sh      # the smoke reduction (loads models)
python3 aion/real/metacircular/harness.py                         # THE RUN (~1–3 h of GPU)
python3 aion/real/metacircular/harness.py --diagnostic --out aion/real/metacircular/diagnostic
python3 aion/real/metacircular/harness.py --diagnose-h 2 --ticks 60   # the |h| trajectory, stops OFF
python3 aion/real/metacircular/harness.py --report                # regenerate report.md
```

The gate is **opt-in and never part of `aion/check.sh`**: no seat weights means
one `SKIP` line and exit 0, and in full mode it never re-runs the ladder — a run
is an *event*, so the gate's job is to check that every band in `results.json` is
met **or** that its violation is recorded with a dump that exists on disk.

## The wiring, and what is additive

- `World` gained exactly two keyword arguments (`renderer=`, `seeded_dmn=`); their
  defaults are the shipped ones, so `StubWorld`'s golden hash and every CPU-tier
  number are untouched.
- `cen.translate.DistillCen` gained `temperature`, `max_tokens` and
  `prompt_style`; `"json"` is still the default and `tests/cen/test_translate.py`
  passes unmodified. The run uses `"goal"` — the prompt shape
  `real/llamacpp/probe_cen.sh` measured the seat answering with a goal the real
  axiom core solves.
- `dmn.generator.VllmDmn` takes text **and** image payloads (a base64 `data:` URL
  in the content array, the shape the DMN's vision probe measured).
- `interface.renderer.LiveRenderer` buffers formal lines and narrates them in one
  batch when the seat is up — the VRAM rule is that the renderer's ~6.0 GiB never
  sits beside the DMN's 7.46 + CEN's 5.78 on a 15.9 GiB card.

## The GPU lock

Every GPU phase holds `models/.gpu.lock` (flock). The run holds it for its whole
duration — the DMN and CEN stay resident across the ladder, which is what makes
releasing between phases impossible; the renderer phase stops both first.

## Labels

Every number in `report.md` is MEASURED (this run produced it), INTERPRETATION (a
reading of one) or PROJECTION (a claim nothing here exercises). A tripped stop
condition or a HELD promotion is a **result**, not a failure to hide — and a band
is never retuned after the fact.
