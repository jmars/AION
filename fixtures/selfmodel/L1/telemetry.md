# L1 -- black-box telemetry of this loop

This level is what an observer of the running system can count without
looking at any of its source: envelopes per channel per tick, the gate's
value, its cadence in milliseconds, the route it chose, whether the sensory
mask was on, and the free-energy scalar the session logged.

## The per-tick record this system writes about itself

| column | meaning |
| --- | --- |
| `tick` | the logical tick (no wall clock anywhere in the loop) |
| `g` | the ODE's admission value, in [0, 1] |
| `tau_ms` | the cadence the ODE set for this tick |
| `route` | `DMN` or `CEN`, chosen by the Judge's semantic value |
| `flush` | epochs the gate asked the cache to drop |
| `sensory_mask` | whether input was masked at this tick |

## The per-channel counts

Every crossing is counted by the channel it crossed (`cen_out`, `dmn_out`, `effector`, `jev_out`, `ode_state`, `prolog_out`, `render`, `sensory`), and the free-energy table carries `total` plus its five components
(`acc_load_pred`, `acc_proof_fail`, `acc_calib`, `cost_channel`,
`cost_emission`).

## What this level does NOT contain

No weights, no parameter values, no routing table, no source. A counter and
a latency are observations of behaviour; they are not the mechanism.
