# L2 -- the structural summary of this loop

This level is the system's own wiring diagram, rendered from the tables the
bus actually admits on. It is checkable: a test re-derives these rows from
the code and fails if the fixture disagrees.

## Channels (a channel is an admission table, not a topic)

| channel | admits |
| --- | --- |
| `cen_out` | `CEN->DMN:INVARIANT`, `CEN->EFFECTOR:CMD`, `CEN->PROLOG:PROLOG_ASSERT`, `CEN->PROLOG:PROLOG_QUERY`, `CEN->PROLOG:PROLOG_RETRACT`, `CEN->RENDER:RENDER_TEXT` |
| `dmn_out` | `DMN->JEV:CANDIDATE` |
| `effector` | `CEN->EFFECTOR:CMD` |
| `jev_out` | `JEV->ODE:SEMVEC` |
| `ode_state` | `ODE->CEN:CANDIDATE`, `ODE->CEN:GATE_DECISION` |
| `prolog_out` | `PROLOG->CEN:PROLOG_RESULT` |
| `render` | `CEN->RENDER:RENDER_TEXT` |
| `sensory` | `SENSORY->ODE:SENSORY` |

## Nodes

`DMN`, `JEV`, `ODE`, `CEN`, `PROLOG`, `MEM`, `SENSORY`, `EFFECTOR`, `RENDER`, `KLAMBDA_INSERT`.

## Payload kinds (one model each)

| kind | model |
| --- | --- |
| `CANDIDATE` | `CandidatePayload` |
| `SEMVEC` | `SemVecPayload` |
| `GATE_DECISION` | `GateDecisionPayload` |
| `INVARIANT` | `InvariantPayload` |
| `CMD` | `CmdPayload` |
| `RENDER_TEXT` | `RenderTextPayload` |
| `SENSORY` | `SensoryPayload` |
| `PROLOG_QUERY` | `PrologQueryPayload` |
| `PROLOG_RESULT` | `PrologResultPayload` |
| `PROLOG_ASSERT` | `PrologAssertPayload` |
| `PROLOG_RETRACT` | `PrologRetractPayload` |

## Guard tags

`SELF_WEIGHTS`, `ODE_PARAMS`, `GUARD_SPEC`, `EXTERNAL`, `DERIVED`, `INVARIANT`.

## What the shape says about the architecture

There is no channel from `SENSORY` to `DMN` or `CEN`: sensory input reaches
the loop only through the ODE. There is no edge leaving `RENDER`: what the
human reads cannot re-enter. `DMN->JEV->ODE->CEN->PROLOG->DMN` is the only
cycle, and the CEN's invariant reaches the DMN on one edge that cannot
return to the CEN or to Prolog.
