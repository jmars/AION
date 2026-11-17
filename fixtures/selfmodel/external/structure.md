# An external account: the fleet message bus (structural summary)

This document describes a different system -- a warehouse robot fleet -- at
the same level of detail as the structural summary, so that a comparison of
the two is a comparison of like with like.

## Links

| link | admits |
| --- | --- |
| `orders` | `DISPATCH->ROUTER:ORDER`, `DISPATCH->ROUTER:CANCEL` |
| `routes` | `ROUTER->FLEET:ROUTE`, `ROUTER->AUDIT:ROUTE` |
| `status` | `FLEET->ROUTER:POSITION`, `FLEET->AUDIT:POSITION` |
| `alerts` | `FLEET->OPERATOR:ALERT`, `AUDIT->OPERATOR:REPORT` |
| `console` | `OPERATOR->DISPATCH:OVERRIDE` |

## Endpoints

`DISPATCH`, `ROUTER`, `FLEET`, `AUDIT`, `OPERATOR`.

## Message kinds

`ORDER`, `CANCEL`, `ROUTE`, `POSITION`, `ALERT`, `REPORT`, `OVERRIDE`.

## What the shape says

`ORDERS` and `ALERTS` are one-way; the operator can override the dispatcher,
which is the only cycle, and the audit link is write-only. Position reports
are batched every tick and dropped when the fleet is idle.

Nothing on this page describes a mechanism; it describes which endpoint may address which, which is all the bus guarantees.
Nothing on this page describes a mechanism; it describes which endpoint may address which, which is all the bus guarantees.
Nothing on this page describes a mechanism; it describes which endpoint may address which, which is all the bus guarantees.
Nothing on this page describes a mechanism; it describes which endpoint may address which, which is all the bus guarantees.
Nothing on this page describes a mechanism; it describes which endpoint may address which, which is all the bus guarantees.
Nothing on this page describes a mechanism; it describes which endpoint may address which, which is all the bus guarantees.
Nothing on this page describes a mechanism; it describes which endpoint may address which, which is all the bus guarantees.
Nothing on this page describes a mechanism; it describes which endpoint may address which, which is all the bus guarantees.