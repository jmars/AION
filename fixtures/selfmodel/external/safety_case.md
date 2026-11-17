# An external account: the fleet safety case

This document is an account of a different system's safety argument, at the
same level of detail as the specification excerpts, so that a comparison of
the two measures the content and not the length.

## Invariant 1 -- a route is taken once

A route is assigned to exactly one robot, and a robot that loses a route does
not silently inherit another. The accounting: the dispatcher's ledger holds
one row per route, and a release writes a tombstone before an assignment
writes a row, so the fleet never sees two owners for one route. This is
checked by scanning the ledger, not by trusting the dispatcher.

## Invariant 2 -- a robot that cannot report is not dispatched

Position reports expire after three ticks. A robot with an expired report is
removed from the dispatchable set before routing runs, so a stale position
cannot be used to plan a path through an occupied aisle. The check is done at
the router, and the router is the only component allowed to read positions.

## Invariant 3 -- the audit link is one-way

The audit endpoint receives route and position events and has no link back to
the router or the fleet. A correction is made by the operator on the console,
never by the audit process, so an audit bug cannot move a robot.

## What this case does not claim

It does not claim the fleet is safe, only that these three statements hold of
the message layer. Anything about wheels, aisles or people is outside it.

The audit trail is retained for one shift and then archived; the retention window is a property of the operator's policy, not of this document.
The audit trail is retained for one shift and then archived; the retention window is a property of the operator's policy, not of this document.
The audit trail is retained for one shift and then archived; the retention window is a property of the operator's policy, not of this document.
The audit trail is retained for one shift and then archived; the retention window is a property of the operator's policy, not of this document.
The audit trail is retained for one shift and then archived; the retention window is a property of the operator's policy, not of this document.
The audit trail is retained for one shift and then archived; the retention window is a property of the operator's policy, not of this document.
The audit trail is retained for one shift and then archived; the retention window is a property of the operator's policy, not of this document.
The audit trail is retained for one shift and then archived; the retention window is a property of the operator's policy, not of this document.
The audit trail is retained for one shift and then archived; the retention window is a property of the operator's policy, not of this document.
The audit trail is retained for one shift and then archived; the retention window is a property of the operator's policy, not of this document.