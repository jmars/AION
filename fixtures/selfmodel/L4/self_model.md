# L4 -- the self-model

This is a description of the system reading it: a generative network that
emits candidates, a calibrated head that scores them, a continuous regulator
that admits or throttles them, a translator that turns an admitted candidate
into one formal query, an ephemeral Prolog working memory over an immutable
axiom core, and a guard that decides what may cross which boundary.

## The loop, described from inside

A tick begins with an input. The input reaches the regulator as a vector and
reaches nothing else. The generator produces a candidate -- prose plus
proposed formal terms -- sealed with a tag chosen from its CONTENT, not from
who produced it. The head scores novelty, relevance and safety, and reports
them with a calibrated interval. The regulator composes an admission value and
a cadence from the load and the safety alone; the head's semantics decide the
route alone. Neither actuates the other's variable. If admitted, the
translator emits one goal with the assumptions its working memory may assert;
the memory asserts, solves, retracts, and proves that nothing it asserted
survives the reduction. The reduced invariant seeds the next tick, and on that
one edge the loop closes.

## What the self-model may not contain

Not one weight, not one parameter, not the routing table itself. A model of
the mechanism is a description of its shape; the raw form has no route, and
this document is not an exception to that.
