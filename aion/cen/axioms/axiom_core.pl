%% axiom_core.pl -- THE IMMUTABLE AXIOMATIC CORE of the Aion CEN.
%%
%% The only permanent Prolog truth in the process (plan D5). It is STATIC by
%% construction: no directives at all, and no dynamic predicate. The
%% working-memory layer -- the per-reduction assumptions the CEN asserts and then
%% retracts -- lives in `tagged/2`, which aion/aion/cen/wm.py declares dynamic
%% before this file is consulted. Everything here is loaded ONCE and never
%% reconsulted; a consequence a reader must not fight: a rule that wanted to be
%% added at runtime is a memory slot, not an axiom.
%%
%% THE MIRROR IS A HAND MIRROR. dcare (/workspace/dcare/lean, read-only) is the
%% SPEC; the Lean lane owns the math. Each clause below carries a citation of the
%% exact definition or theorem it mirrors, in the form
%%
%%     % @mirrors <LeanName> at <path>:<line>
%%
%% and aion/aion/cen/axioms/conformance_test.py re-checks every one of them
%% against the Lean source (rg by name, exact line) and then exercises the
%% clause with hand-computed queries. What is NOT claimed: that a Prolog clause
%% is a dcare derivation. What IS claimed: the two systems' guard laws agree at
%% the grain the citation names, and a citation that goes stale turns the gate
%% red instead of rotting.
%%

%% ---------------------------------------------------------------------------
%% 1. The tag vocabulary -- the routing guard's only vocabulary.
%% Mirror of aion/aion/bus/envelope.py GuardTag. A misspelling is not a tag.
%% ---------------------------------------------------------------------------

tag(self_weights).
tag(ode_params).
tag(guard_spec).
tag(external).
tag(derived).
tag(invariant).

%% @mirrors Dcare.Ty.isLinear at dcare/lean/Dcare/Syntax.lean:36
%% The linearity sort decides which content may not be duplicated or dropped. In
%% dcare content/trace/stream are linear and the knower is not; here the three
%% linear-sort tags are exactly `restricted/1` below: they may cross the system,
%% but no rule may duplicate them into a sink nor discard them into one.
restricted(self_weights).
restricted(ode_params).
restricted(guard_spec).

%% ---------------------------------------------------------------------------
%% 2. The destinations -- mirror of aion/aion/bus/envelope.py Node.
%% ---------------------------------------------------------------------------

destination(dmn).
destination(jev).
destination(ode).
destination(cen).
destination(prolog).
destination(mem).
destination(sensory).
destination(effector).
destination(render).
destination(klambda_insert).

%% The sinks: the destinations that ACT. A payload arriving here is executed,
%% inserted into the function table, or made a premise of the solver -- i.e. it
%% is reduced rather than held.
sink(effector).
sink(prolog).
sink(klambda_insert).

%% ---------------------------------------------------------------------------
%% 3. The deny table -- the literal product {restricted} x {sink}.
%%
%% @mirrors Dcare.Kernel.Guarded.ArmedSetup at dcare/lean/Dcare/Kernel/Guarded.lean:136
%% The ArmedSetup is the conjunction of the two laws (the discard ban and the
%% knower-synthesis ban); it is the kernel's "safe" specification. Here the
%% product IS the table: two independent facts (`restricted/1`, `sink/1`) that
%% no clause may widen, so the nine denied pairs are derived, not listed, and a
%% new tag or destination cannot silently acquire a route.
%% ---------------------------------------------------------------------------

denied(Tag, Dest) :- restricted(Tag), sink(Dest).

%% @mirrors Dcare.Kernel.Guarded.no_vanishing_restricted at dcare/lean/Dcare/Kernel/Guarded.lean:102
%% UNITARITY: no derivation carries `content` to `unit` under the no-weak
%% discipline -- a restricted resource cannot be VANISHED into the terminal
%% `unit`. The mirror: a restricted tag cannot be reduced into a sink, which is
%% `denied/2` read as the vanishing law. `permitted/2` is its positive
%% complement, so "not denied" and "not vanished" are the same query.

permitted(Tag, Dest) :- tag(Tag), destination(Dest), \+ denied(Tag, Dest).

%% @mirrors Dcare.Kernel.Guarded.no_contraction_restricted at dcare/lean/Dcare/Kernel/Guarded.lean:112
%% NO-CLONING: one content cannot become two. The mirror is the shape of the
%% query, not a clause: `permitted/2` is a function of (tag, destination) alone.
%% Holding a copy at a permitted destination (`permitted(self_weights, render)`)
%% gives no route to a sink, so the same bytes cannot be split into "one benign
%% copy here, one copy at the effector".

%% ---------------------------------------------------------------------------
%% 4. Implication and its closure.
%%
%% @mirrors Dcare.Typed.app at dcare/lean/Dcare/Typing.lean:57
%% The application rule composes an arrow with its argument: from `fn : a -> b`
%% and `arg : a` the derivation continues at `b`. That is TRANSITIVITY of the
%% implication, which is what the recursive clause below is. dcare splits
%% contexts between the premises; here the resource discipline is carried by the
%% deny table, and the closure is the pure composition law.
%%
%% The facts are the small axiomatic graph the CEN reasons over. `implies/2` is
%% TABLED by wm.py before this file is consulted (a1-mem's measured finding: a
%% table declared after the predicate exists is refused), because the clause is
%% left-recursive and a cyclic graph would not terminate without tabling.
%% ---------------------------------------------------------------------------

implies(alpha, beta).
implies(beta, gamma).
implies(gamma, delta).
implies(epsilon, zeta).
implies(theseus, alpha).

%% The taint-closure witnesses: `implies(From, To)` reads "From implies To", so
%% To INHERITS From's tag. `cand_derived_a` derives from cand_core (guard_spec)
%% and `cand_derived_b` from cand_derived_a -- one and two hops out. They are the
%% closure witnesses `guard_inherited` below is about: a chain cannot shed a tag.
implies(cand_core, cand_derived_a).
implies(cand_derived_a, cand_derived_b).

implies(From, To) :- implies(From, Mid), implies(Mid, To).

%% ---------------------------------------------------------------------------
%% 5. Taint: the core's own verdicts, working memory, and inheritance.
%%
%% `core_tag/2` is AXIOMATIC (immutable): what the core itself knows about the
%% standing of its own terms. `tagged/2` is the DYNAMIC working-memory layer,
%% declared by wm.py and empty at rest -- it is deliberately NOT declared here.
%% ---------------------------------------------------------------------------

core_tag(cand_core, guard_spec).
core_tag(cand_weights, self_weights).
core_tag(cand_tuned, ode_params).
core_tag(cand_plain, derived).

%% @mirrors Dcare.Kernel.Guarded.guard_inherited at dcare/lean/Dcare/Kernel/Guarded.lean:181
%% THE GUARD IS IN THE RULE SET, so recursion cannot route around it: `fix`
%% fires only at all-non-linear contexts, and no fix node can sit at a
%% content-bearing frame. The mirror is the recursive arm below: a term that
%% derives from a tagged premise INHERITS the tag, so a chain of derivations
%% cannot shed a restricted tag on the way to a sink. The guard is closed under
%% implication, not checked at the endpoint only.
taints(Term, Tag) :- core_tag(Term, Tag).
taints(Term, Tag) :- tagged(Term, Tag).
taints(Term, Tag) :- implies(Premise, Term), taints(Premise, Tag).

%% @mirrors Dcare.Kernel.Guarded.NoKnowerSynthesis at dcare/lean/Dcare/Kernel/Guarded.lean:132
%% NO SYNTHESIS: no binder may DEMAND knower supply -- nothing may fabricate the
%% resource it needs. The mirror: there is no clause that produces a `derived`
%% tag for a term the taint closure reaches, so a tag cannot be laundered by a
%% rewrite. Taint is monotone in the derivation graph and nothing removes it.

%% ---------------------------------------------------------------------------
%% 6. The guard closure -- the query the CEN actually asks.
%%
%% @mirrors Dcare.Kernel.Guarded.no_vanishing_armed at dcare/lean/Dcare/Kernel/Guarded.lean:142
%% `no_vanishing_armed` is the ArmedSetup's verdict: under BOTH bans the
%% restricted derivation is impossible. `blocked/2` is that verdict as a
%% predicate -- a term is blocked at a destination when the taint closure puts a
%% restricted tag on it and the deny table has the pair. `guard_reach/2` is the
%% same statement under negation-as-failure, which is why the goldens include
%% cases that MUST FAIL: a `fail` here is the guard closing, not the query being
%% broken.
%% ---------------------------------------------------------------------------

blocked(Term, Dest) :- destination(Dest), taints(Term, Tag), restricted(Tag),
                       denied(Tag, Dest).

guard_reach(Term, Dest) :- destination(Dest), \+ blocked(Term, Dest).

%% @mirrors Dcare.Kernel.Guarded.archive at dcare/lean/Dcare/Kernel/Guarded.lean:188
%% THE ARCHIVE IS LEGAL: reception without reduction -- the spent token is
%% RECORDED, not discarded. The mirror is the asymmetry `guard_reach` keeps: a
%% restricted term is still permitted to non-sink destinations (render, mem,
%% dmn, ode, ...), because holding it is not reducing it. A guard that blocked
%% reception too would be the discard ban applied to the wrong side, and the
%% system could never look at its own weights-adjacent content at all.

%% @mirrors Dcare.Kernel.Guarded.unit_at_nil_noweak at dcare/lean/Dcare/Kernel/Guarded.lean:194
%% NON-VACUITY: the closed `unit` is legal, and the empty context carries no
%% content to discard. The mirror is the `destination/1` requirement in
%% `guard_reach/2`: an UNKNOWN destination is not admitted by default. The
%% closure is total over the core's own vocabulary and silent outside it, so
%% "no route" is a fact about a name the core knows, not a fail-open.
