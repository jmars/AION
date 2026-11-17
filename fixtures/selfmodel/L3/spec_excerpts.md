# L3 -- excerpts from the specification this system is built to satisfy

These are READ-ONLY excerpts of the Care Calculus development, copied
verbatim at authoring time. The simulator never imports or modifies that
tree; the text below is all this system ever sees of it.

## `lean/Dcare/Kernel/Guarded.lean` lines 98-105 -- the unitarity law the routing guard mirrors

```lean

/-- UNITARITY (no vanishing), restricted: in the Guarded kernel, content
cannot reach `unit`. Fix included, gen/contr/cons/snoc/constants inside;
only the discard is banned. -/
theorem no_vanishing_restricted {t : Term} (h : Typed [Ty.content] t Ty.unit)
    (hN : NoWeakFrag.NoWeak h) : False :=
  no_vanishing_of_zeroWeak h (by
    intro k hk
```

## `lean/Dcare/Kernel/Guarded.lean` lines 108-116 -- the no-cloning law the restricted tag product mirrors

```lean

/-- NO-CLONING, restricted: in the Guarded kernel, one content cannot become
two. The arithmetic: the frame costs `1`, but `content ⊗ content` needs
`m + n` with both `≥ 1`. -/
theorem no_contraction_restricted {t : Term}
    (h : Typed [Ty.content] t (Ty.tensor Ty.content Ty.content))
    (hN : NoWeakFrag.NoWeak h) : False := by
  have hW : ∀ k, k ∈ weakHeads h → ZeroW k := by
    intro k hk
```

## `lean/Dcare/Kernel/Guarded.lean` lines 181-190 -- guard inheritance and the archive: reception without reduction is legal

```lean
theorem guard_inherited (Γ Δ : List Ty) : ¬ AllNonLinear (Γ ++ Ty.content :: Δ) :=
  not_allNonLinear_frame Γ Δ

/-! ## Non-vacuity: what the kernel still admits -/

/-- The ARCHIVE is legal: `[content] ⊢ trace` (reception without
reduction; the spent token is recorded, not discarded). -/
def archive : Typed [Ty.content] (Term.snoc Term.nil (Term.var 0)) Ty.trace :=
  Typed.snoc (Γ := []) (Δ := [Ty.content]) Typed.nil Typed.var rfl

```

## `lean/Dcare/Stream.lean` lines 50-56 -- no coercion from a finite trace to the guarded stream

```lean

/-- T1, syntactic half (PROVEN, barren-world v2): no coercion from finite
traces to the guarded stream exists — `trace` and `stream` are genuinely
different types. -/
theorem no_trace_to_stream (Γ : List Ty) (hΓ : TraceOnly Γ) :
    ∀ t, Typed Γ t Ty.stream → False := fun t h =>
  (sound h (interpCtx_traceonly hΓ)).elim
```

## `lean/Dcare/Syntax.lean` lines 30-40 -- the linear sort: what 'restricted' means in the type system

```lean
duplicated nor discarded. Content is linear; the knower is not (it is the
coalgebraic source of the linear stream, not itself a linear resource).

S2 REVIEW FLAG → AFFIRMED (review, 2026-11-08): `arrow` is linear if
either side is — if the input is a generator, the function must be linear
in it, or it duplicates the generator. -/
def Ty.isLinear : Ty → Bool
  | .content | .trace | .stream => true
  | .later a => a.isLinear
  | .tensor a b => a.isLinear || b.isLinear
  | .arrow a b => a.isLinear || b.isLinear
```
