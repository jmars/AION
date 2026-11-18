import Aion.KlAst
import Dcare.Syntax
import Dcare.Linearity
import Dcare.Kernel.Guarded

/-!
# Aion.Guard — the insertion validator, in Lean, checked by the Lean kernel

THE ONLY WRITE-PATH GUARD FOR AGENT CODE (plan Rev 2,
`handoff-aion-t2-plan`: *the checker is the checked artifact*). There is no
second implementation: `aion/lean` builds `guard-check` from this file, and
the shen-scheme defun hook calls that binary (aion/aion/shenhost/fork_notes.md).
The prose spec of the subset and of the Care contracts is
aion/aion/shenhost/klambda_subset.md; THIS file is what a change to "guarded"
has to survive, because changing it changes a proof obligation below.

## What is checked, and in which order (`Def.checks`, first failure wins)

1. `banned-name`    — the defun's own name is a banned primitive (redefining
                      `set` is a write path in disguise).
2. `banned-primitive` — any reference anywhere in the AST (a `prim` name, a
                      variable, or a symbol literal) names a banned primitive.
3. `unknown-primitive` — a `prim` node whose name is not in the whitelist. The
                      subset admits primitive calls ONLY through `prim`, so an
                      unlisted name there is ungrammatical, not merely illegal.
4. `duplicate-param`  — one lambda binds the same name twice.
5. `knower-not-linear` — a parameter TAGGED `knower` occurs other than exactly
                      once in its body (occurrence counting respects shadowing).
6. `knower-not-fed`   — a lambda whose RETURN is tagged `knower` has a tail
                      position that is not a `feed` application.

Nothing else. The routing guard (tags × destinations) is a dataflow POLICY with
no proof content and lives in the orchestrator (plan Rev 2, scope note).

## The dcare bridge — what the Care contracts mirror, and how honestly

dcare (`/workspace/dcare/lean`, read-only path dependency) is the SPEC this
guard mirrors; §7 below pins the exact statements. The honest shape of the
bridge, stated here so nobody reads more into it than is proved:

* dcare's `Ty.isLinear` makes `content`/`trace`/`stream` linear and `knower`
  NOT linear (`dcare_knower_is_not_linear` below is dcare's own definition, at
  this build's pinned version). So dcare's `single_linear_use` /
  `no_weakening_content` / `no_contraction_content` are about `content`.
* The klambda Care contract is a STRICTER, COMPILER-SIDE discipline on the
  `knower` resource than dcare imposes at the derivation level: exactly-once
  occurrence, checked syntactically. dcare leaves the knower's duplication to
  the coalgebra `gen` and bans knower-DEMANDING binders outright
  (`Dcare.Kernel.Guarded.NoKnowerSynthesis`, pinned below).
* What IS proved here, and is the whole of the claim: the exactly-once rule
  entails BOTH of the shapes dcare's Guarded kernel forbids —
  `care_violation_is_a_guarded_violation` (count 0 = the discard of
  `no_vanishing_restricted`; count ≥ 2 = the clone of
  `no_contraction_restricted`) — and the validator's accept verdict entails
  that rule for every lambda in the unit
  (`knowerLinear_param_used_once`, `knower_conserved`, `checkDef_accept_iff`).
  The composition of the two is the bridge: a unit this checker ACCEPTS has no
  knower occurrence at either forbidden shape.
* What is NOT claimed: that a klambda unit is a dcare `Typed` derivation. No
  translation from the klambda AST into `Dcare.Term` is defined here, because
  the subset has forms dcare's term language does not (conditionals, primitive
  calls) and inventing a translation would be inventing the bridge.

Axioms: `#print axioms` over every theorem below is part of the gate
(aion/scripts/check-lean-guard.sh); no `sorry`, no `native_decide`.
-/

open Lean

namespace Aion

/-! ## §1 The whitelist and the ban list, AS DATA

Changing what an agent may call is a change to these two lists, i.e. a Lean
change. `whitelist_banned_disjoint` is checked by the kernel, so a name cannot
be added to the ban list and left in the whitelist by accident. -/

/-- Every primitive an agent-namespace function may call. `feed` is the Care
producer (see the feed-on-return contract); `trap-error` is the only error
form the subset admits, because it is pure (it does not throw into the host).
The two converters are spelled `n->string`/`string->n` — upstream KLambda's own
names, which the backend compiles inline (the names `number->string`/
`string->number` are Chez's, not KL's, and name nothing here). -/
def whitelist : List String :=
  [ "+", "-", "*", "/", "mod",
    "<", ">", "<=", ">=", "=",
    "not", "cons", "hd", "tl",
    "cn", "str", "pos", "intern",
    "n->string", "string->n",
    "number?", "string?", "symbol?", "cons?",
    "trap-error", "feed" ]

/-- Never callable from the agent namespace. `set`/`set-value`/`value`/`put`/
`get`/`unput`/`hash`/`absvector`/`<-` are the mutation surface; `eval` is the
checker-laundering surface; `load`/`open`/`close`/`read`/`write`/`pr` the I/O
surface; `get-time` the clock (a non-determinism source); `defun`/`defcc`/
`declare` nested definitions (a second write path). -/
def banned : List String :=
  [ "set", "set-value", "value", "eval", "load",
    "open", "close", "read", "write", "read-byte", "write-byte", "pr",
    "get-time", "time", "defun", "defcc", "declare",
    "put", "get", "unput", "hash", "absvector", "<-",
    "save", "limit" ]

def isWhitelisted (p : String) : Bool := whitelist.contains p

def isBanned (p : String) : Bool := banned.contains p

/-- The two lists are disjoint: no name is both allowed and forbidden. -/
theorem whitelist_banned_disjoint : whitelist.all (fun p => !isBanned p) = true := by
  decide

/-- `feed` is in the whitelist — the feed-on-return contract would be
unsatisfiable otherwise. -/
theorem feed_whitelisted : isWhitelisted "feed" = true := by decide

/-! ## §2 Traversals over the AST

Every traversal is structural recursion, so a new AST constructor is a
compile error here — that is the point of the deep embedding. -/

namespace Ast

/-- Every name REFERENCED by the term: variable occurrences, symbol literals,
and `prim` names. Lambda parameters are binders and are not references. -/
def refs : Ast → List String
  | .var n => [n]
  | .lit (.sym s) => [s]
  | .lit _ => []
  | .cons h t => refs h ++ refs t
  | .nil => []
  | .iff c t e => refs c ++ refs t ++ refs e
  | .and a b => refs a ++ refs b
  | .or a b => refs a ++ refs b
  | .lam _ _ b => refs b
  | .app f args => refs f ++ (args.map refs).flatten
  | .prim p args => p :: (args.map refs).flatten

/-- The names of the `prim` nodes only (the whitelist's surface). -/
def prims : Ast → List String
  | .var _ => []
  | .lit _ => []
  | .cons h t => prims h ++ prims t
  | .nil => []
  | .iff c t e => prims c ++ prims t ++ prims e
  | .and a b => prims a ++ prims b
  | .or a b => prims a ++ prims b
  | .lam _ _ b => prims b
  | .app f args => prims f ++ (args.map prims).flatten
  | .prim p args => p :: (args.map prims).flatten

/-- How many times `name` occurs in the term, given whether `name` is VISIBLE
at this point. A nested lambda that rebinds `name` makes it invisible below
that binder, so a knower parameter shadowed by an inner lambda counts as ZERO
uses in the outer scope — the checker refuses that shape rather than guessing
which binder the author meant. -/
def occurs (name : String) (visible : Bool) : Ast → Nat
  | .var n => if visible && n == name then 1 else 0
  | .lit _ => 0
  | .cons h t => occurs name visible h + occurs name visible t
  | .nil => 0
  | .iff c t e => occurs name visible c + occurs name visible t + occurs name visible e
  | .and a b => occurs name visible a + occurs name visible b
  | .or a b => occurs name visible a + occurs name visible b
  | .lam ps _ b => occurs name (visible && !ps.any (fun p => p.name == name)) b
  | .app f args => occurs name visible f + (args.map (occurs name visible)).sum
  | .prim _ args => (args.map (occurs name visible)).sum

/-- Every lambda in the term, outermost first, with its parameter list, return
tag and body. -/
def lams : Ast → List (List Param × Tag × Ast)
  | .var _ => []
  | .lit _ => []
  | .cons h t => lams h ++ lams t
  | .nil => []
  | .iff c t e => lams c ++ lams t ++ lams e
  | .and a b => lams a ++ lams b
  | .or a b => lams a ++ lams b
  | .lam ps r b => (ps, r, b) :: lams b
  | .app f args => lams f ++ (args.map lams).flatten
  | .prim _ args => (args.map lams).flatten

/-- The RETURN POSITIONS of a term: where its value comes from. An `if`
returns through either branch; `and`/`or` are boolean by contract and return
themselves (so neither operand can be a knower return position); everything
else is its own return. -/
def tailPaths : Ast → List Ast
  | .iff _ t e => tailPaths t ++ tailPaths e
  | a => [a]

/-- Is this node a `feed` application (the Care production of a knower)? -/
def isFeed : Ast → Bool
  | .prim "feed" _ => true
  | _ => false

/-- The first parameter, in binding order, that violates knower linearity. -/
def paramFails (b : Ast) : List Param → Option String
  | [] => none
  | p :: rest =>
      match p.tag with
      | .plain => paramFails b rest
      | .knower => if b.occurs p.name true ≠ 1 then some p.name else paramFails b rest

def lamLinearFails (l : List Param × Tag × Ast) : Option String := paramFails l.2.2 l.1

/-- LINEARITY: every `knower` parameter occurs exactly once in its body. -/
def knowerLinear (a : Ast) : Option String := (a.lams.map lamLinearFails).findSome? id

/-- The first unfed return position of a list of tail positions. -/
def firstUnfed : List Ast → Option String
  | [] => none
  | x :: xs => if isFeed x then firstUnfed xs else some s!"unfed-return:{x.kind}"

def lamFeedFails (l : List Param × Tag × Ast) : Option String :=
  match l.2.1 with
  | .plain => none
  | .knower => firstUnfed l.2.2.tailPaths

/-- FEED ON EVERY RETURN: a `knower`-returning lambda produces its result
through `feed` on every return path. -/
def feedOnEveryReturn (a : Ast) : Option String := (a.lams.map lamFeedFails).findSome? id

def paramNames (ps : List Param) : List String := ps.map (fun p => p.name)

def firstDupAux : List String → List String → Option String
  | _, [] => none
  | seen, x :: xs => if seen.contains x then some x else firstDupAux (x :: seen) xs

def lamDupFails (l : List Param × Tag × Ast) : Option String := firstDupAux [] (paramNames l.1)

/-- No lambda binds one name twice. -/
def dupParam (a : Ast) : Option String := (a.lams.map lamDupFails).findSome? id

end Ast

/-! ## §3 The per-unit checks and the verdict -/

/-- The defun's own name, if banned. -/
def bannedName (d : Def) : Option String := if isBanned d.name then some d.name else none

/-- The first reference anywhere in the unit that names a banned primitive. -/
def bannedRef (a : Ast) : Option String := a.refs.find? isBanned

/-- The first `prim` node whose name is not whitelisted. -/
def illegalPrim (a : Ast) : Option String := a.prims.find? (fun p => !isWhitelisted p)

/-- The checks, in order; the first `some` is the rejection reason, carrying
its class so the caller (and the confusion matrix in the gate) can tell a
mutation rejection from a Care-contract rejection. -/
def Def.checks (d : Def) : List (Option String) :=
  [ (bannedName d).map (fun n => s!"banned-name:{n}"),
    (bannedRef d.fn).map (fun n => s!"banned-primitive:{n}"),
    (illegalPrim d.fn).map (fun p => s!"unknown-primitive:{p}"),
    (Ast.dupParam d.fn).map (fun n => s!"duplicate-param:{n}"),
    (Ast.knowerLinear d.fn).map (fun n => s!"knower-not-linear:{n}"),
    (Ast.feedOnEveryReturn d.fn).map (fun r => s!"knower-not-fed:{r}") ]

inductive Verdict where
  | accept
  | reject (reason : String)
  deriving DecidableEq, Repr

/-- THE CHECKER: `accept` iff every check returned `none`. -/
def checkDef (d : Def) : Verdict :=
  match d.checks.findSome? id with
  | some r => .reject r
  | none => .accept

/-! ## §4 The checker's specification, proved

`checkDef_accept_iff` is the whole behavioural contract: acceptance means all
six checks passed. The corollaries are what the bridge composes with. -/

theorem checkDef_accept_iff (d : Def) :
    checkDef d = .accept ↔ ∀ o ∈ d.checks, o = none := by
  unfold checkDef
  cases h : d.checks.findSome? id with
  | none => simpa using (List.findSome?_eq_none_iff (l := d.checks) (p := id)).mp h
  | some r =>
      constructor
      · intro hc; exact absurd hc (by simp)
      · intro hall
        obtain ⟨x, hx, hval⟩ := List.exists_of_findSome?_eq_some h
        exact absurd (hall x hx) (by simp at hval; simp [hval])

/-- The one-line consequence of acceptance used by every corollary below. -/
theorem check_passed {d : Def} (h : checkDef d = .accept) {o : Option String}
    (hmem : o ∈ d.checks) : o = none :=
  (checkDef_accept_iff d).mp h o hmem

theorem accept_implies_knowerLinear (d : Def) (h : checkDef d = .accept) :
    Ast.knowerLinear d.fn = none := by
  have hm : (Ast.knowerLinear d.fn).map (fun n => s!"knower-not-linear:{n}") ∈ d.checks := by
    simp [Def.checks]
  exact Option.map_eq_none_iff.mp (check_passed h hm)

theorem accept_implies_feedOnEveryReturn (d : Def) (h : checkDef d = .accept) :
    Ast.feedOnEveryReturn d.fn = none := by
  have hm : (Ast.feedOnEveryReturn d.fn).map (fun r => s!"knower-not-fed:{r}") ∈ d.checks := by
    simp [Def.checks]
  exact Option.map_eq_none_iff.mp (check_passed h hm)

theorem accept_implies_noBannedRef (d : Def) (h : checkDef d = .accept) :
    bannedRef d.fn = none := by
  have hm : (bannedRef d.fn).map (fun n => s!"banned-primitive:{n}") ∈ d.checks := by
    simp [Def.checks]
  exact Option.map_eq_none_iff.mp (check_passed h hm)

theorem accept_implies_noIllegalPrim (d : Def) (h : checkDef d = .accept) :
    illegalPrim d.fn = none := by
  have hm : (illegalPrim d.fn).map (fun p => s!"unknown-primitive:{p}") ∈ d.checks := by
    simp [Def.checks]
  exact Option.map_eq_none_iff.mp (check_passed h hm)

theorem accept_implies_noDupParam (d : Def) (h : checkDef d = .accept) :
    Ast.dupParam d.fn = none := by
  have hm : (Ast.dupParam d.fn).map (fun n => s!"duplicate-param:{n}") ∈ d.checks := by
    simp [Def.checks]
  exact Option.map_eq_none_iff.mp (check_passed h hm)

theorem accept_implies_nameNotBanned (d : Def) (h : checkDef d = .accept) :
    isBanned d.name = false := by
  by_cases hb : isBanned d.name
  · have hm : (bannedName d).map (fun n => s!"banned-name:{n}") ∈ d.checks := by
      simp [Def.checks]
    have hnone : bannedName d = none := Option.map_eq_none_iff.mp (check_passed h hm)
    unfold bannedName at hnone
    rw [if_pos hb] at hnone
    exact absurd hnone (by simp)
  · simpa using hb

/-! ## §5 The whitelist/ban-list checks, unpacked into `∀` facts

These are the lemmas a future change to `refs`/`prims` has to keep true. -/

theorem bannedRef_none_refs (a : Ast) (h : bannedRef a = none) :
    ∀ r ∈ a.refs, isBanned r = false := by
  intro r hr
  have := (List.find?_eq_none).mp h r hr
  simpa using this

theorem illegalPrim_none (a : Ast) (h : illegalPrim a = none) :
    ∀ p ∈ a.prims, isWhitelisted p = true := by
  intro p hp
  have := (List.find?_eq_none).mp h p hp
  simpa using this

/-! ## §6 The Care contracts, unpacked — and the two laws they discharge -/

/-- What "exactly once" means as an obligation: neither zero (the discard) nor
two-or-more (the clone). This is the counting grain of dcare's two kernel laws
(see §7). -/
def CareObligation (n : Nat) : Prop := n ≠ 0 ∧ ¬ 2 ≤ n

theorem careObligation_of_one {n : Nat} (h : n = 1) : CareObligation n := by
  subst h
  exact ⟨by omega, by omega⟩

/-- THE ARITHMETIC OF THE BRIDGE: a count that is not exactly one is either
the discard (`n = 0`, the shape `Dcare.Kernel.Guarded.no_vanishing_restricted`
forbids) or a clone (`2 ≤ n`, the shape
`Dcare.Kernel.Guarded.no_contraction_restricted` forbids). There is no third
way for a natural number, which is why "exactly once" excludes both dcare
shapes at this grain. -/
theorem care_violation_is_a_guarded_violation {n : Nat} (h : n ≠ 1) : n = 0 ∨ 2 ≤ n := by
  omega

/-- An accepted unit has no zero-use and no duplicated use of any knower
parameter — the two shapes dcare's Guarded kernel forbids. -/
theorem occurs_one_ne_zero {name : String} {visible : Bool} {a : Ast}
    (h : a.occurs name visible = 1) : a.occurs name visible ≠ 0 := by omega

theorem occurs_one_not_cloned {name : String} {visible : Bool} {a : Ast}
    (h : a.occurs name visible = 1) : ¬ 2 ≤ a.occurs name visible := by omega

/-- Unpacking of `paramFails = none`: every knower parameter is used once. -/
theorem paramFails_none (b : Ast) : ∀ ps : List Param, b.paramFails ps = none ↔
    ∀ p ∈ ps, p.tag = .knower → b.occurs p.name true = 1 := by
  intro ps
  induction ps with
  | nil => simp [Ast.paramFails]
  | cons p rest ih =>
    cases ht : p.tag with
    | plain =>
        simp only [Ast.paramFails, ht]
        constructor
        · intro h q hq
          rcases List.mem_cons.mp hq with rfl | hq'
          · intro hk; rw [ht] at hk; exact absurd hk (by simp)
          · exact (ih.mp h) q hq'
        · intro h; exact ih.mpr (fun q hq hk => h q (List.mem_cons_of_mem _ hq) hk)
    | knower =>
        simp only [Ast.paramFails, ht]
        by_cases hc : b.occurs p.name true ≠ 1
        · simp only [if_pos hc]
          constructor
          · intro h; exact absurd h (by simp)
          · intro h; exact absurd (h p (List.mem_cons_self) ht) hc
        · simp only [if_neg hc]
          constructor
          · intro h q hq
            rcases List.mem_cons.mp hq with rfl | hq'
            · intro _; simpa using hc
            · exact (ih.mp h) q hq'
          · intro h; exact ih.mpr (fun q hq hk => h q (List.mem_cons_of_mem _ hq) hk)

/-- LINEARITY, unpacked: in an accepted unit, every `knower` parameter of every
lambda is used exactly once in that lambda's body. -/
theorem knowerLinear_param_used_once (a : Ast) (h : Ast.knowerLinear a = none)
    (ps : List Param) (r : Tag) (b : Ast) (hl : (ps, r, b) ∈ a.lams)
    (p : Param) (hp : p ∈ ps) (hk : p.tag = .knower) :
    b.occurs p.name true = 1 := by
  have h1 : ∀ o ∈ a.lams.map Ast.lamLinearFails, o = none :=
    (List.findSome?_eq_none_iff (p := id)).mp h
  have h2 : Ast.lamLinearFails (ps, r, b) = none :=
    h1 _ (List.mem_map_of_mem hl)
  exact (paramFails_none b ps).mp h2 p hp hk

/-- LINEARITY, as the conservation statement the Care contract means: an
accepted knower parameter is neither discarded nor cloned. -/
theorem knower_conserved (a : Ast) (h : Ast.knowerLinear a = none)
    (ps : List Param) (r : Tag) (b : Ast) (hl : (ps, r, b) ∈ a.lams)
    (p : Param) (hp : p ∈ ps) (hk : p.tag = .knower) :
    CareObligation (b.occurs p.name true) :=
  careObligation_of_one (knowerLinear_param_used_once a h ps r b hl p hp hk)

/-- Unpacking of `firstUnfed = none`: every tail position is a `feed`. -/
theorem firstUnfed_none : ∀ xs : List Ast, Ast.firstUnfed xs = none ↔
    ∀ x ∈ xs, Ast.isFeed x = true := by
  intro xs
  induction xs with
  | nil => simp [Ast.firstUnfed]
  | cons x rest ih =>
    cases hf : Ast.isFeed x with
    | true =>
        simp only [Ast.firstUnfed, hf]
        constructor
        · intro h y hy
          rcases List.mem_cons.mp hy with rfl | hy'
          · exact hf
          · exact (ih.mp h) y hy'
        · intro h; exact ih.mpr (fun y hy => h y (List.mem_cons_of_mem _ hy))
    | false =>
        simp only [Ast.firstUnfed, hf, Bool.false_eq_true, if_false]
        constructor
        · intro h; exact absurd h (by simp)
        · intro h; exact absurd (h x (List.mem_cons_self)) (by simp [hf])

/-- FEED ON EVERY RETURN, unpacked: in an accepted unit, a knower-returning
lambda returns a `feed` on every return path — no unfed knower leaves the
function. -/
theorem feedOnEveryReturn_path_fed (a : Ast) (h : Ast.feedOnEveryReturn a = none)
    (ps : List Param) (r : Tag) (b : Ast) (hl : (ps, r, b) ∈ a.lams) (hr : r = .knower)
    (x : Ast) (hx : x ∈ b.tailPaths) : Ast.isFeed x = true := by
  have h1 : ∀ o ∈ a.lams.map Ast.lamFeedFails, o = none :=
    (List.findSome?_eq_none_iff (p := id)).mp h
  have h2 : Ast.lamFeedFails (ps, r, b) = none :=
    h1 _ (List.mem_map_of_mem hl)
  simp only [Ast.lamFeedFails, hr] at h2
  exact (firstUnfed_none b.tailPaths).mp h2 x hx

/-! ## §7 The dcare bridge — the exact statements this guard is pinned to

Each `bridge_*` below is dcare's own theorem or definition, re-exported under a
name this project controls: if dcare renames, weakens or deletes one, THIS
module stops compiling, which is the whole point of a path dependency on the
spec instead of a copy of a comment. Read-only dependency;
`/workspace/dcare/lean` is not modified.

The reading (documented, not proved — see the module note): the klambda Care
contracts are the term-grain, compiler-side instance of what the Guarded
kernel carries at the derivation grain. -/

/-- dcare's linearity sort, at this pinned version: the `knower` is NOT linear
(it is the coalgebraic source of the linear stream), so the exactly-once
discipline on a knower parameter is a STRICTER klambda-side rule, not a
consequence of dcare's linearity theorems. Restated from `Dcare.Ty.isLinear`
(Syntax.lean) so a change to that definition breaks this build. -/
theorem dcare_knower_is_not_linear : Dcare.Ty.isLinear Dcare.Ty.knower = false := rfl

/-- dcare's counting lemma (`Dcare/Count.lean`), restated with its exact
signature: every LINEAR hypothesis of a derivation is spent exactly once. The
klambda occurrence count is this obligation at the syntax grain. -/
theorem bridge_single_linear_use :
    ∀ {Γ : List Dcare.Ty} {t : Dcare.Term} {τ : Dcare.Ty} (h : Dcare.Typed Γ t τ)
      (i : Nat) (a : Dcare.Ty), Γ[i]? = some a → a.isLinear = true → Dcare.uses h i = 1 :=
  @Dcare.single_linear_use

/-- dcare's discard law at `content` (`Dcare/Linearity.lean`). -/
theorem bridge_no_weakening_content {t : Dcare.Term} {τ : Dcare.Ty}
    (h : Dcare.Typed [Dcare.Ty.content] t τ) : Dcare.uses h 0 = 1 :=
  @Dcare.no_weakening_content t τ h

/-- dcare's no-cloning law at `content` (`Dcare/Linearity.lean`). -/
theorem bridge_no_contraction_content (t : Dcare.Term) :
    Dcare.Typed [Dcare.Ty.content] t
      (Dcare.Ty.tensor Dcare.Ty.content Dcare.Ty.content) → False :=
  @Dcare.no_contraction_content t

/-- The Guarded kernel's discard ban (`Dcare/Kernel/Guarded.lean`) — the shape
`CareObligation`'s first conjunct excludes. -/
theorem bridge_no_vanishing_restricted {t : Dcare.Term}
    (h : Dcare.Typed [Dcare.Ty.content] t Dcare.Ty.unit)
    (hN : Dcare.NoWeakFrag.NoWeak h) : False :=
  @Dcare.Kernel.Guarded.no_vanishing_restricted t h hN

/-- The Guarded kernel's no-cloning law — the shape `CareObligation`'s second
conjunct excludes. -/
theorem bridge_no_contraction_restricted {t : Dcare.Term}
    (h : Dcare.Typed [Dcare.Ty.content] t
          (Dcare.Ty.tensor Dcare.Ty.content Dcare.Ty.content))
    (hN : Dcare.NoWeakFrag.NoWeak h) : False :=
  @Dcare.Kernel.Guarded.no_contraction_restricted t h hN

/-- What dcare's ArmedSetup IS, pinned by its own name: the discard ban
(`NoWeakFrag.NoWeak`) plus the ban on knower-demanding binders
(`NoKnowerSynthesis`). The unpacking is by `rfl`-depth definitional reasoning
today; if either name is renamed or the definition is reshaped, this breaks. -/
theorem bridge_armedSetup_shape {Γ : List Dcare.Ty} {t : Dcare.Term} {τ : Dcare.Ty}
    (h : Dcare.Typed Γ t τ) (hA : Dcare.Kernel.Guarded.ArmedSetup h) :
    Dcare.NoWeakFrag.NoWeak h ∧ Dcare.Kernel.Guarded.NoKnowerSynthesis h :=
  hA

end Aion
