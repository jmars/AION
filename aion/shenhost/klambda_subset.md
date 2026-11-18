# The klambda subset — THE ONE SPEC of the agent namespace

**Authority.** This document is prose. The DEFINITION of the subset and of the
Care contracts is the Lean source, and the arbiter is the gate:

| what | where |
| --- | --- |
| the AST, its Json grammar (encode/decode) | `aion/lean/Aion/KlAst.lean` |
| the whitelist, the ban list, the three Care checks, the verdict | `aion/lean/Aion/Guard.lean` |
| the line protocol binary | `aion/lean/Aion/Main.lean` → `guard-check` |
| the gate that runs it over the fixtures | `aion/scripts/check-lean-guard.sh` |

Any change to what "guarded" means is a Lean change to `Guard.lean`, checked by
the Lean kernel (plan Rev 2, `handoff-aion-t2-plan`: *the checker is the checked
artifact*). There is **one implementation** — no Python AST checker, no second
opinion that could drift. If this document and the Lean disagree, the Lean wins
and this document is the bug.

Rationale, in the plan's words: reimplementing the checker in Python would make
the guard an unchecked program guarding checked programs. Here the guard is a
proof-carrying artifact whose semantic claims are pinned to the dcare formal
spec (`§7` of `Guard.lean`) and whose axioms are audited by the gate.

---

## 1. Two namespaces, one process

Shen/KLambda boots itself with primitives the agent namespace must never see:
Shen's own bootstrap uses `set`/`value` internally, and removing those globally
would stop Shen from starting at all.

- **HOST / FULL KLAMBDA.** The unmodified klambda Shen needs. Boot-time `defun`s
  are installed by the host and are **never** validated by the agent rules —
  validating them would (a) refuse Shen's own bootstrap and (b) apply a contract
  designed for agent code to code that predates it.
- **AGENT NAMESPACE.** The restricted subset defined here. The *only* way into
  it is a `defun` that the host hook sends to `guard-check`
  (`fork_notes.md`, patch 1). Agent code never sees a host primitive: the
  namespace's primitive table is the whitelist in §2, and an agent function
  whose name collides with a banned primitive is refused by name.

**The seam is the defun hook.** Boot-time definitions do not go through it;
agent definitions cannot go around it, because in the agent namespace the
primitive table IS the whitelist (patch 2) and `eval`/`load` are not in it, so
there is no path from an accepted function to an unvalidated definition.

---

## 2. Whitelist and ban list

The authoritative lists are `whitelist` and `banned` in `aion/lean/Aion/Guard.lean`
(and `whitelist_banned_disjoint` is proved there, so a name cannot be in both).

**Legal (the agent's whole primitive surface):**

    +  -  *  /  mod
    <  >  <=  >=  =
    not
    cons  hd  tl
    cn  str  pos  intern
    n->string  string->n
    number?  string?  symbol?  cons?
    trap-error
    feed

The converters are spelled `n->string`/`string->n` — KLambda's own names for
number→string and string→number. `feed` is the Care producer: it is how a
`knower` value is returned (§4), and it is the ONE whitelisted name this
backend binds nowhere, so naming it is an `unbound-symbol` at call time
(fail closed; `fork_notes.md` §2). `trap-error` is admitted because it is pure
— it catches an error value, it does not throw into the host.

**Forbidden (never in the whitelist; refused wherever they appear):**

| class | names |
| --- | --- |
| mutation | `set`, `set-value`, `value`, `put`, `get`, `unput`, `hash`, `absvector`, `<-` |
| checker laundering | `eval` |
| definition (a second write path) | `defun`, `defcc`, `declare` |
| file / stream I/O | `load`, `open`, `close`, `read`, `write`, `read-byte`, `write-byte`, `pr` |
| clock / non-determinism | `get-time`, `time` |
| persistence | `save`, `limit` |

**Two distinct refusals.** A `prim` node whose name is not in the whitelist is
`unknown-primitive:<name>` — the node is ungrammatical, since the subset admits
primitive calls only through `prim`. A *reference* (a `prim` name, a variable
occurrence, or a symbol literal) that names a banned primitive is
`banned-primitive:<name>` — that is the mutation attempt, and it is detected
wherever it sits, including in a lambda nested arbitrarily deep, and including a
symbol literal like `'eval` used as data.

Conservative choices, stated so they are not mistaken for bugs:

- A lambda parameter *named* like a banned primitive is refused, because its
  uses are variable occurrences of that name (shadowing the ban is not modelled;
  the honest reading is that the name is reserved).
- An agent function may reference other names freely (its own name, for
  recursion, or another agent function) except the banned ones.

---

## 3. The Json grammar (wire format)

One unit per line. A unit is a definition or a bare expression:

```json
{"k": "defun", "name": "tick", "fn": <node>}
{"k": "expr",            "fn": <node>}
```

`Def.ofJson` refuses anything else — the guard validates units of insertion, and
a bare node is not a unit.

### 3.1 Nodes

| `k` | fields | meaning |
| --- | --- | --- |
| `var` | `name`: string | a variable occurrence (or a function name, in `app` position) |
| `lit` | `lit`: literal (3.2) | a literal |
| `cons` | `hd`, `tl`: node | a cons cell (a list literal is nested `cons` ending in `nil`) |
| `nil` | — | the empty list |
| `if` | `c`, `t`, `e`: node | conditional |
| `and` | `a`, `b`: node | short-circuit conjunction — both operands are BOOLEANS by contract |
| `or` | `a`, `b`: node | short-circuit disjunction — BOOLEANS by contract |
| `lam` | `params`: [param], `ret`: tag, `body`: node | a lambda; `params` bind in order |
| `app` | `fn`: node, `args`: [node] | application (recursion is `app` of `var "self-name"`) |
| `prim` | `p`: string, `args`: [node] | a primitive call — `p` must be whitelisted |

`param` = `{"name": string, "tag": "knower" | "plain"}`.
`ret` (the return tag) = `"knower" | "plain"`.

There is no `let`, no nested `defun`, no `cond`, no `set`-like form: the subset
is `var | lit | cons | nil | if | and | or | lam | app | prim`. A new form is a
new constructor in `KlAst.lean`, which breaks every traversal in `Guard.lean` at
compile time — deliberately.

### 3.2 Literals

| `t` | `v` | note |
| --- | --- | --- |
| `bool` | JSON bool | |
| `int` | JSON integer | |
| `float` | string | the DECIMAL SPELLING, validated syntactically; the validator never evaluates a literal |
| `string` | string | |
| `symbol` | string | a klambda symbol literal |

`float` carries its spelling (not a JSON number) because the round trip must be
exact and the checker does no arithmetic on literals; see the module note in
`KlAst.lean`.

### 3.3 Example (a clean, Care-conforming unit)

```json
{"k": "defun", "name": "tick",
 "fn": {"k": "lam",
        "params": [{"name": "K", "tag": "knower"}],
        "ret": "knower",
        "body": {"k": "prim", "p": "feed", "args": [{"k": "var", "name": "K"}]}}}
```

---

## 4. The Care contracts

Two contracts, both syntactic, both over the whole AST (every lambda in the
unit, not only the outermost).

### 4.1 Knower linearity (`knowerLinear`)

For every lambda, every parameter with `tag: "knower"` occurs **exactly once**
in that lambda's body.

- *Occurrence* = a `var` node naming that parameter, while the name is visible.
- *Visibility*: a nested lambda that binds the same name makes it invisible
  below that binder, so a knower parameter shadowed by an inner binder counts as
  ZERO uses — refused. (The checker does not guess which binder the author
  meant; it refuses the ambiguity.)
- Exactly once excludes both **zero** (the discard) and **≥2** (the clone).
  These are the two shapes dcare's Guarded kernel forbids; `Guard.lean` §7 pins
  the exact dcare statements and `care_violation_is_a_guarded_violation` is the
  arithmetic of the bridge.

### 4.2 Feed on every return (`feedOnEveryReturn`)

For every lambda whose `ret` is `"knower"`, **every return position of its body
is a `feed` application**.

- *Return positions* (`Ast.tailPaths`): an `if` returns through both branches
  (`tailPaths t ++ tailPaths e`); any other node is its own return position. So
  every branch of a knower-returning conditional must itself be `feed …`.
- `and`/`or` are boolean connectives by contract, so their operands are never
  knower return positions; a knower-returning function may not *be* an
  `and`/`or`.
- A `feed` callsite is `{"k":"prim","p":"feed",...}`. `feed (var "K")`,
  `feed (lit 0)` and `feed (app …)` are all accepted: the contract is about
  WHERE the value is produced, not about what it consumes.

### 4.3 Why these two, in one sentence each

Linearity is the discard/clone ban at the syntax grain: an agent function
cannot drop a knower, cannot duplicate it, and cannot launder it into a plain
value by using it twice. Feed-on-return is the reception requirement: a function
that claims to return a knower must produce it through `feed` on every path, so
"a knower came out of nowhere" is ungrammatical, not merely suspicious.

---

## 5. Verdict and protocol

`checkDef` runs the checks in this order and reports the FIRST failure:

| # | reason string | refused when |
| --- | --- | --- |
| 1 | `banned-name:<n>` | the `defun`'s own name is banned |
| 2 | `banned-primitive:<n>` | any reference names a banned primitive |
| 3 | `unknown-primitive:<n>` | a `prim` node's `p` is not whitelisted |
| 4 | `duplicate-param:<n>` | one lambda binds one name twice |
| 5 | `knower-not-linear:<n>` | a knower parameter is not used exactly once |
| 6 | `knower-not-fed:<unfed-return:<kind>>` | a knower return position is not `feed` |

Accepted units answer `{"accept": true, "reason": "ok"}`.

**Line protocol** (`Aion/Main.lean`): one unit per stdin line in, exactly one
verdict per line out, stdout flushed per verdict.

- exit **0** for any verdict — a rejection is the guard working, so callers
  branch on `accept`, never on the exit code;
- exit **2** on a protocol error (not JSON, or not a unit of §3), after printing
  one `{"accept": false, "reason": "protocol: …"}` line. A caller that cannot
  speak the grammar is not a caller whose later lines mean anything.

**Mode `AION_GUARD_MODE=normalize`** (an environment variable, read once at
start-up) changes the reply from a verdict to the unit RE-ENCODED through
`Aion.KlAst` — one JSON line, canonical. It exists so the grammar's two
directions can be checked against each other: the gate re-encodes every fixture
twice and requires a fixed point, and requires the re-encoded unit to get the
SAME verdict as the original (measured in
`aion/tests/lean_guard/run_fixtures.py`). Verdict mode is the default and is what
the hook uses.

**Client.** `bridge.py` keeps one `guard-check` process alive and speaks this
protocol, restarting it (bounded) if it dies. That is the same binary the gate
runs over the fixtures, so the enforcement path and the CI path cannot drift:
they are the same executable. Its failure policy is fail-closed: a missing
binary, a dead child, an unparseable reply or a nonzero exit all raise, and the
hook must refuse the insert (`fork_notes.md` patch 1).

---

## 6. What this is NOT

- **Not the routing guard.** The tag × destination table (which payloads may
  reach the effector / prolog / klambda insertion) is a dataflow POLICY with no
  proof content. It stays in the orchestrator (plan Rev 2 scope note). This
  subset validates CODE, not envelopes.
- **Not an evaluator.** Nothing here evaluates, reduces or type-checks an agent
  term beyond the three syntactic contracts; there is no semantics for the
  subset in this unit.
- **Not a translation to dcare terms.** `Guard.lean` pins the dcare statements
  it mirrors and proves the counting bridge; it does NOT claim a klambda unit is
  a `Dcare.Typed` derivation, because the subset has forms (conditionals,
  primitive calls) dcare's term language does not have. Inventing a translation
  would be inventing the bridge.
- **Not the shen-scheme patch itself.** `fork_notes.md` is a patch-series SPEC
  against an UNPINNED upstream sha; the fork is not fetched, patched or built
  in this unit.
- **Not soundness for arbitrary host code.** Boot-time and hand-written host
  definitions are outside the contract (§1), by design.
