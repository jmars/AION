import Lean.Data.Json

open Lean

/-!
# Aion.KlAst — the klambda SUBSET, deep-embedded, with its Json wire format

THE ONE AST OF THE AGENT NAMESPACE. `klambda_subset.md` (aion/aion/shenhost/)
is the prose spec of this grammar; this file is its kernel-checked twin, and
`Aion/Guard.lean` is the checker over it. Rev 2 of the plan
(`handoff-aion-t2-plan` memory node) rules: the insertion validator is a
Lean-compiled binary and nothing else, so THIS inductive type is what changes
when the subset changes, and the Lean kernel is what checks the change.

Wire format: one JSON object per line, `{"k": <kind>, ...}`; the full grammar
(row by row) is in `klambda_subset.md` §3. Encoded by `toJson`, decoded by
`ofJson`; the two are exact inverses on well-formed input (the gate in
aion/scripts/check-lean-guard.sh runs the binary over fixtures written in this
grammar, so a decoder drift is a red gate).

Float literals are carried as their DECIMAL SPELLING (`Lit.float`), not as a
`Float`: the validator never computes on a literal — it checks contract shape —
so the exact written form is what must survive the round trip, and Lean core
4.35 ships no `String → Float` parser to round-trip with. `JsonNumber` would
also work but has no `Repr`, and `Repr` on the AST is worth more here
(debugging a rejection) than numeric identity.
-/

namespace Aion

/-! ## §1 Tags, parameters, literals -/

/-- The Care tag on a parameter or a return position. `knower` is the linear
resource the contracts below are about (`Dcare.Ty.knower` in the dcare spec);
`plain` is everything else. -/
inductive Tag where
  | knower
  | plain
  deriving DecidableEq, Repr

def Tag.toJson : Tag → Json
  | .knower => Json.str "knower"
  | .plain => Json.str "plain"

def Tag.ofJson : Json → Except String Tag
  | .str "knower" => return .knower
  | .str "plain" => return .plain
  | j => throw s!"tag: expected \"knower\" or \"plain\", got {j.compress}"

/-- A named parameter with its Care tag. -/
structure Param where
  name : String
  tag : Tag
  deriving DecidableEq, Repr

def Param.toJson (p : Param) : Json :=
  Json.mkObj [("name", Json.str p.name), ("tag", p.tag.toJson)]

def Param.ofJson (j : Json) : Except String Param := do
  let name ← (← j.getObjVal? "name").getStr?
  let tag ← Tag.ofJson (← j.getObjVal? "tag")
  return { name := name, tag := tag }

/-- Literals of the subset. `sym` is a klambda symbol literal (`'foo`);
`str` a string; `float` the decimal spelling (see the module note). -/
inductive Lit where
  | bool (b : Bool)
  | int (n : Int)
  | float (spelling : String)
  | str (s : String)
  | sym (s : String)
  deriving Repr

def Lit.toJson : Lit → Json
  | .bool b => Json.mkObj [("t", Json.str "bool"), ("v", Json.bool b)]
  | .int n => Json.mkObj [("t", Json.str "int"), ("v", Json.num (JsonNumber.fromInt n))]
  | .float s => Json.mkObj [("t", Json.str "float"), ("v", Json.str s)]
  | .str s => Json.mkObj [("t", Json.str "string"), ("v", Json.str s)]
  | .sym s => Json.mkObj [("t", Json.str "symbol"), ("v", Json.str s)]

/-- The literal type tag as the wire format spells it. -/
def Lit.typeTag : Lit → String
  | .bool _ => "bool"
  | .int _ => "int"
  | .float _ => "float"
  | .str _ => "string"
  | .sym _ => "symbol"

/-- A decimal spelling is acceptable when every character is a digit, a sign,
a dot, or an exponent marker, and at least one digit is present. Deliberately
syntactic: the validator does not evaluate literals. -/
def isDecimalSpelling (s : String) : Bool :=
  !s.isEmpty && s.toList.all (fun c => c.isDigit || c == '-' || c == '+' || c == '.' || c == 'e' || c == 'E')
    && s.toList.any (fun c => c.isDigit)

def Lit.ofJson (j : Json) : Except String Lit := do
  let t ← (← j.getObjVal? "t").getStr?
  let v ← j.getObjVal? "v"
  match t with
  | "bool" => return .bool (← v.getBool?)
  | "int" => return .int (← v.getInt?)
  | "float" =>
      let s ← v.getStr?
      if isDecimalSpelling s then return .float s
      else throw s!"literal: bad decimal spelling {s}"
  | "string" => return .str (← v.getStr?)
  | "symbol" => return .sym (← v.getStr?)
  | t => throw s!"literal: unknown type tag {t}"

/-! ## §2 The AST -/

/-- The klambda SUBSET, deep-embedded. There is no `let`, no `defun` nested in
an expression, no `set`/`value`/`eval`/`load`, and no primitive call except the
ones named by a `prim` node — which `Aion/Guard.lean` admits only from its
whitelist. Recursion is not a node: an agent function recurses by applying its
own name (`app (.var "f") …`), and the name is checked against the banned list.

`iff`/`and`/`or` are the three boolean/conditional forms; `and`/`or`
short-circuit and are BOOLEAN by contract (so neither operand of one can be a
knower return position — see `Ast.tailPaths` in Guard.lean). -/
inductive Ast where
  | var (name : String)
  | lit (l : Lit)
  | cons (hd tl : Ast)
  | nil
  | iff (c t e : Ast)
  | and (a b : Ast)
  | or (a b : Ast)
  | lam (params : List Param) (ret : Tag) (body : Ast)
  | app (fn : Ast) (args : List Ast)
  | prim (p : String) (args : List Ast)
  deriving Repr

/-- The wire-format kind string of a node (used in rejection reasons). -/
def Ast.kind : Ast → String
  | .var _ => "var"
  | .lit _ => "lit"
  | .cons _ _ => "cons"
  | .nil => "nil"
  | .iff _ _ _ => "if"
  | .and _ _ => "and"
  | .or _ _ => "or"
  | .lam _ _ _ => "lam"
  | .app _ _ => "app"
  | .prim _ _ => "prim"

mutual
  def Ast.toJson : Ast → Json
    | .var n => Json.mkObj [("k", Json.str "var"), ("name", Json.str n)]
    | .lit l => Json.mkObj [("k", Json.str "lit"), ("lit", l.toJson)]
    | .cons h t => Json.mkObj [("k", Json.str "cons"), ("hd", h.toJson), ("tl", t.toJson)]
    | .nil => Json.mkObj [("k", Json.str "nil")]
    | .iff c t e =>
        Json.mkObj [("k", Json.str "if"), ("c", c.toJson), ("t", t.toJson), ("e", e.toJson)]
    | .and a b => Json.mkObj [("k", Json.str "and"), ("a", a.toJson), ("b", b.toJson)]
    | .or a b => Json.mkObj [("k", Json.str "or"), ("a", a.toJson), ("b", b.toJson)]
    | .lam ps r b =>
        Json.mkObj [("k", Json.str "lam"),
                    ("params", Json.arr (ps.toArray.map Param.toJson)),
                    ("ret", r.toJson),
                    ("body", b.toJson)]
    | .app f args =>
        Json.mkObj [("k", Json.str "app"), ("fn", f.toJson),
                    ("args", Json.arr (Ast.listToJson args).toArray)]
    | .prim p args =>
        Json.mkObj [("k", Json.str "prim"), ("p", Json.str p),
                    ("args", Json.arr (Ast.listToJson args).toArray)]

  def Ast.listToJson : List Ast → List Json
    | [] => []
    | a :: as => Ast.toJson a :: Ast.listToJson as
end

/-- Decode a Json array of nodes with a decoder passed in (so that `Ast.ofJson`
can decode its own children without a mutual block). -/
def decodeNodeList (f : Json → Except String Ast) (j : Json) : Except String (List Ast) := do
  let arr ← j.getArr?
  arr.toList.mapM f

def decodeParamList (j : Json) : Except String (List Param) := do
  let arr ← j.getArr?
  arr.toList.mapM Param.ofJson

/-- Decode one node. `partial` because the recursion is over `Json`, not over
an inductive the termination checker can see; the protocol bounds the input. -/
partial def Ast.ofJson (j : Json) : Except String Ast := do
  let k ← (← j.getObjVal? "k").getStr?
  match k with
  | "var" => return .var (← (← j.getObjVal? "name").getStr?)
  | "lit" => return .lit (← Lit.ofJson (← j.getObjVal? "lit"))
  | "nil" => return .nil
  | "cons" =>
      return .cons (← Ast.ofJson (← j.getObjVal? "hd")) (← Ast.ofJson (← j.getObjVal? "tl"))
  | "if" =>
      return .iff (← Ast.ofJson (← j.getObjVal? "c"))
                  (← Ast.ofJson (← j.getObjVal? "t"))
                  (← Ast.ofJson (← j.getObjVal? "e"))
  | "and" =>
      return .and (← Ast.ofJson (← j.getObjVal? "a")) (← Ast.ofJson (← j.getObjVal? "b"))
  | "or" =>
      return .or (← Ast.ofJson (← j.getObjVal? "a")) (← Ast.ofJson (← j.getObjVal? "b"))
  | "lam" =>
      let ps ← decodeParamList (← j.getObjVal? "params")
      let r ← Tag.ofJson (← j.getObjVal? "ret")
      let b ← Ast.ofJson (← j.getObjVal? "body")
      return .lam ps r b
  | "app" =>
      return .app (← Ast.ofJson (← j.getObjVal? "fn"))
                  (← decodeNodeList Ast.ofJson (← j.getObjVal? "args"))
  | "prim" =>
      return .prim (← (← j.getObjVal? "p").getStr?)
                  (← decodeNodeList Ast.ofJson (← j.getObjVal? "args"))
  | k => throw s!"node: unknown kind {k}"

/-! ## §3 The unit the guard validates: one definition (or one bare expression) -/

/-- A validator input: an agent `defun` (a name plus a lambda) or a bare
expression. The name is what the banned-name check runs on
(`Aion.checkDef`), so the wire format carries it separately rather than
inferring it from the AST. -/
structure Def where
  name : String
  fn : Ast
  deriving Repr

def Def.isExpr (d : Def) : Bool := d.name.isEmpty

def Def.toJson (d : Def) : Json :=
  if d.isExpr then
    Json.mkObj [("k", Json.str "expr"), ("fn", d.fn.toJson)]
  else
    Json.mkObj [("k", Json.str "defun"), ("name", Json.str d.name), ("fn", d.fn.toJson)]

/-- Decode one wire line: `{"k":"defun","name":…,"fn":…}` or
`{"k":"expr","fn":…}` (a bare node is NOT accepted — the guard validates units
of insertion, and a unit is a definition). -/
def Def.ofJson (j : Json) : Except String Def := do
  let k ← (← j.getObjVal? "k").getStr?
  match k with
  | "defun" =>
      let name ← (← j.getObjVal? "name").getStr?
      let fn ← Ast.ofJson (← j.getObjVal? "fn")
      return { name := name, fn := fn }
  | "expr" => return { name := "", fn := ← Ast.ofJson (← j.getObjVal? "fn") }
  | k => throw s!"unit: expected \"defun\" or \"expr\", got {k}"

end Aion
