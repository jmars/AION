"""The working-memory lifecycle: the brief's central memory invariant, enforced.

ONE reduction looks like this, in this order, every time:

    VAE retrieve (MemoryStore top-k)
      -> assert the retrieved + translated terms as dynamic assertions
         (EPOCH-STAMPED through the existing EpochBook, support-recorded)
      -> tabled solve of the translated goal
      -> retract every assertion this reduction made
      -> discard: POST-REDUCTION RESIDUE == 0, checked against the ENGINE

and the residue check RAISES (:class:`WorkingMemoryLeak`) rather than logging,
so a leak cannot survive as a number nobody reads. The check runs after EVERY
reduction -- it is the reduction's own ``finally`` -- and the gate additionally
proves the check has teeth by leaking a clause on purpose and watching it fire.

Why the invariant is not a formality: SWI's dynamic clauses are GLOBAL. An
assertion that survives a reduction poisons the next query with the previous
question's context, and the failure is silent -- the next answer is *wrong*, not
missing. The plan's §6(2) names this as the hazard; this module is the
enforcement, and :attr:`WorkingMemory.residue_history` is the evidence.

Three properties worth stating because a reader will look for them:

1. THE CORE IS CONSULTED ONCE, STATIC, and never reconsulted. It is the
   immutable axiomatic core (``axioms/axiom_core.pl``); a rule learned at
   runtime is a memory slot, not an axiom (plan D5).
2. WORKING MEMORY IS A DECLARED DYNAMIC VOCABULARY (``tagged/2``), declared
   before the core is consulted so the core's rules over it are defined and
   EMPTY at rest -- an empty working memory fails a taint query, it does not
   raise "unknown procedure".
3. THE TABLES ARE DECLARED BEFORE THE DEFINITIONS EXIST. a1-mem measured that
   SWI refuses ``table F/N`` once ``F/N`` is defined ("table_declaration_too_late")
   and that a file reconsult silently drops tabling; ``start()`` orders the ops
   accordingly. Warmth is per mutation-free window, because the server ships
   tier-3 invalidation (a1-mem's measured finding: any mutation makes every
   table suspect, so the next query purges them). Repeat goals inside one window
   are served from the table; a new assertion starts a new window.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

import numpy as np

from aion.memory import MemoryStore, Slot, cosine_topk, hashing_embed
from aion.prolog import PrologServer, QueryResult, split_sentences

import re

from .epoch import EpochBook
from .translate import (
    Addressedness,
    CenBackend,
    Translation,
    addressedness,
    payload_text,
    subject_of,
    terms_from_text,
)

#: The file this module treats as immutable truth. Resolved from the package so
#: a checkout with a moved ``aion/`` still finds it.
AXIOM_CORE = Path(__file__).resolve().parent / "axioms" / "axiom_core.pl"

#: What a reduction may assert. Deliberately one predicate: working memory is a
#: tag assignment table, not a scratch database, and the residue check can then
#: name exactly what it counts.
WM_DYNAMIC: tuple[str, ...] = ("tagged/2",)

#: Tabled predicates of the core. Declared here, before the core is consulted,
#: because the declaration is refused once the predicate exists.
CORE_TABLES: tuple[str, ...] = ("implies/2", "taints/2", "blocked/2", "guard_reach/2")

#: The kind of an assumption the translator proposed rather than memory.
TRANSLATOR = "(translator)"


_HEAD = re.compile(r"([a-z][A-Za-z0-9_]*)\s*\(")


class WorkingMemoryLeak(RuntimeError):
    """A dynamic assertion survived a reduction: the central invariant broke."""


class AxiomCoreError(RuntimeError):
    """The immutable core is not consultable as written (a directive, a dynamic)."""


@dataclass(frozen=True)
class Reduction:
    """What one reduction did, and what it left behind (nothing)."""

    candidate_id: str
    translation: Translation
    retrieved: tuple[tuple[str, float], ...] = ()
    assumptions: tuple[str, ...] = ()
    assertion_epochs: dict[str, int] = field(default_factory=dict)
    support: dict[str, str] = field(default_factory=dict)
    result: Optional[QueryResult] = None
    residue_before: int = 0
    residue_after: int = 0
    elapsed_us: int = 0

    @property
    def goal(self) -> Optional[str]:
        return self.translation.goal

    @property
    def declined(self) -> bool:
        return self.translation.declined

    @property
    def status(self) -> str:
        """``ok`` / ``fail`` / ``error``, or ``declined`` for no reduction."""
        return "declined" if self.result is None else self.result.status

    @property
    def bindings(self) -> dict[str, str]:
        return {} if self.result is None else dict(self.result.bindings)


def core_predicates(clauses: list[str]) -> list[str]:
    """Every predicate indicator the core defines (name/arity), from its clauses."""
    seen: set[tuple[str, int]] = set()
    for clause in clauses:
        head = clause.split(":-", 1)[0].strip()
        match = _HEAD.match(head)
        if not match:
            continue
        depth, arity = 0, 0
        for ch in head[match.end() - 1:]:
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth -= 1
                if depth == 0:
                    break
            elif ch == "," and depth == 1:
                arity += 1
        seen.add((match.group(1), arity + 1))
    return [f"{name}/{arity}" for name, arity in sorted(seen)]


def _head_of(indicator: str) -> str:
    name, arity = indicator.split("/")
    return f"{name}({', '.join(['_'] * int(arity))})"


def is_dynamic(server: PrologServer, indicator: str) -> bool:
    return server.query(f"predicate_property({_head_of(indicator)}, dynamic)").status == "ok"


def freeze_core(server: PrologServer, clauses: list[str]) -> tuple[str, ...]:
    """Make the consulted core STATIC, then prove it: no core predicate is dynamic.

    MEASURED (SWI 10.0.2, this host): a TABLED predicate reports ``dynamic`` and
    ACCEPTS ``assertz`` until it is compiled -- tabling stores answers in dynamic
    clause space. So "the core is immutable" is not a property of consulting it;
    it is a property of compiling it afterwards, and this function is where that
    happens, with the verdict read back from the engine. A core predicate that
    stays dynamic is an AxiomCoreError, not a warning: the deny table is what
    the whole guard closure rests on.
    """
    indicators = core_predicates(clauses)
    for indicator in indicators:
        server.query(f"compile_predicates([{indicator}])")
    still = [indicator for indicator in indicators if is_dynamic(server, indicator)]
    if still:
        raise AxiomCoreError(
            f"core predicates are still dynamic after compile: {still} -- the "
            "immutable core would be assertable")
    return tuple(indicators)


def load_axiom_clauses(path: str | Path = AXIOM_CORE) -> list[str]:
    """Read the core as clause sentences, refusing anything that is a directive.

    Comment lines are dropped HERE and not by the sentence splitter: a comment
    may contain a full stop, and the core's citations do.
    """
    text = Path(path).read_text()
    body = "\n".join(line for line in text.splitlines()
                     if not line.lstrip().startswith("%"))
    clauses = split_sentences(body)
    for clause in clauses:
        if clause.lstrip().startswith(":-"):
            raise AxiomCoreError(
                f"axiom core carries a directive, which the immutable core may "
                f"not have: {clause!r}")
    return clauses


class WorkingMemory:
    """Retrieve, assert, solve, retract, discard -- with the discard enforced."""

    def __init__(self, server: PrologServer, book: EpochBook, *,
                 store: Optional[MemoryStore] = None,
                 axiom_path: str | Path = AXIOM_CORE,
                 k: int = 4,
                 key_fn=hashing_embed):
        self.server = server
        self.book = book
        self.store = store
        self.axiom_path = Path(axiom_path)
        self.k = k
        self.key_fn = key_fn
        self._started = False
        self.core_indicators: tuple[str, ...] = ()
        self._asserted: list[str] = []
        self.support: dict[str, str] = {}
        self.residue_history: list[int] = []
        self.tick = 0

    # -- lifecycle -------------------------------------------------------
    def start(self) -> "WorkingMemory":
        """Declare working memory, table the core, consult the core -- once."""
        if self._started:
            return self
        self.server.start()
        for indicator in WM_DYNAMIC:
            # An empty-but-DEFINED dynamic predicate: the core's rules over it
            # then fail instead of raising unknown-procedure, and the residue
            # count starts at a real zero.
            self.server.query(f"dynamic({indicator})")
        for indicator in CORE_TABLES:
            self.server.table(indicator)          # must precede the definition
        clauses = load_axiom_clauses(self.axiom_path)
        self.server.consult(clauses, dynamic=False)
        self.core_indicators = freeze_core(self.server, clauses)
        self._started = True
        return self

    def __enter__(self) -> "WorkingMemory":
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        if self.server is not None:
            self.server.stop()

    # -- the reduction ---------------------------------------------------
    def reduce(self, candidate: Any, backend: CenBackend, *,
               k: Optional[int] = None, candidate_id: str = "") -> Reduction:
        """One full reduction, with the residue check in the ``finally``."""
        started = time.perf_counter()
        text = payload_text(candidate)
        retrieved = self.retrieve(text, k if k is not None else self.k)
        translation = backend.translate(candidate)
        assumptions = self._assumptions_for(translation, retrieved)

        residue_before = self.dynamic_clause_count()
        epochs: dict[str, int] = {}
        result: Optional[QueryResult] = None
        try:
            with self._scope():
                for term in assumptions:
                    epochs[term] = self._assert(term)
                if translation.goal is not None:
                    result = self.server.query(translation.goal, trace=True)
        finally:
            residue_after = self.dynamic_clause_count()
            self.residue_history.append(residue_after)
            self.assert_residue_zero(residue_before, residue_after)

        return Reduction(
            candidate_id=candidate_id,
            translation=translation,
            retrieved=retrieved,
            assumptions=assumptions,
            assertion_epochs=epochs,
            support={t: self.support.get(t, TRANSLATOR) for t in assumptions},
            result=result,
            residue_before=residue_before,
            residue_after=residue_after,
            elapsed_us=int((time.perf_counter() - started) * 1_000_000),
        )

    @contextmanager
    def _scope(self) -> Iterator[None]:
        """Every assertion made inside is retracted on the way out."""
        self._asserted = []
        try:
            yield
        finally:
            for term in reversed(self._asserted):
                try:
                    self.server.retract(term)
                finally:
                    self.book.retract_term(term)
            self._asserted = []

    def _assert(self, term: str) -> int:
        """Assert one ground assumption, epoch-stamped and support-recorded."""
        epoch = self.book.assert_term(term)
        self.server.assertz(term, epoch=epoch)
        self._asserted.append(term)
        return epoch

    # -- the response judgment ------------------------------------------- #
    def addressedness(self, text: str, *, judge: Any = None) -> Addressedness:
        """WAS I ADDRESSED? -- asked in the goal-forming path, with memory's evidence.

        WHY the CEN and not the DMN (design §3): the judgment is a DISCRETE CHOICE
        about what to do, and the goal-forming path is where discrete choice lives.
        The prose is scored by the Judge's own novelty/relevance (``judge``), and
        the UNCERTAINTY is this working memory's: how little the store can say about
        the speaker. No hit for the utterance means nothing is known about who is
        talking, which is what makes a question about the SOURCE the highest-scoring
        thing the loop could ask (§9 step 3) rather than an invention.

        Retrieval here is the same store and the same cosine ranking a reduction
        uses, and it TOUCHES nothing: this is a read, not access-as-write.
        """

        novelty = relevance = 0.0
        if judge is not None:
            semvec = judge.score_payload(text)
            novelty, relevance = float(semvec.novelty), float(semvec.relevance)
        uncertainty = 1.0
        if self.store is not None and len(self.store) > 0:
            hits = self.retrieve(text, 1)
            if hits:
                uncertainty = max(0.0, 1.0 - float(hits[0][1]))
        return addressedness(text, novelty=novelty, relevance=relevance,
                             uncertainty=uncertainty)

    # -- retrieval -------------------------------------------------------
    def retrieve(self, text: str, k: int) -> tuple[tuple[str, float], ...]:
        """VAE retrieve: the store's top-k slots for this utterance's key."""
        if self.store is None or len(self.store) == 0:
            return ()
        key = np.asarray(self.key_fn(text), dtype=np.float32)
        hits = cosine_topk(self.store, key, k)
        for slot_id, _score in hits:
            self.store.touch(slot_id, self.tick)
        return tuple(hits)

    def _assumptions_for(self, translation: Translation,
                         retrieved: Iterable[tuple[str, float]]) -> tuple[str, ...]:
        """The translator's terms plus the RETRIEVED terms the goal is about.

        The memory half is filtered by the goal's subject on purpose: a shared
        store's neighbouring slots must not enter this reduction's working
        memory, or a leak-free loop would still be asserting the wrong context.
        """
        self.support = {}
        out: list[str] = list(translation.assumptions)
        goal = translation.goal or ""
        for slot_id, _score in retrieved:
            if self.store is None:
                break
            slot: Slot = self.store.get(slot_id)
            for term in terms_from_text(slot.text):
                subject = subject_of(term)
                if subject is None or subject not in goal:
                    continue
                if term not in out:
                    out.append(term)
                    self.support[term] = slot_id
        for term in translation.assumptions:
            self.support.setdefault(term, TRANSLATOR)
        return tuple(out)

    # -- the invariant ---------------------------------------------------
    def dynamic_clause_count(self) -> int:
        """Engine-side count of the working memory's clauses. Zero at rest."""
        return sum(self._clause_count(indicator) for indicator in WM_DYNAMIC)

    def _clause_count(self, indicator: str) -> int:
        name, arity = indicator.split("/")
        head = f"{name}({', '.join(['_'] * int(arity))})"
        reply = self.server.query(f"predicate_property({head}, number_of_clauses(N))")
        if reply.status != "ok":
            return 0
        return int(reply.bindings.get("N", "0"))

    def residual_terms(self) -> dict[str, str]:
        """The leaked clause heads, for the error message (one query per predicate)."""
        out: dict[str, str] = {}
        for indicator in WM_DYNAMIC:
            name, arity = indicator.split("/")
            head = f"{name}({', '.join(['_'] * int(arity))})"
            reply = self.server.query(f"findall(H, clause({head}, _), L)")
            if reply.status == "ok":
                rendered = reply.bindings.get("L", "[]")
                if rendered not in ("[]", ""):
                    out[indicator] = rendered
        return out

    def assert_residue_zero(self, before: Optional[int] = None,
                           after: Optional[int] = None) -> None:
        """Raise unless the dynamic layer is exactly as empty as it started."""
        if before is None:
            before = 0
        if after is None:
            after = self.dynamic_clause_count()
        if after == before and after == 0:
            return
        raise WorkingMemoryLeak(
            "post-reduction residue is not zero: "
            f"before={before} after={after} "
            f"leaked={self.residual_terms()!r} -- a dynamic assertion survived a "
            "reduction and would poison the next query with last question's "
            "context")


def make_working_memory(server: PrologServer, book: EpochBook,
                        store: Optional[MemoryStore] = None, **kwargs: Any
                        ) -> WorkingMemory:
    return WorkingMemory(server, book, store=store, **kwargs).start()
