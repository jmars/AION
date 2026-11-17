"""The Prolog server: protocol, the injection discipline, crash recovery, tabling.

The microbench is the plan's muscle-memory claim made numeric: a warm ground
query must be at least 100x faster than its cold first solve, with the cold solve
kept honestly expensive (a tabled recursion over a real range) so the ratio is
not an artifact of a query that was cheap anyway.
"""

from __future__ import annotations

import time

import pytest

from aion.prolog import PrologInjection, PrologServer

FIB = [
    "fib(0,0)",
    "fib(1,1)",
    "fib(N,R) :- N>1, N1 is N-1, N2 is N-2, fib(N1,R1), fib(N2,R2), R is R1+R2.",
]

STEP_N = 80000
STEP = [
    "step(0,0)",
    "step(N,R) :- N>0, N1 is N-1, step(N1,R1), R is (R1 + N*7) mod 1000003.",
]


def test_version_and_ping(server):
    assert server.version().startswith("swi(")
    assert server._rpc("ping")["pong"] is True


def test_consult_query_and_fail(server):
    assert server.consult(["mem(rust)"], dynamic=True) == 1
    assert server.query("mem(X)").bindings == {"X": "rust"}
    assert server.query("mem(go)").status == "fail"
    assert server.query("mem(X), X = go").status == "fail"


def test_unbound_variable_is_reported_not_hidden(server):
    server.consult(["pair(a, B)"], dynamic=True)
    bindings = server.query("pair(A, B)").bindings
    assert bindings["A"] == "a"
    assert bindings["B"] == "_"


def test_error_does_not_kill_the_loop(server):
    bad = server.query("no_such_predicate(1)")
    assert bad.status == "error" and "no_such_predicate" in (bad.error or "")
    assert server.query("true").status == "ok"


@pytest.mark.parametrize("payload", [
    ":- use_module(library(shell))",
    ":- table evil/1",
    "true. retractall(mem(_))",
    "mem(a). mem(b)",
    "a :- b",
    "p(1), (q(2).",
])
def test_injection_is_rejected_before_it_is_sent(server, payload):
    with pytest.raises(PrologInjection):
        server.query(payload)


def test_consult_refuses_a_directive_clause(server):
    with pytest.raises(PrologInjection):
        server.consult([":- initialization(halt)"], dynamic=True)
    with pytest.raises(PrologInjection):
        server.consult(["mem(a). mem(b)"], dynamic=True)


def test_consult_allows_a_rule(server):
    assert server.consult(["half(N, H) :- H is N // 2", "num(7)"],
                          dynamic=True) == 2
    assert server.query("num(N), half(N, H)").bindings == {"N": "7", "H": "3"}


def test_table_indicator_is_validated_server_side(server):
    with pytest.raises(PrologInjection):
        server.table("fib/2 :- halt")
    with pytest.raises(PrologInjection):
        server.table("Halve/2")


def test_table_declaration_after_definition_is_refused(server):
    server.consult(FIB, dynamic=False)
    with pytest.raises(Exception) as exc:
        server.table("fib/2")
    assert "too_late" in str(exc.value)


def test_crash_restart_replays_consulted_state(server):
    server.table("fib/2")
    server.consult(FIB, dynamic=False)
    server.consult(["mem(durable)"], dynamic=True)
    assert server.query("fib(15,R)").bindings == {"R": "610"}

    server._proc.kill()
    server._proc.wait()

    result = server.query("fib(15,R)")            # no policy retry in the test
    assert result.ok, result.error
    assert result.bindings == {"R": "610"}
    assert server.query("mem(X)").bindings == {"X": "durable"}
    assert server.stats["restarts"] >= 1


def test_query_trace_reports_the_premise_set(server):
    """The trace is provenance (what the answer rested on), not a proof tree."""
    server.consult(["mem(rust)"], dynamic=True)
    server.assertz("mode(strict)", epoch=4)
    result = server.query("mem(X)", trace=True)
    print(f"\n  trace: {result.trace}")
    assert result.trace["goal"] == "mem(X)"
    assert result.trace["premises"] == ["mem(rust)", "mode(strict)"]
    assert result.trace["premise_epochs"]["mode(strict)"] == 4
    assert result.trace["inferences"] >= 1
    assert server.query("mem(X)").trace is None


def test_tabled_answer_order_is_not_clause_order(server):
    """MEASURED, and the reason the tests never assert a tabled answer's order."""
    server.table("dep/1")
    server.consult(["mem(a)", "mem(b)"], dynamic=False)
    server.consult(["dep(X) :- mem(X)"], dynamic=False)
    listed = server.query("findall(X, dep(X), L)").bindings["L"]
    assert set(listed.strip("[]").split(",")) == {"a", "b"}
    print(f"\n  tabled findall order: {listed}")


def test_tabling_microbench(server):
    server.table("step/2")
    server.consult(STEP, dynamic=False)

    t0 = time.perf_counter()
    cold = server.query(f"step({STEP_N},S)")
    t1 = time.perf_counter()
    warm = server.query(f"step({STEP_N},S)")
    t2 = time.perf_counter()

    cold_s, warm_s = t1 - t0, t2 - t1
    ratio = cold_s / warm_s if warm_s > 0 else float("inf")
    print(f"\n  step({STEP_N}): cold={cold_s * 1000:.1f}ms warm={warm_s * 1000:.3f}ms "
          f"ratio={ratio:.0f}x | inferences cold={cold.inferences} warm={warm.inferences}")

    assert cold.ok and warm.ok
    assert cold.bindings == warm.bindings
    assert cold_s > 0.2, f"the cold solve must be honestly expensive, was {cold_s:.3f}s"
    assert ratio >= 100.0, f"warm path was only {ratio:.1f}x faster than cold"
    assert warm.inferences < cold.inferences
    assert not warm.invalidated
