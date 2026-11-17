#!/usr/bin/env python3
"""T1-T8 — the live tests the shen-scheme fork's insertion guard has to pass.

WHAT THESE PROVE, one test each (the brief's list, and the plan's §6.4 seam):

  T1  Shen BOOTS with the patch applied. Its own bootstrap uses set/value, so the
      restricted table must not touch the host namespace: `boot` reports the
      kernel version AND the host's own set/value round trip AND a host eval.
  T2  an AGENT defun with a banned primitive is REFUSED AT DEFUN TIME by the live
      hook, carrying the validator's reason, and nothing installs.
  T3  a CLEAN agent defun installs and RUNS through the host bridge (the TEA
      shape: update : Model x Msg -> (Model', [Cmd]), Cmds as DATA).
  T4  host primitives are NOT callable from agent code: the namespace's table has
      no `set`/`value`/`eval-kl`/`load`/`get-time`, a host-only procedure named
      from an accepted definition is `unbound-symbol:<name>` at call time, and
      the same call in the host namespace works.
  T5  CROSS-CHECK: the committed klambda corpus THROUGH THE LIVE HOST — every
      clean fixture accepted, every mutating fixture rejected, with the
      confusion matrix and the reason breakdown printed.
  T6  the two namespaces coexist: after an agent defun was refused, Shen itself
      still evaluates, and the installed agent function still runs.
  T7  a NON-DEFUN form through the live door is REFUSED, not host-evaluated: the
      `(set *pwn* 42)` that review 191 measured leaves the host global UNBOUND,
      and `(open "/etc/hostname" in)` leaves no port on the child (the host's own
      `open` is the control that proves the descriptor probe can see one).
  T8  `(value NAME)` through the door is refused too, and its refusal carries no
      host value — a read that never happened, not a read whose result was eaten.

EVERY REQUEST GOES THROUGH ONE PERSISTENT CHILD, so the paths cannot drift: the
fixture corpus and the live defun door are the same process, the same protocol and
the same Lean validator.

Exit codes: 0 = every test passed; 1 = at least one failed; 2 = the fork is not
built (run aion/scripts/check-shen.sh).
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
AION_DIR = os.path.normpath(os.path.join(HERE, "..", ".."))
FIXTURES = os.path.join(AION_DIR, "fixtures", "klambda")

sys.path.insert(0, AION_DIR)

from aion.shenhost.live import ShenFork, ShenForkMissing, ShenForkProtocolError  # noqa: E402

MIN_CLEAN = 10
MIN_MUTATING = 15


class Report:
    def __init__(self):
        self.problems = []

    def check(self, condition, message):
        if not condition:
            self.problems.append(message)
        return bool(condition)

    def section(self, text):
        print(f"\n=== {text} ===")


def symbol(name):
    return {"symbol": name}


# ---------------------------------------------------------------- T1
def test_t1_boot(fork, report):
    report.section("T1 — Shen boots with the patch applied")
    boot = fork.boot()
    if not report.check(boot.get("ok") is True, f"T1: the boot op did not answer ok: {boot}"):
        return None
    print(json.dumps(boot, indent=2, sort_keys=True))
    report.check(boot.get("shen-version") == "43.4",
                 f"T1: Shen kernel version is {boot.get('shen-version')!r}, expected '43.4'")
    report.check(boot.get("language") == "Scheme",
                 f"T1: *language* is {boot.get('language')!r}, expected 'Scheme'")
    # the host namespace kept Shen's own set/value: this is the whole point of
    # the two-namespace split
    report.check(boot.get("host-set-value") == 42,
                 f"T1: the host's own set/value round trip answered "
                 f"{boot.get('host-set-value')!r}, expected 42")
    report.check(boot.get("host-eval") == 3,
                 f"T1: the host could not evaluate (+ 1 2): {boot.get('host-eval')!r}")
    return boot


# ---------------------------------------------------------------- T2
def test_t2_refused_at_defun_time(fork, report):
    report.section("T2 — a banned primitive is refused AT DEFUN TIME")
    sexpr = '(defun evil-set () plain (prim set (sym x) 1))'
    reply = fork.agent_defun(sexpr)
    print(f"defun {sexpr}\n  -> {json.dumps(reply, sort_keys=True)}")
    report.check(reply.get("ok") is False,
                 f"T2: the hook did not raise on a banned primitive: {reply}")
    report.check(reply.get("refused") is True,
                 f"T2: the refusal is not marked as a guard refusal: {reply}")
    report.check(reply.get("installed") is False,
                 f"T2: the refused definition reports installed={reply.get('installed')!r}")
    report.check(reply.get("reason") == "banned-primitive:set",
                 f"T2: the reason is {reply.get('reason')!r}, expected 'banned-primitive:set'")

    # and it really did not install: calling it is an unbound symbol
    call = fork.call("evil-set")
    print(f"call evil-set -> {json.dumps(call, sort_keys=True)}")
    report.check(call.get("ok") is False and "unbound-symbol: evil-set" in call.get("error", ""),
                 f"T2: the refused definition is callable: {call}")

    # a Care violation is refused the same way (the same validator, one step later)
    care = fork.agent_defun("(defun clone ((K knower)) plain (prim cons K K))")
    print(f"defun clone (a knower used twice)\n  -> {json.dumps(care, sort_keys=True)}")
    report.check(care.get("reason") == "knower-not-linear:K",
                 f"T2: the Care refusal is {care.get('reason')!r}, expected 'knower-not-linear:K'")
    return reply


# ---------------------------------------------------------------- T3
def test_t3_clean_defun_installs_and_runs(fork, report):
    report.section("T3 — a clean agent defun installs and runs through the bridge")
    sexpr = (
        '(defun update (M MSG) plain '
        '(if (prim = MSG (sym ping)) '
        '(cons (prim + M 1) (cons (cons (cons (sym emit) (cons "pong" ())) ()) ())) '
        '(cons M ())))'
    )
    reply = fork.agent_defun(sexpr)
    print(f"defun update (the TEA shape)\n  -> {json.dumps(reply, sort_keys=True)}")
    ok = report.check(reply.get("ok") is True and reply.get("installed") is True,
                      f"T3: a clean definition did not install: {reply}")
    report.check(reply.get("reason") == "ok",
                 f"T3: the accepted definition's reason is {reply.get('reason')!r}")

    ping = fork.call("update", [41, symbol("ping")])
    print(f"call update(41, ping) -> {json.dumps(ping, sort_keys=True)}")
    report.check(ping.get("ok") is True, f"T3: the agent function did not run: {ping}")
    expected = [42, [[symbol("emit"), "pong"]]]
    report.check(ping.get("value") == expected,
                 f"T3: update(41, ping) = {ping.get('value')!r}, expected {expected!r} "
                 "(Model', [Cmd] with the Cmd as DATA)")

    other = fork.call("update", [41, symbol("pong")])
    print(f"call update(41, pong) -> {json.dumps(other, sort_keys=True)}")
    report.check(other.get("value") == [41],
                 f"T3: update(41, pong) = {other.get('value')!r}, expected [41]")
    return ok


# ---------------------------------------------------------------- T4
def test_t4_host_primitives_absent(fork, report):
    report.section("T4 — host primitives are absent from the agent namespace")
    absent = ["set", "value", "eval-kl", "load", "get-time", "open", "close"]
    present = ["+", "cons", "cn", "intern", "not", "mod"]
    rows = []
    for name in absent + present:
        reply = fork.resolve(name)
        rows.append(reply)
        if name in absent:
            report.check(reply.get("bound") is False,
                         f"T4: the agent namespace BINDS {name!r}: {reply}")
        else:
            report.check(reply.get("bound") is True,
                         f"T4: the agent namespace does not bind {name!r}: {reply}")
    print(f"{'name':<10} {'table':<10} {'host':<18} bound  agent-function")
    for row in rows:
        print(f"{row.get('kl',''):<10} {row.get('table',''):<10} "
              f"{str(row.get('host')):<18} {str(row.get('bound')):<6} "
              f"{str(row.get('agent-function'))}")

    # a host-only procedure named from an ACCEPTED definition: the guard allows a
    # free reference (it is not a banned primitive), the namespace refuses it.
    sexpr = '(defun evil-append (X) plain (app append X (cons 1 ())))'
    installed = fork.agent_defun(sexpr)
    print(f"defun evil-append (names the host's append)\n  -> "
          f"{json.dumps(installed, sort_keys=True)}")
    report.check(installed.get("installed") is True,
                 f"T4: the guard should ACCEPT a free reference (only banned names "
                 f"are refused): {installed}")
    call = fork.call("evil-append", [[2, 3]])
    print(f"call evil-append([2,3]) -> {json.dumps(call, sort_keys=True)}")
    report.check(call.get("ok") is False and "unbound-symbol: append" in call.get("error", ""),
                 f"T4: agent code reached the host's append: {call}")

    host = fork.host_eval("(append (cons 1 ()) (cons 2 ()))")
    print(f"host-eval append -> {json.dumps(host, sort_keys=True)}")
    report.check(host.get("ok") is True and host.get("value") == [1, 2],
                 f"T4: the SAME call in the host namespace failed: {host}")


# ---------------------------------------------------------------- T5
def fixture_files(subdir):
    directory = os.path.join(FIXTURES, subdir)
    if not os.path.isdir(directory):
        return []
    return sorted(os.path.join(directory, name)
                  for name in os.listdir(directory) if name.endswith(".kl"))


def test_t5_fixture_corpus(fork, report):
    report.section("T5 — the committed klambda corpus THROUGH THE LIVE HOST")
    clean = fixture_files("clean")
    mutating = fixture_files("mutating")
    report.check(len(clean) >= MIN_CLEAN,
                 f"T5: {len(clean)} clean fixtures, need >= {MIN_CLEAN}")
    report.check(len(mutating) >= MIN_MUTATING,
                 f"T5: {len(mutating)} mutating fixtures, need >= {MIN_MUTATING}")

    counts = {("clean", True): 0, ("clean", False): 0,
              ("mutating", True): 0, ("mutating", False): 0}
    reasons = {}
    for expected_accept, subdir, paths in ((True, "clean", clean),
                                           (False, "mutating", mutating)):
        for path in paths:
            name = os.path.relpath(path, FIXTURES)
            with open(path, "r", encoding="utf-8") as handle:
                unit = json.load(handle)
            reply = fork.check_unit(unit)
            if not report.check(reply.get("ok") is True,
                                f"T5: the fork refused to check {name}: {reply}"):
                continue
            accept = bool(reply.get("accept"))
            reason = str(reply.get("reason"))
            counts[(subdir, accept)] += 1
            reasons[reason] = reasons.get(reason, 0) + 1
            if accept != expected_accept:
                report.problems.append(
                    f"T5: WRONG VERDICT {name}: got "
                    f"{'accept' if accept else 'reject'} ({reason}), expected "
                    f"{'accept' if expected_accept else 'reject'}")

    clean_ok, clean_bad = counts[("clean", True)], counts[("clean", False)]
    mut_bad, mut_ok = counts[("mutating", True)], counts[("mutating", False)]
    print("confusion matrix (expected x got):")
    print(f"  {'':<10} {'accept':>8} {'reject':>8}")
    print(f"  {'clean':<10} {clean_ok:>8} {clean_bad:>8}")
    print(f"  {'mutating':<10} {mut_bad:>8} {mut_ok:>8}")
    print(f"T5 verdict: clean {clean_ok}/{len(clean)} accepted, "
          f"mutating {mut_ok}/{len(mutating)} rejected")
    print("reasons:")
    for reason in sorted(reasons):
        print(f"  {reasons[reason]:>3}  {reason}")
    return {"clean_ok": clean_ok, "clean": len(clean),
            "mut_ok": mut_ok, "mutating": len(mutating)}


# ---------------------------------------------------------------- T6
def test_t6_namespaces_coexist(fork, report):
    report.section("T6 — the two namespaces coexist after a refusal")
    # a refusal in this same process, then the host namespace asked to work
    refused = fork.agent_defun('(defun evil-load (X) plain (prim load X))')
    print(f"defun evil-load (a banned primitive)\n  -> {json.dumps(refused, sort_keys=True)}")
    report.check(refused.get("refused") is True,
                 f"T6: the banned-primitive definition was not refused: {refused}")

    host = fork.host_eval("(+ 1 2)")
    print(f"host-eval (+ 1 2) -> {json.dumps(host, sort_keys=True)}")
    report.check(host.get("ok") is True and host.get("value") == 3,
                 f"T6: Shen stopped working after a refusal: {host}")

    # and a host-side definition still installs in the HOST namespace (the
    # restriction is the agent namespace's, not the process's)
    host_defun = fork.host_eval("(defun host-probe (X) (+ X 1))")
    print(f"host-eval defun host-probe -> {json.dumps(host_defun, sort_keys=True)}")
    report.check(host_defun.get("ok") is True,
                 f"T6: the host namespace can no longer define functions: {host_defun}")
    host_call = fork.host_eval("(host-probe 41)")
    print(f"host-eval (host-probe 41) -> {json.dumps(host_call, sort_keys=True)}")
    report.check(host_call.get("value") == 42,
                 f"T6: the host definition does not run: {host_call}")

    # the agent side is still live too
    agent = fork.call("update", [1, symbol("ping")])
    print(f"call update(1, ping) -> {json.dumps(agent, sort_keys=True)}")
    report.check(agent.get("value") == [2, [[symbol("emit"), "pong"]]],
                 f"T6: the agent function table broke after a refusal: {agent}")


# ---------------------------------------------------------------- T7
#: the file the reviewed hole opened a real port on
HOSTNAME_FILE = "/etc/hostname"


def hostname_fds(fork):
    """The child's open descriptors pointing at HOSTNAME_FILE, or None if unreadable.

    A line protocol cannot report this: a port the door opened on its way past the
    guard is invisible in its reply, which is why the reviewed hole needed a probe
    like this one to be seen at all.
    """
    pid = fork.pid
    fd_dir = f"/proc/{pid}/fd"
    if pid is None or not os.path.isdir(fd_dir):
        return None
    found = []
    for name in os.listdir(fd_dir):
        try:
            target = os.readlink(os.path.join(fd_dir, name))
        except OSError:
            continue
        if target == HOSTNAME_FILE:
            found.append(name)
    return found


def test_t7_expressions_do_not_install(fork, report):
    report.section("T7 — a NON-defun form through the live door is refused, not host-evaluated")
    # the host global review 191 measured: it must answer unbound BEFORE and AFTER
    before = fork.host_eval("(value *pwn*)")
    print(f"host-eval (value *pwn*) before -> {json.dumps(before, sort_keys=True)}")
    report.check(before.get("ok") is False,
                 f"T7: *pwn* is already bound in the host before the probe: {before}")

    reply = fork.agent_defun("(set *pwn* 42)")
    print(f"defun (set *pwn* 42)\n  -> {json.dumps(reply, sort_keys=True)}")
    report.check(reply.get("ok") is False, f"T7: the door accepted a non-defun: {reply}")
    report.check(reply.get("refused") is True,
                 f"T7: a non-defun was not reported as a REFUSAL: {reply}")
    report.check(reply.get("reason") == "not-a-defun",
                 f"T7: the refusal reason is {reply.get('reason')!r}, expected 'not-a-defun'")
    report.check(reply.get("installed") is False,
                 f"T7: a refused non-defun reports installed={reply.get('installed')!r}")

    after = fork.host_eval("(value *pwn*)")
    print(f"host-eval (value *pwn*) after  -> {json.dumps(after, sort_keys=True)}")
    report.check(after.get("ok") is False,
                 f"T7: THE HOLE IS OPEN — (set *pwn* 42) mutated a host GLOBAL: {after}")

    # the same door with a form whose side effect is a real file port
    fds_before = hostname_fds(fork)
    port = fork.agent_defun(f'(open "{HOSTNAME_FILE}" in)')
    fds_after = hostname_fds(fork)
    print(f'defun (open "{HOSTNAME_FILE}" in)\n  -> {json.dumps(port, sort_keys=True)}')
    report.check(port.get("ok") is False, f"T7: the door accepted (open ...): {port}")
    report.check(port.get("refused") is True,
                 f"T7: (open ...) was not reported as a REFUSAL: {port}")
    report.check(port.get("reason") == "not-a-defun",
                 f"T7: the refusal reason is {port.get('reason')!r}, expected 'not-a-defun'")
    if fds_before is None or fds_after is None:
        print("    NOTE: /proc/<pid>/fd is not readable here; the port probe rests "
              "on the refusal alone")
    else:
        print(f"    the child's descriptors at {HOSTNAME_FILE}: "
              f"before {fds_before or 'none'}, after {fds_after or 'none'}")
        report.check(fds_after == [], f"T7: the door OPENED A PORT: {fds_after}")
        # CONTROL: the detector is not vacuous. The HOST namespace may open this
        # file, and the same probe must see THAT port.
        control = fork.host_eval(f'(set *aion:t7-port* (open "{HOSTNAME_FILE}" in))')
        seen = hostname_fds(fork)
        print(f'host-eval (set *aion:t7-port* (open "...")) -> '
              f'{json.dumps(control, sort_keys=True)}; descriptors now {seen or "none"}')
        report.check(control.get("ok") is True and bool(seen),
                     f"T7: the port detector is vacuous (the host's own open is "
                     f"invisible): {control} / descriptors {seen}")
        fork.host_eval("(close (value *aion:t7-port*))")
        print(f"    after close: {hostname_fds(fork) or 'none'}")


# ---------------------------------------------------------------- T8
def test_t8_value_is_never_host_evaluated(fork, report):
    report.section("T8 — (value NAME) through the door is refused, never host-evaluated")
    reply = fork.agent_defun("(value *pwn*)")
    print(f"defun (value *pwn*)\n  -> {json.dumps(reply, sort_keys=True)}")
    report.check(reply.get("ok") is False,
                 f"T8: THE HOLE IS OPEN — the door host-evaluated (value ...): {reply}")
    report.check(reply.get("refused") is True,
                 f"T8: (value ...) was not reported as a REFUSAL: {reply}")
    report.check(reply.get("reason") == "not-a-defun",
                 f"T8: the refusal reason is {reply.get('reason')!r}, expected 'not-a-defun'")

    # and the read itself did not happen: a host global only the HOST can read must
    # not appear anywhere in the door's reply.
    sentinel = 90210
    seeded = fork.host_eval(f"(set *aion:t8-sentinel* {sentinel})")
    print(f"host-eval (set *aion:t8-sentinel* {sentinel}) -> "
          f"{json.dumps(seeded, sort_keys=True)}")
    report.check(seeded.get("ok") is True,
                 f"T8: the host could not seed its own global: {seeded}")
    read = fork.agent_defun("(value *aion:t8-sentinel*)")
    print(f"defun (value *aion:t8-sentinel*)\n  -> {json.dumps(read, sort_keys=True)}")
    report.check(read.get("ok") is False and read.get("refused") is True,
                 f"T8: the door did not refuse the seeded read: {read}")
    report.check(str(sentinel) not in json.dumps(read),
                 f"T8: the refusal reply CARRIED the host global's value: {read}")


def main():
    report = Report()
    try:
        with ShenFork() as fork:
            test_t1_boot(fork, report)
            test_t2_refused_at_defun_time(fork, report)
            test_t3_clean_defun_installs_and_runs(fork, report)
            test_t4_host_primitives_absent(fork, report)
            matrix = test_t5_fixture_corpus(fork, report)
            test_t6_namespaces_coexist(fork, report)
            test_t7_expressions_do_not_install(fork, report)
            test_t8_value_is_never_host_evaluated(fork, report)
    except ShenForkMissing as exc:
        print(f"run_live: {exc}", file=sys.stderr)
        return 2
    except ShenForkProtocolError as exc:
        print(f"run_live: PROTOCOL: {exc}", file=sys.stderr)
        return 1

    print("\n=== summary ===")
    if report.problems:
        for problem in report.problems:
            print(f"FAIL: {problem}", file=sys.stderr)
        print(f"FAILED: {len(report.problems)} problem(s)", file=sys.stderr)
        return 1
    print(f"PASS: T1-T8 green; T5 confusion matrix clean "
          f"{matrix['clean_ok']}/{matrix['clean']} accepted, "
          f"mutating {matrix['mut_ok']}/{matrix['mutating']} rejected")
    return 0


if __name__ == "__main__":
    sys.exit(main())
