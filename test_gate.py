"""Gate verification.

The gate is the load-bearing part of the learning loop. If it lets an unsound
rule through, the rulebook fills with things that are usually true and the
coverage curve becomes meaningless. These cases check that it does not.

    python test_gate.py
"""

from mineharness.positions import generate
from mineharness.rules import Rulebook, evaluate

GOOD_TRIVIAL = '''
def rule(view):
    safe, mines = [], []
    for con in view["constraints"]:
        cells = [tuple(c) for c in con["cells"]]
        if con["value"] == 0:
            safe.extend(cells)
        elif con["value"] == len(cells):
            mines.extend(cells)
    return {"safe": safe, "mines": mines}
'''

GOOD_SUBSET = '''
def rule(view):
    safe, mines = [], []
    cons = [(frozenset(tuple(c) for c in con["cells"]), con["value"])
            for con in view["constraints"]]
    for a_cells, a_val in cons:
        for b_cells, b_val in cons:
            if a_cells < b_cells:
                diff = b_cells - a_cells
                dval = b_val - a_val
                if dval == 0:
                    safe.extend(diff)
                elif dval == len(diff):
                    mines.extend(diff)
    return {"safe": safe, "mines": mines}
'''

UNSOUND_EVERYTHING = '''
def rule(view):
    return {"safe": view["hidden"], "mines": []}
'''

LUCKY_GUESS = '''
def rule(view):
    # Most hidden cells are not mines, so calling the first one safe is right
    # far more often than not. It is still a guess, and the gate has to catch
    # it even on the runs where it happens to be correct.
    if view["hidden"]:
        return {"safe": [view["hidden"][0]], "mines": []}
    return {"safe": [], "mines": []}
'''

MALICIOUS = '''
import os
def rule(view):
    os.system("echo pwned")
    return {"safe": [], "mines": []}
'''

HANGS = '''
def rule(view):
    x = 0
    while True:
        x += 1
    return {"safe": [], "mines": []}
'''

CRASHES = '''
def rule(view):
    return {"safe": [view["hidden"][999]], "mines": []}
'''


def show(label, verdict, expect_sound):
    mark = "PASS" if verdict.sound == expect_sound else "FAIL"
    detail = (
        f"coverage {verdict.coverage:.1%}  novelty {verdict.novelty:.1%}  "
        f"fires {verdict.fire_rate:.1%}"
        if verdict.sound
        else verdict.reason[:110]
    )
    print(f"  [{mark}] {label:<22} sound={str(verdict.sound):<5} {detail}")
    return verdict.sound == expect_sound


def main():
    print("building position bank")
    train = generate(400, start_seed=5000)
    print(f"  {len(train)} positions\n")

    book = Rulebook()
    base = book.claims(train)
    ok = True

    print("candidates that must be REJECTED")
    for label, code in (
        ("claims everything safe", UNSOUND_EVERYTHING),
        ("lucky guess", LUCKY_GUESS),
        ("imports os", MALICIOUS),
        ("infinite loop", HANGS),
    ):
        v = evaluate(code, train, base, timeout=8.0)
        ok &= show(label, v, expect_sound=False)

    print("\ncandidate that crashes on every position")
    v = evaluate(CRASHES, train, base)
    print(f"  sound={v.sound}  runtime_errors={v.runtime_errors}  "
          f"coverage={v.coverage:.1%}  first_error={v.first_error[:50]}")
    ok &= (v.coverage == 0.0)

    print("\ncandidates that must be ACCEPTED")
    v1 = evaluate(GOOD_TRIVIAL, train, base)
    ok &= show("trivial rule", v1, expect_sound=True)

    from mineharness.rules import Rule
    book.rules.append(Rule("trivial", GOOD_TRIVIAL, v1.coverage, v1.novelty))
    base2 = book.claims(train)

    v2 = evaluate(GOOD_SUBSET, train, base2)
    ok &= show("subset rule", v2, expect_sound=True)

    print("\nnovelty check: resubmitting the trivial rule against a book that has it")
    v3 = evaluate(GOOD_TRIVIAL, train, base2)
    print(f"  sound={v3.sound}  coverage={v3.coverage:.1%}  novelty={v3.novelty:.1%}"
          f"   (novelty near zero is correct, it adds nothing)")
    ok &= (v3.sound and v3.novelty < 0.01)

    print("\nrulebook coverage as rules accumulate")
    b = Rulebook()
    print(f"  empty book        {b.oracle_coverage(train)['coverage']:.1%}")
    b.rules.append(Rule("trivial", GOOD_TRIVIAL))
    print(f"  + trivial         {b.oracle_coverage(train)['coverage']:.1%}")
    b.rules.append(Rule("subset", GOOD_SUBSET))
    print(f"  + subset          {b.oracle_coverage(train)['coverage']:.1%}")

    print("\nheld-out generalization")
    test = generate(300, start_seed=90000)
    print(f"  train {b.oracle_coverage(train)['coverage']:.1%}   "
          f"test {b.oracle_coverage(test)['coverage']:.1%}")

    print("\n" + ("ALL GATE CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
