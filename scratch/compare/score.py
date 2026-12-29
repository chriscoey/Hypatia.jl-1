# usage: score.py ROWS_FOLDER [BASE NEW ...]. For each pair of versions: Optimal, lost and gained, wrong values and
# statuses, iterations of the models with the same status. Without names: all pairs, in the order of commits.txt
import glob, itertools, os, sys

R = {}  # version -> {(set, model): (status, iterations, primal, dual, error, class)}
for f in glob.glob(os.path.join(sys.argv[1], "**", "*.txt"), recursive=True):
    for line in open(f):
        a = line.rstrip("\n").split("|")
        if len(a) == 9:
            R.setdefault(a[2], {})[a[0], a[1]] = (a[3], int(a[4]), a[5], a[6], None if a[7] == "-" else float(a[7]), a[8])
names = sys.argv[2:]
if not names:
    here = os.path.dirname(os.path.abspath(__file__))
    listed = [l.split()[0] for l in open(os.path.join(here, "commits.txt")) if l.split() and l[0] != "#"]
    names = [n for n in listed if n in R] + sorted(set(R) - set(listed))
    pairs = list(itertools.combinations(names, 2))
else:
    pairs = [(names[0], n) for n in names[1:]]
sets = sorted({s for r in R.values() for s, _ in r})
every = sorted({k for r in R.values() for k in r})
print("rows per version:", ", ".join(f"{n} {len(R.get(n, {}))}" for n in names), "| models in any:", len(every))
opt = lambda r: r[0] == "Optimal"
over = lambda r, t: opt(r) and r[4] is not None and r[4] > t
lists = []
for a, b in pairs:
    A, B = R.get(a, {}), R.get(b, {})
    print(f"\n== {a} -> {b}")
    print(f"{'set':9} {'models':>6} | {'Optimal':>13} {'lost':>4} {'gain':>4} | {'wrong >2 tol':>12} {'>10 tol':>9} | {'wrong claim':>11} | {'status differs':>14} | iterations, same status")
    total = None
    for s in sets + ["total"]:
        keys = [k for k in every if (s == "total" or k[0] == s) and k in A and k in B]
        lost = [k for k in keys if opt(A[k]) and not opt(B[k])]
        gain = [k for k in keys if opt(B[k]) and not opt(A[k])]
        count = lambda X, f: sum(f(X[k]) for k in keys)
        same = [k for k in keys if A[k][0] == B[k][0]]
        both = lambda f: f"{count(A, f)} {count(B, f)}"
        print(f"{s:9} {len(keys):6} | {count(A, opt):6} {count(B, opt):6} {len(lost):4} {len(gain):4} | {both(lambda r: over(r, 2)):>12} {both(lambda r: over(r, 10)):>9} | "
              f"{both(lambda r: r[5] == 'wrong'):>11} | {len(keys) - len(same):14} | {sum(A[k][1] for k in same)} -> {sum(B[k][1] for k in same)} on {len(same)}")
        if s == "total":
            lists.append(f"\n== {a} -> {b}")
            for what, ks in (("lost", lost), ("gained", gain)):
                lists += [f"{what} | {k[0]} | {k[1]} | {A[k][0]} {A[k][1]} -> {B[k][0]} {B[k][1]}" for k in ks]
    missing = [k for k in every if (k in A) != (k in B)]
    if missing:
        print(f"in only one of the two: {len(missing)}, for example {missing[:3]}")
print("\nlists")
print("\n".join(lists))
