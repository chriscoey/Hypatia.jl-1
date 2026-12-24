# compare statuses and iterations of the base (first folder) and the candidate (second folder)
import collections, glob, os, sys
def read(f):
    out = {}
    for l in open(f):
        g, i, r, t, m = (x.strip() for x in l.split("|")); out[g, i] = (r, t, m)
    return out
C = collections.Counter; tot = C(); chg = {}; its = C(); right = {"base": C(), "cand": C()}; wrong = {"base": C(), "cand": C()}
def infeas(s): return "Infeasible" in s or "Inconsistent" in s
def bad(s, t): # a status that claims something false
    if t == "Optimal": return infeas(s)
    if t == "PrimalInfeasible": return "Optimal" in s or "Dual" in s
    if t == "DualInfeasible": return "Optimal" in s or "Primal" in s
    return False
for f in sorted(glob.glob(sys.argv[1] + "/*.txt")):
    a, b = read(f), read(os.path.join(sys.argv[2], os.path.basename(f))); assert a.keys() == b.keys(), f
    for k, (r, t, m) in a.items():
        r2, t2, _ = b[k]; lo, hi = map(float, m.split()); s, s2 = (" ".join(w for w in x.split() if not w.isdigit()) for x in (r, r2))
        if "," in r: s, s2 = ("".join(c for c in x if not c.isdigit()) for x in (r, r2))
        g = (k[0], "ordinary" if lo >= 0.99e-6 and hi <= 2e7 else "extreme"); tot[g] += 1
        for n, x in (("base", s), ("cand", s2)): right[n][g] += x == t; wrong[n][g] += bad(x, t)
        if s != s2 or t != t2: chg.setdefault(g, []).append((k[1], r, r2, t if t == t2 else t + " -> " + t2, m))
        elif r != r2: its[g] += 1
for g in sorted(tot):
    print(f"{g[0]:28} {g[1]:9} solves {tot[g]:5} right {right['base'][g]:5} -> {right['cand'][g]:5}  wrong {wrong['base'][g]:4} -> {wrong['cand'][g]:4}  status changed {len(chg.get(g, [])):4}  only iterations changed {its[g]}")
print("\nchanges by kind")
kinds = C((g, " ".join(w for w in r.split() if not w.isdigit()), " ".join(w for w in r2.split() if not w.isdigit()), t) for g, v in chg.items() for (_, r, r2, t, _) in v)
for (g, r, r2, t), n in sorted(kinds.items(), key=lambda x: (x[0][0], -x[1])): print(f"  {g[0]:28} {g[1]:9} {n:4}  {r[:60]} -> {r2[:60]}   truth {t}")
print("\nall changes")
for g in sorted(chg):
    for x in chg[g]: print("  ", *g, "|", *x, sep=" ; ")
