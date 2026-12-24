# usage: structscore.py <all> <base> <versions>: solves of the structured set per outcome, and each one with a worse outcome than the base
import collections, glob, sys
(D, base, vs) = (sys.argv[1], sys.argv[2], sys.argv[3].split(','))
order = ('right', 'near', 'none', 'ill', 'false near', 'false', 'throw') # from best to worst
def cls(s, t):
    if s.startswith('THROW'): return 'throw'
    n = s.startswith('Near'); b = s.replace('Near', '').replace('Inconsistent', 'Infeasible')
    if b == t: return 'near' if n else 'right'
    return 'ill' if b.endswith('IllPosed') else ('false near' if n else 'false') if b in ('Optimal', 'PrimalInfeasible', 'DualInfeasible') else 'none'
for g in ('struct64', 'struct32', 'structbig'):
    R = {v: {tuple(x.strip() for x in l.split('|')[1:3]): [x.strip() for x in l.split('|')[3:5]] for f in glob.glob(f'{D}/{g}/{v}/*.txt') for l in open(f)} for v in [base] + vs}
    b = R[base]; c = {v: {k: cls(r[0].split()[0], r[1]) for (k, r) in R[v].items()} for v in R}
    print(f"\n{g}: {len(b)} solves")
    for v in R:
        assert R[v].keys() == b.keys(), v
        n = collections.Counter(c[v].values()); print(f"  {v:8}", ' '.join(f"{o} {n[o]:<5}" for o in order), 'iterations', sum(int(r[0].split()[1]) for r in R[v].values()))
    for v in vs:
        worse = [k for k in b if order.index(c[v][k]) > order.index(c[base][k])]; better = sum(order.index(c[v][k]) < order.index(c[base][k]) for k in b)
        print(f"  {v}: better than {base} {better}, worse {len(worse)}")
        for k in worse: print(f"      {k[0]} | {k[1]} | {b[k][1]} | {base} {b[k][0]} | " + ' | '.join(f"{w} {R[w][k][0]}" for w in vs))
    print(f"  not right with {vs[-1]}:", *(f"\n      {k[0]} | {k[1]} | {r[1]} | {base} {b[k][0]} | {vs[-1]} {r[0]}" for (k, r) in R[vs[-1]].items() if c[vs[-1]][k] != 'right'))
