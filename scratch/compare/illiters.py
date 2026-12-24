# usage: illiters.py <all> <base> <versions>: iterations (over 12 solves) and statuses of each model that is truly ill-posed
import sys, glob, collections
(D, base, vs) = (sys.argv[1], sys.argv[2], sys.argv[3].split(','))
for j in ('ill64', 'ill32', 'illbig', 'illd64', 'illd32', 'illdbig'):
    T = {}
    for v in [base] + vs:
        for f in glob.glob(f'{D}/{j}/{v}/*.txt'):
            for l in open(f):
                p = [x.strip() for x in l.split('|')]
                if p[3] == 'IllPosed':
                    w = p[2].split(); T.setdefault(p[1].split(' resc=')[0], {}).setdefault(v, []).append((w[0], int(w[-1]) if w[-1].isdigit() else 0))
    print(f"\n{j} ({'default limit' if j.startswith('illd') else 'limit 300'}): iterations, and relative to {base}")
    print(f"{'model':28}" + ''.join(f'{v:>14}' for v in [base] + vs))
    for (n, r) in T.items():
        n0 = sum(x[1] for x in r[base])
        print(f'{n:28}' + ''.join(f"{sum(x[1] for x in r[v]):>8}{sum(x[1] for x in r[v]) / max(n0, 1):>6.2f}" for v in [base] + vs))
        for v in [base] + vs:
            print(f"      {v:8} " + ', '.join(f'{s} {k}' for (s, k) in collections.Counter(x[0] for x in r[v]).most_common()))
