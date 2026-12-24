# usage: unitscore.py <all> <versions>: for each small model, how often the status is right in different units, and whether
# the verdict (infeasible or unbounded, or not) depends on the units
import sys, glob, collections
(d, vs) = (sys.argv[1], sys.argv[2].split(','))
for g in sorted(glob.glob(d + '/unit*')):
    rows = {}
    for v in vs:
        for f in glob.glob(f'{g}/{v}/*.txt'):
            for l in open(f):
                (m, k, r, w) = [x.strip() for x in l.split('|')]; rows.setdefault(m, {}).setdefault(v, []).append((r.split()[0], w, k))
    print(f"\n{g.split('/')[-1]}: right / near / wrong / other of all; * if the verdict depends on units")
    print(f"{'model':38}" + ''.join(f'{v:>18}' for v in vs))
    for (m, byv) in rows.items():
        line = f'{m:38}'
        for v in vs:
            c = collections.Counter(); verdict = set()
            for (s, w, k) in byv.get(v, []):
                base = s.replace('Near', '')
                c['right' if s == w else 'near' if base == w else 'wrong' if base in ('Optimal', 'PrimalInfeasible', 'DualInfeasible', 'PrimalInconsistent', 'DualInconsistent') else 'other'] += 1
                verdict.add('inf' if 'Inf' in s or 'Incons' in s else 'opt' if base == 'Optimal' else 'none')
            line += f"{c['right']:>5}/{c['near']}/{c['wrong']}/{c['other']}" .rjust(17) + ('*' if {'inf', 'opt'} <= verdict else ' ')
        print(line)
