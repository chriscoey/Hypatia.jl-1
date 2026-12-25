# usage: nativescore.py <parts> <versions>: native instances and examples whose tests or status differ from the first version
import glob, os, sys
(d, vs) = (sys.argv[1], sys.argv[2].split(','))
st = lambda r: ' '.join(''.join(c for c in w if not c.isdigit()) for w in r.replace(',', ' ').split() if not w.isdigit())
its = lambda r: sum(int(w) for w in r.replace(',', ' ').split() if w.isdigit())
for j in sorted(glob.glob(d + '/native*') + glob.glob(d + '/examples*')):
    R = {v: {tuple(x.strip() for x in l.split('|')[:2]): [x.strip() for x in l.split('|')[2:4]] for f in glob.glob(f'{j}/{v}/*.txt') for l in open(f)} for v in vs}
    b = R[vs[0]]; print(f"{os.path.basename(j)}: {len(b)}")
    for v in vs:
        r = R[v]; common = b.keys() & r.keys(); b = {k: x for k, x in b.items() if k in common}; r = {k: r[k] for k in common}
        if len(common) < len(R[v]) or len(common) < len(R[vs[0]]): print(f"  {v}: {len(common)} solves in common of {len(R[vs[0]])} and {len(R[v])}")
        broke = [k for k in b if b[k][1] in ('failed=0', '?') and (r[k][1] not in ('failed=0', '?') or 'THROW' in r[k][0]) and 'THROW' not in b[k][0]]
        fixed = [k for k in b if b[k][1] not in ('failed=0', '?') and r[k][1] == 'failed=0']; ch = [k for k in b if st(b[k][0]) != st(r[k][0])]
        print(f"  {v:10} with a failed test {sum(x[1] not in ('failed=0', '?') for x in r.values())}, fixed {len(fixed)}, broken {len(broke)}, status changed {len(ch)}, iterations {sum(its(x[0]) for x in r.values())}")
        for k in broke: print('      broken ', *k, b[k][0], '->', r[k][0], r[k][1])
        if v != vs[0]:
            for k in ch[:12]: print('      status ', *k, b[k][0][:70], '->', r[k][0][:70], b[k][1], r[k][1])
