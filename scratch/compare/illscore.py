import glob,sys
from collections import Counter
D,vs=sys.argv[1],sys.argv[2].split(',')
w=lambda r:' '.join(x for x in r.split() if not x.isdigit())
for j in ('ill64','ill32','illbig','native64','native32','nativebig','examples'):
    R={}
    for v in vs:
        o={}
        for f in glob.glob(f'{D}/{j}/{v}/**/*.txt',recursive=True):
            for l in open(f):
                p=[x.strip() for x in l.split('|')]; o[tuple(p[:2])]=p[2:]
        R[v]=o
    b=R[vs[0]]; print(j,len(b))
    for v in vs:
        c=Counter(w(R[v][k][0]) for k in b); ch=Counter((w(b[k][0]),w(R[v][k][0])) for k in b if w(b[k][0])!=w(R[v][k][0]))
        print('  %-10s'%v,dict(c.most_common(9)),'changed',sum(ch.values()),ch.most_common(4))
