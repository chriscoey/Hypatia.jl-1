# usage: score2.py <folder> <base> <versions,comma>. One table of outcomes for solves with a known status, split by the rescale option
import glob,os,sys
from collections import Counter
D,base,vs=sys.argv[1],sys.argv[2],sys.argv[3].split(',')
def rd(j,v):
    o={}
    for f in glob.glob(f'{D}/{j}/{v}/**/*.txt',recursive=True):
        for l in open(f):
            g,i,r,t,m=(x.strip() for x in l.split('|')); o[g,i]=(r,t,m)
    return o
w=lambda r:' '.join(x for x in r.split() if not x.isdigit()); it=lambda r:int(r.split()[-1]) if r.split()[-1].isdigit() else 0
C=('Optimal','PrimalInfeasible','DualInfeasible','PrimalInconsistent','DualInconsistent')
def cls(s,t):
    n=s.startswith('Near'); b=s[4:] if n else s
    if s==t or (b.endswith('Inconsistent') and b[:4]==t[:4]): return 'right'
    if b==t: return 'near'
    if b.endswith('IllPosed'): return 'ill'
    return ('false near' if n else 'false') if b in C else 'none'
cs=['right','near','none','ill','false near','false']
for j in ('known64','known32','knownbig'):
    R={v:rd(j,v) for v in [base]+vs}
    for resc in ('true','false'):
        ks=[k for k in R[base] if k[1].endswith('resc='+resc)]; print(j,'rescale',resc,len(ks))
        for v in [base]+vs:
            c={k:cls(w(R[v][k][0]),R[v][k][1]) for k in ks}; b={k:cls(w(R[base][k][0]),R[base][k][1]) for k in ks}; n=Counter(c.values())
            wrong=('ill','false near','false')
            I=[sum(it(R[v][k][0]) for k in ks if (R[v][k][1]=='Optimal')==o) for o in (True,False)]
            print('  %-12s'%v,' '.join('%s %-5d'%(x,n[x]) for x in cs),'lost',sum(b[k]=='right'!=c[k] for k in ks),'new wrong',sum(c[k] in wrong and b[k] not in wrong for k in ks),'iterations',I)
