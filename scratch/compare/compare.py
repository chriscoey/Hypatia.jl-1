# compare the solves of the base (first folder) and the candidate (second folder)
import collections, glob, os, sys
def read(f):
    return {tuple(x.strip() for x in l.split("|")[:2]): l.split("|")[2].strip() for l in open(f)}
total = threw = same = 0
other = []
ends = collections.Counter()
for f in sorted(glob.glob(sys.argv[1] + "/*.txt")):
    (a, b) = (read(f), read(os.path.join(sys.argv[2], os.path.basename(f))))
    assert a.keys() == b.keys()
    for k in a:
        total += 1
        if a[k].startswith("THROW"):
            threw += 1
            ends[b[k].split()[0]] += 1
        elif a[k] == b[k]:
            same += 1
        else:
            other.append((os.path.basename(f), k, a[k], b[k]))
print("solves", total, "| threw on base", threw, "| same status, iterations and point", same, "| other differences", len(other))
print("solves that threw on base end with", dict(ends))
for o in other[:50]:
    print(o)
sys.exit(1 if other or ends["THROW"] else 0)
