# the jobs of the workflow, from commits.txt
import json

SETS = "families large1 large2 accuracy1 accuracy2 known1 known2 known3 known4 examples1 examples2 examples3 examples4 examples5 examples6".split()
jobs = []
for l in open("scratch/compare/commits.txt"):
    a = l.split()
    if a and a[0] != "#":
        jobs += [{"name": a[0], "sha": a[1], "set": s} for s in SETS if len(a) < 3 or s.rstrip("123456") in a[2].split(",")]
print("jobs=" + json.dumps(jobs))
