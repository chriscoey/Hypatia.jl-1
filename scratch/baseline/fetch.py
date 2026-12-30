# usage: fetch.py SDPLIB_DATA_DIR OUT PART NPARTS: get the model files of one part and check them
import os, sys, shutil, subprocess, hashlib, time

HERE = os.path.dirname(os.path.abspath(__file__))
sdp, out, part, nparts = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
models = [l.rstrip("\n").split("|") for l in open(os.path.join(HERE, "models.txt"))]
size = lambda m: int(m[3]) + int(m[4]) + int(m[5])
smallest = {}
for m in sorted(models, key=size):
    smallest.setdefault(m[6], m)
wanted = {m[2]: m for m in sorted(models, key=size)[part::nparts] + list(smallest.values())}
failed = []
for name, m in wanted.items():
    lib, sha = m[0], m[7]
    p = os.path.join(out, name + (".cbf.gz" if lib == "cblib" else ".dat-s"))
    if lib == "sdplib":
        shutil.copy(os.path.join(sdp, name + ".dat-s"), p)
    else:
        url = "https://cblib.zib.de/download/all/%s.cbf.gz" % name
        subprocess.run(["curl", "-sSfL", "--retry", "8", "--retry-all-errors", "--max-time", "300", "-o", p, url])
        time.sleep(1)
    if not os.path.exists(p) or hashlib.sha256(open(p, "rb").read()).hexdigest() != sha:
        failed.append(name)
print("wanted", len(wanted), "failed", failed)
# a model that is missing is reported as an error by the solves
