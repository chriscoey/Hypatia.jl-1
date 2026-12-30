# usage: drive.py MODELDIR OUT PART NPARTS: solve the models of one part with all versions, one after the other
# environments are in /tmp/env-VERSION
import os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
modeldir, out_path, part, nparts = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
versions = [l.split()[0] for l in open(os.path.join(HERE, "commits.txt"))]
models = [l.rstrip("\n").split("|") for l in open(os.path.join(HERE, "models.txt"))]
if os.environ.get("ONLY"):
    models = [m for m in models if m[2] in os.environ["ONLY"].split(",")]
mine = sorted(models, key=lambda m: int(m[3]) + int(m[4]) + int(m[5]))[part::nparts]
env = dict(os.environ, OPENBLAS_NUM_THREADS="1", JULIA_NUM_THREADS="1")
julia = os.environ.get("JULIA", "julia").split()
limit = os.environ.get("LIMIT", "300")
out = open(out_path, "a", buffering=1)


def solve(m, version, solver):
    path = os.path.join(modeldir, m[2] + (".cbf.gz" if m[0] == "cblib" else ".dat-s"))
    cmd = julia + ["--startup-file=no", "--project=/tmp/env-" + version, os.path.join(HERE, "solve.jl"), path, m[2], version, solver, limit]
    start = time.time()
    # if memory runs out, the solver is stopped and not the runner
    pre = lambda: os.path.exists("/proc/self/oom_score_adj") and open("/proc/self/oom_score_adj", "w").write("1000")
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, env=env, preexec_fn=pre)
    try:
        text = p.communicate(timeout=4 * float(limit) + 600)[0].decode(errors="replace")
        code = p.returncode
    except subprocess.TimeoutExpired:
        p.kill()
        (text, code) = ("", "killed")
    rows = [l for l in text.splitlines() if l.startswith("ROW")]
    line = rows[-1] if rows else "\t".join(["ROW", m[2], version, solver, "error=exit %s after %d s" % (code, time.time() - start)])
    print(line, file=out)
    print(line[:220].replace("\t", " "), flush=True)
    return line


for i, m in enumerate(mine):
    k = i % len(versions)
    order = versions[k:] + versions[:k]  # the order changes from model to model
    lines = {v: solve(m, v, "default") for v in order}
    if "used=SymIndefSparse" in lines.get("choice", ""):
        for v in versions[:3]:
            solve(m, v, "SymIndefSparse")
