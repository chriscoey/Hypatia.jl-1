# usage: drive.py MODELDIR OUT ENV_HYPATIA ENV_OTHER PART NPARTS
# solves the models of one part, all configurations of a model one after the other
import os, sys, subprocess, select, time, re

HERE = os.path.dirname(os.path.abspath(__file__))
modeldir, out_path, env_h, env_o = sys.argv[1:5]
part, nparts = int(sys.argv[5]), int(sys.argv[6])
models = [l.rstrip("\n").split("|") for l in open(os.path.join(HERE, "models.txt"))]
# lib, family, name, n, p, q, cones, sha256
only = os.environ.get("ONLY")
if only:
    models = [m for m in models if m[2] in only.split(",")]
size = lambda m: int(m[3]) + int(m[4]) + int(m[5])
smallest = {}
for m in sorted((l.rstrip("\n").split("|") for l in open(os.path.join(HERE, "models.txt"))), key=size):
    smallest.setdefault(m[6], m)
warm = ["%s:%s:%s" % (m[0], m[2], m[6]) for m in smallest.values()]
# deal the models by size, so that the parts take similar times
mine = sorted(models, key=size)[part::nparts]
julia = os.environ.get("JULIA", "julia").split()
env = dict(os.environ, OPENBLAS_NUM_THREADS="1", JULIA_NUM_THREADS="1")
out = open(out_path, "a", buffering=1)
workers = {}


def read(p, sec):
    end = time.time() + sec
    buf = workers[p]["buf"]
    fd = workers[p]["p"].stdout.fileno()
    while True:
        while b"\n" in buf:
            line, _, buf = buf.partition(b"\n")
            workers[p]["buf"] = buf
            line = line.decode(errors="replace")
            if line.startswith(("ROW", "READY")):
                return line
        if time.time() > end:
            return "KILLED"
        if select.select([fd], [], [], 5)[0]:
            chunk = os.read(fd, 65536)
            if not chunk:
                return "DEAD"
            buf += chunk


def worker(family):
    w = workers.get(family)
    if w is None or w["p"].poll() is not None:
        proj = env_h if family == "hypatia" else env_o
        cmd = julia + ["--startup-file=no", "--project=" + proj, os.path.join(HERE, "worker.jl"), modeldir, family] + warm
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
        if os.path.exists("/proc/%d/oom_score_adj" % p.pid):
            # if memory runs out, the solver is stopped and not the runner
            open("/proc/%d/oom_score_adj" % p.pid, "w").write("1000")
        workers[family] = {"p": p, "buf": b""}
        line = read(family, 1800)
        print(family, line, flush=True)
    return workers[family]["p"]


def stop(family):
    w = workers.pop(family, None)
    if w:
        w["p"].kill()
        w["p"].wait()


for i, m in enumerate(mine):
    lib, name, cones = m[0], m[2], m[6]
    configs = [("hypatia", c) for c in ("hd8", "hs8", "hddef", "hsdef")] + [("other", "clarabel")]
    if not re.search("PosSemidef|Power", cones):
        configs.append(("other", "ecos"))
    k = i % len(configs)  # the order of the solvers changes from model to model
    for family, config in configs[k:] + configs[:k]:
        other = "other" if family == "hypatia" else "hypatia"
        if size(m) > 20000:  # memory for large models
            stop(other)
        p = worker(family)
        start = time.time()
        try:
            p.stdin.write(("%s %s %s\n" % (lib, name, config)).encode())
            p.stdin.flush()
            line = read(family, 120 + 600)
        except BrokenPipeError:
            line = "DEAD"
        if not line.startswith("ROW"):
            code = p.poll()
            stop(family)
            line = "\t".join(["ROW", lib, name, config, "status=" + line, "raw=exit %s after %d s" % (code, time.time() - start)])
        print(line, file=out)
        print(line[:200].replace("\t", " "), flush=True)
    for family in list(workers):
        # free memory after a large model
        if size(m) > 20000:
            stop(family)
for family in list(workers):
    stop(family)
