# usage: python3 -I add_timers.py SOURCE_DIR: add timers to a copy of the solver sources
# The timers of a phase include those inside it. Calls of cone oracles are counted in the innermost phase
import glob, os, re, sys

src = os.path.join(sys.argv[1], "src", "Solvers")
oracles = """load_point load_dual_point reset_data is_feas is_dual_feas grad hess inv_hess hess_prod! hess_prod_slow!
inv_hess_prod! sqrt_hess_prod! inv_sqrt_hess_prod! dder3 get_proxsqr check_numerics""".split()
phases = """rest rescale initx inity loadsys upsys upfact uprhs getdir search solve constsolve residual tri iterations""".split()

module = """module Timers
import Hypatia.Cones
const ON = Ref(false)
const PHASES = %s
const ORACLES = %s
const PHASE = Ref(1)
const NS = zeros(Int, length(PHASES))
const CALLS = zeros(Int, length(PHASES))
const CONE_NS = zeros(Int, length(ORACLES), length(PHASES))
const CONE_CALLS = zeros(Int, length(ORACLES), length(PHASES))
reset() = (PHASE[] = 1; foreach(a -> fill!(a, 0), (NS, CALLS, CONE_NS, CONE_CALLS)))
macro phase(name, ex)
    i = findfirst(==(string(name)), PHASES)
    return quote
        local old = PHASE[]
        PHASE[] = $i
        local t0 = time_ns()
        $(esc(ex))
        local ns = Int(time_ns() - t0)
        PHASE[] = old
        NS[$i] += ns
        CALLS[$i] += 1
        ns / 1e9
    end
end
for (i, f) in enumerate(ORACLES)
    f = Symbol(f)
    @eval function $f(args::Vararg{Any, N}) where {N}
        ON[] || return Cones.$f(args...)
        t0 = time_ns()
        out = Cones.$f(args...)
        CONE_NS[$i, PHASE[]] += Int(time_ns() - t0)
        CONE_CALLS[$i, PHASE[]] += 1
        return out
    end
end
end

""" % (repr(phases).replace("'", '"'), repr(oracles).replace("'", '"'))

count = {}
def sub(pattern, new, text, name):
    text, k = re.subn(pattern, new, text)
    count[name] = count.get(name, 0) + k
    return text

for path in glob.glob(src + "/**/*.jl", recursive=True):
    s = open(path).read()
    for name in ("rescale", "initx", "inity", "loadsys", "upsys", "upfact", "uprhs", "getdir", "search"):
        s = sub(r"(solver\.time_%s\s*\+?=\s*)@elapsed" % name, r"\1Timers.@phase %s" % name, s, name)
    s = sub(r"\bCones\.(%s)(?![A-Za-z0-9_!])" % "|".join(map(re.escape, sorted(oracles, key=len, reverse=True))), r"Timers.\1", s, "oracles")
    s = sub(r"(?m)^(\s*)(stop_status = run_iterations\(solver\))$", r"\1Timers.@phase iterations \2", s, "iterations")
    if path.endswith("refinement.jl"):
        s = sub(r"(?m)^(\s*)(solve_system\(.*\))$", r"\1Timers.@phase solve \2", s, "solve")
        s = sub(r"(?m)^(\s*)(apply_lhs\(stepper, solver\))$", r"\1Timers.@phase residual \2", s, "residual")
    s = sub(r"(?m)^(\s*)(solve_subsystem3\(syssolver, solver, syssolver\.sol_const, (?:syssolver\.)?rhs_const\))$", r"\1Timers.@phase constsolve \2", s, "constsolve")
    s = sub(r"(?m)^(\s*)(solve_blocks\(syssolver\.block_solver, .*\)|ldiv!\(.*syssolver\.fact, .*\))$", r"\1Timers.@phase tri \2", s, "tri")
    if path.endswith("Solvers.jl"):
        at = s.index("import Hypatia.Cones\n") + len("import Hypatia.Cones\n")
        s = s[:at] + module + s[at:]
    open(path, "w").write(s)
print(sys.argv[1], count)
missing = [p for p in phases[1:] if not count.get(p)]
assert not missing and count["oracles"] > 20, missing
