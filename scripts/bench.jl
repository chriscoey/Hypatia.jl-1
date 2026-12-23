# whole solves of covered example instances: package, arm A, arm B, interleaved
using LinearAlgebra, SparseArrays, Printf, Random
(tree, shard, nshards) = (ARGS[1], parse(Int, ARGS[2]), parse(Int, ARGS[3]))
include(joinpath(tree, "examples", "Examples.jl"))
const E = Examples
import Hypatia
include("spike.jl")
println("pathof ", pathof(Hypatia), " threads ", BLAS.get_num_threads(), " julia ", VERSION, " cpu ", Sys.cpu_info()[1].model)
const T = Float64
function getmodel(mod, ex_type, inst)
    if mod == "JuMP"
        ext = length(inst) > 1 ? inst[2] : nothing
        mm = E.setup_model(ex_type{T}, inst[1], ext, (; verbose = false), Hypatia.Optimizer)[1]
        o = E.JuMP.backend(mm).optimizer.model
        while !(o isa Hypatia.Optimizer); o = hasproperty(o, :model) ? o.model : o.optimizer; end
        return o.solver.orig_model
    end
    E.Random.seed!(1); return E.build(ex_type{T}(inst[1]...))
end
function run1(m, arm)
    ARM[] = arm; empty!(PLANS); OPS[] = 0.0; NROOT[] = 0
    s = S.Solver{T}(; verbose = false, iter_limit = 250); S.load(s, m); GC.gc(false)
    t = @elapsed S.solve(s)
    return (t, s, OPS[], NROOT[])
end
insts = E.get_test_instances()
for (c, line) in enumerate(eachline(joinpath(@__DIR__, "covered.txt")))
    mod1(c, nshards) == shard || continue
    (mod, ex, set, i, est) = split(line)
    try
        (ty, d) = insts[mod][ex]
        m = getmodel(mod, ty, d[set][parse(Int, i)])
        reps = parse(Float64, est) > 8 ? 1 : 3
        R = Dict(a => Any[] for a in (:master, :A, :B))
        reps > 1 && foreach(a -> run1(deepcopy(m), a), (:master, :A, :B))
        for r in 1:reps, a in (isodd(r) ? (:master, :A, :B) : (:B, :A, :master))
            push!(R[a], run1(deepcopy(m), a))
        end
        b(a) = R[a][argmin(first.(R[a]))]
        (t0, s0, o0, _) = b(:master)
        @printf("BENCH %s %s %s %s red %d t %.4f upsys %.4f it %d %s |", mod, ex, set, i, s0.model.n, t0, s0.time_upsys, s0.num_iters, s0.status)
        for a in (:A, :B)
            (t, s, o, nr) = b(a)
            @printf(" %s %.2fx t %.4f upsys %.4f it %d %s ops %.1fx objdiff %.0e roots %d |", a, t0 / t, t, s.time_upsys, s.num_iters, s.status, o0 / max(o, 1), abs(s.primal_obj - s0.primal_obj) / (1 + abs(s0.primal_obj)), nr)
        end
        println()
    catch err
        println("FAIL $line ", sprint(showerror, err)[1:min(end, 200)])
    end
    flush(stdout)
end
