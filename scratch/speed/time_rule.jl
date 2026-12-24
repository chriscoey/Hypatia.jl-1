# the constant in the rule for skipping the zero columns of a cone (skip_zero_cols in qrchol.jl):
# time to assemble the LHS for blocks of q rows with m of n columns nonzero, for cones with and
# without a square root, using only these columns ("own") and all columns ("all"). With the
# environment of master, which has no rule, the time of master. rule_table.jl compares them.
#   julia --project=<env> time_rule.jl <rows.csv> [small]
using LinearAlgebra, Printf, Random
import Hypatia
import Hypatia.Cones
import Hypatia.Solvers
println("Hypatia at ", pathof(Hypatia), ", BLAS threads ", BLAS.get_num_threads())
const HAS_RULE = isdefined(Solvers, :skip_zero_cols)
const USE_OWN = Ref(true)
const USE_SQRT = Ref(true)
HAS_RULE && @eval Solvers skip_zero_cols(::Int, ::Int, ::Int, ::Bool) = $USE_OWN[]
for C in (Cones.Nonnegative, Cones.EpiNormEucl)
    @eval Cones.use_sqrt_hess_oracles(::Int, ::$C) = USE_SQRT[]
end

function assembly_time(C, q, m, n)
    Random.seed!(1)
    K = max(cld(n, m), 1 + div(2000, q)) # cones, so that every column is used
    G = zeros(q * K, n)
    for k in 1:K
        cols = mod1.((k - 1) * m .+ (1:m), n)
        G[(k - 1) * q .+ (1:q), cols] = randn(q, m)
    end
    cones = Cones.Cone{Float64}[C{Float64}(q) for _ in 1:K]
    model = Hypatia.Models.Model{Float64}(zeros(n), zeros(0, n), Float64[], G, zeros(q * K), cones)
    solver = Solvers.Solver{Float64}(verbose = false, iter_limit = 0, rescale = false)
    Solvers.load(solver, model)
    Solvers.solve(solver)
    syssolver = solver.syssolver
    (best, start, num) = (Inf, time(), 0)
    while num < 5 || (num < 30 && time() - start < 3)
        solver.time_upfact = 0
        t = @elapsed Solvers.update_lhs_fact(syssolver, solver)
        best = min(best, t - solver.time_upfact) # without the factorization
        num += 1
    end
    return best / K
end

small = ("small" in ARGS)
open(ARGS[1], "a") do io
    for n in (small ? (60,) : (200, 1000)), q in (1, 3, 10, 50, 200), f in (0.3, 0.5, 0.7, 0.85, 0.95), has_root in (true, false), C in (Cones.Nonnegative, Cones.EpiNormEucl)
        (q == 1 && C != Cones.Nonnegative) && continue
        USE_SQRT[] = has_root
        m = round(Int, f * n)
        for way in (HAS_RULE ? ("own", "all") : ("master",))
            USE_OWN[] = (way == "own")
            @printf(io, "%s,%s,%d,%d,%d,%s,%.4e\n", nameof(C), has_root, q, m, n, way, assembly_time(C, q, m, n))
            flush(io)
        end
    end
end
