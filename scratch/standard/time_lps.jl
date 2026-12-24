# random sparse and dense LPs at two sizes, with and without equalities, solvable because the
# data come from interior points: status, iterations, fastest of three solves, peak memory
#   julia --project=<env> time_lps.jl [small]
using LinearAlgebra, SparseArrays, Printf, Random
import Hypatia
import Hypatia.Cones
import Hypatia.Solvers
println("Hypatia at ", pathof(Hypatia), ", BLAS threads ", BLAS.get_num_threads())

function lp(n, p, q, density)
    Random.seed!(1)
    random(m) = (density == 1 ? randn(m, n) : sprandn(m, n, density))
    # bounds on all variables, so that the sparse G has full column rank
    G = [Matrix(-1.0I, n, n); random(q - n)]
    density == 1 || (G = sparse(G))
    A = random(p)
    (x, y, s, z) = (randn(n), randn(p), rand(q) .+ 0.1, rand(q) .+ 0.1)
    cones = Cones.Cone{Float64}[Cones.Nonnegative{Float64}(q)]
    return Hypatia.Models.Model{Float64}(-G' * z - A' * y, A, A * x, G, G * x + s, cones)
end

function solve(model)
    solver = Solvers.Solver{Float64}(verbose = false)
    Solvers.load(solver, model)
    Solvers.solve(solver)
    return solver
end

sizes = ("small" in ARGS ? ((60, 20, 120),) : ((1000, 300, 2000), (3000, 1000, 6000)))
solve(lp(20, 5, 40, 0.1)); solve(lp(20, 5, 40, 1)); solve(lp(20, 0, 40, 0.1)); solve(lp(20, 0, 40, 1))
const PART = split(get(ENV, "LP_PART", "all"), ",") # size and equalities
for (n, p, q) in sizes, eqs in (0, p), density in (1e-3, 1e-2, 0.04, 1)
    (PART == ["all"] || PART == [string(n), eqs == 0 ? "no" : "yes"]) || continue
    model = lp(n, eqs, q, density)
    solvers = [(GC.gc(); solve(model)) for _ in 1:3]
    s = argmin(s -> s.solve_time, solvers)
    @printf("n %5d p %5d q %5d density %5.3f %-14s iterations %3d time %8.3f (directions %.3f, factorization %.3f) peak memory %.2f GB\n",
        n, eqs, q, density, s.status, s.num_iters, s.solve_time, s.time_getdir, s.time_upsys, Sys.maxrss() / 2^30)
    flush(stdout)
end
