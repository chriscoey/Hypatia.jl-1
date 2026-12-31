# LPs and cone models with large data, big-M models, and infeasible and unbounded ones
using Hypatia, LinearAlgebra, Random, SparseArrays
import Hypatia: Solvers, Cones, Models; const S = Solvers; const T = Float64
include(joinpath(@__DIR__, "..", "row.jl"))
struct M; c; A; b; G; h; cones; end
function solve(m::M, F = T; opts...)
    s = S.Solver{F}(; verbose = false, opts...)
    S.load(s, Models.Model{F}(F.(m.c), F.(m.A), F.(m.b), F.(m.G), F.(m.h), Cones.Cone{F}[k(F) for k in m.cones]))
    S.solve(s)
    LAST[] = (s, nothing)
    st = string(S.get_status(s)); it = S.get_num_iters(s)
    S.has_result(s) || return (; st, it, p = F(NaN), d = F(NaN))
    return (; st, it, p = S.get_primal_obj(s), d = S.get_dual_obj(s))
end
# value in 256 bits, or nothing
truth(m::M) = (r = solve(m, BigFloat); r.st == "Optimal" ? r.p : nothing)
# solve and write a row; v is the known optimal value, `expected` the status of the model
function run(set, id, m::M; v = nothing, expected = "Optimal", opts...)
    occursin(ONLY, id) || return
    r = try
        solve(m; opts...)
    catch err
        println(id, ": ", first(sprint(showerror, err), 200))
        (; st = "ERROR", it = 0, p = NaN, d = NaN)
    end
    err = v === nothing || r.st == "ERROR" ? nothing : errtol(r.p, r.d, v)
    row(set, id, r.st, r.it, r.p, r.d, err, classify(r.st, expected))
end
nn(q) = (F = T) -> Cones.Nonnegative{F}(q)
const SYS = (S.QRCholDenseSystemSolver{T}, S.SymIndefDenseSystemSolver{T})
Id(n) = Matrix{T}(I, n, n)
