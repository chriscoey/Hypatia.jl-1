# usage: neardep.jl <T> <out>. Two nearly dependent columns (1, 1, 1) and (1, 1 + d, 1 - d), of which preprocessing drops one if d is below about 1000 eps(T).
#   infeasible: x1 + x2 >= 1, x1 + (1 + d) x2 <= 0, x1 + (1 - d) x2 <= 1/2, where a certificate of the model without the dropped column can have the residual d
#   feasible: only the first two rows, which hold for x = (1 + 1 / d, -1 / d)
using LinearAlgebra, Logging
import Hypatia
const S = Hypatia.Solvers; const C = Hypatia.Cones
println(pathof(Hypatia)); Logging.disable_logging(Logging.Error)
T = getfield(Main, Symbol(ARGS[1])); io = open(ARGS[2], "w"); include(joinpath(@__DIR__, "check.jl")); io2 = open(ARGS[end] * ".tsv", "w")
for d in (T == Float32 ? (3e-6, 1e-5, 3e-5, 1e-4, 1e-3) : (1e-14, 1e-13, 1e-12)), feas in (false, true), pre in (true, false), resc in (true, false)
    (G, h) = ([-1.0 -1; 1 1+d; 1 1-d], [-1, 0, 0.5]); feas && ((G, h) = (G[1:2, :], h[1:2]))
    sys = (pre ? (;) : (; syssolver = S.SymIndefDenseSystemSolver{T}()))
    s = S.Solver{T}(; verbose = false, rescale = resc, iter_limit = 300, preprocess = pre, sys...)
    mod_ = Hypatia.Models.Model{T}(zeros(T, 2), zeros(T, 0, 2), T[], T.(G), T.(h), C.Cone{T}[C.Nonnegative{T}(length(h))])
    out = try S.load(s, mod_); S.solve(s); "$(s.status) $(s.num_iters)" catch err; "THROW_$(typeof(err)) 0" end
    dropped = (isdefined(s, :x_keep_idxs) ? 2 - length(s.x_keep_idxs) : 0)
    key = "$T neardep | $(feas ? "feasible" : "infeasible") d=$d dropped=$dropped | preprocess=$pre rescale=$resc"
    check(io2, key, s, out, mod_); println(io, "$key | $out | $(feas ? "Optimal" : "PrimalInfeasible")")
end
close(io); close(io2)
