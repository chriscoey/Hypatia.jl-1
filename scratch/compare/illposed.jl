# usage: illposed.jl <T> <iteration limit> <out>. Small models that are not strictly feasible, and models with a tiny row or a large solution
using LinearAlgebra, Logging
import Hypatia
const S = Hypatia.Solvers; const C = Hypatia.Cones; const Models = Hypatia.Models
println(pathof(Hypatia)); Logging.disable_logging(Logging.Error)
rt2(T) = sqrt(T(2)); psd(T, d) = C.PosSemidefTri{T, T}(d * (d + 1) ÷ 2)
# name, expected, T -> (c, A, b, G, h, cones, dual-cone check)
probs = [
 ("SDP weakly infeasible", :ill, T -> (T[0], zeros(T, 0, 1), T[], T[-1; 0; 0;;], T[0, rt2(T), 0], [psd(T, 2)])),
 ("SDP weakly dual infeasible", :ill, T -> (T[0, -rt2(T), 0], T[1 0 0], T[0] .+ 0, Matrix{T}(-I, 3, 3), zeros(T, 3), [psd(T, 2)])),
 ("SDP duality gap 1 (Ramana)", :ill, T -> (T[1, 0], zeros(T, 0, 2), T[], T[0 0; -rt2(T) 0; 0 -1; 0 0; 0 0; -1 0], T[0, 0, 0, 0, 0, 1], [psd(T, 3)])),
 ("SDP unattained, inf 0", :opt0, T -> (T[1, 0], zeros(T, 0, 2), T[], T[-1 0; 0 0; 0 -1], T[0, rt2(T), 0], [psd(T, 2)])),
 ("SDP no Slater, attained 1", :opt1, T -> (T[1], zeros(T, 0, 1), T[], T[-1; 0; 0;;], T[-1, 0, 0], [psd(T, 2)])),
 ("SOC weakly infeasible", :ill, T -> (T[0], zeros(T, 0, 1), T[], T[-1; -1; 0;;], T[0, 0, 1], [C.EpiNormEucl{T}(3)])),
 ("SOC weakly dual infeasible", :ill, T -> (T[0, 0, -1], T[1 -1 0], T[0], Matrix{T}(-I, 3, 3), zeros(T, 3), [C.EpiNormEucl{T}(3)])),
 ("SOC unattained, inf 0", :opt0, T -> (T[1, -1], zeros(T, 0, 2), T[], T[-1 0; 0 -1; 0 0], T[0, 0, 1], [C.EpiNormEucl{T}(3)])),
 ("RSOC weakly infeasible", :ill, T -> (T[0], zeros(T, 0, 1), T[], T[-1; 0; 0;;], T[0, 0, 1], [C.EpiPerSquare{T}(3)])),
 ("power weakly infeasible", :ill, T -> (T[0], zeros(T, 0, 1), T[], T[-1; 0; 0;;], T[0, 0, 1], [C.GeneralizedPower{T}(T[1, 2] / 3, 1)])),
 ("exp unattained, inf 0", :opt0, T -> (T[1, 0], zeros(T, 0, 2), T[], T[0 -1; 0 0; -1 0], T[0, 1, 0], [C.HypoPerLog{T}(3)])),
 ("exp weakly infeasible", :ill, T -> (T[0], zeros(T, 0, 1), T[], T[-1; 0; 0;;], T[0, 1, 0], [C.HypoPerLog{T}(3)])),
 ("spectral weakly infeasible", :ill, T -> (T[0], zeros(T, 0, 1), T[], T[-1; -1; 0; 0; 0;;], T[0, 0, 1, 0, 0], [C.EpiNormSpectral{T, T}(2, 2)])),
 ("LP optimal 0", :opt0, T -> (T[1], zeros(T, 0, 1), T[], T[-1;;], T[0], [C.Nonnegative{T}(1)])),
]
nn(T, k) = [C.Nonnegative{T}(k)]
for k in (6, 12, 18, 24)
    push!(probs, ("LP row 1e-$k x1 >= 0", :opt1, T -> (ones(T, 4), T[1 2 3 4], T[4], Matrix(-Diagonal(T[T(10)^-k, 1, 1, 1])), zeros(T, 4), nn(T, 4))))
end
for k in (2, 4, 6, 8, 10, 12)
    push!(probs, ("LP min 1e$k x, x >= 1e$k", :opt, T -> (T[T(10)^k], zeros(T, 0, 1), T[], T[-1;;], T[-T(10)^k], nn(T, 1))))
end
for k in 1:8 # maximize x1 with x_i <= 100 x_(i+1): the optimal value is 100^k
    push!(probs, ("LP chain 100^$k", :opt, T -> (T[-1; zeros(k)], zeros(T, 0, k + 1), T[], T[Bidiagonal(ones(k + 1), fill(-100.0, k), :U); -I(k + 1)], T[zeros(k); 1; zeros(k + 1)], nn(T, 2k + 2))))
end
T = getfield(Main, Symbol(ARGS[1])); limit = parse(Int, ARGS[2]); io = open(ARGS[3], "w")
include(joinpath(@__DIR__, "check.jl")); io2 = open(ARGS[end] * ".tsv", "w")
sys = (("default", (;)), (hasfield(S.Solver{T}, :reduce) ? [("noreduce", (; reduce = false))] : [])..., ("symindef", (; syssolver = S.SymIndefDenseSystemSolver{T}())))
for (name, e, f) in probs, resc in (true, false), relax in (1, 10), (sn, kw) in sys
    s = S.Solver{T}(; verbose = false, rescale = resc, default_tol_relax = T(relax), iter_limit = limit, kw...)
    (c, A, b, G, h, K) = f(T)
    mod_ = Models.Model{T}(c, A, b, G, h, C.Cone{T}[K...]); r = try S.load(s, mod_); S.solve(s); "$(s.status) $(s.num_iters)" catch err; "THROW $(typeof(err))" end
    check(io2, "illposed $T | $name resc=$resc relax=$relax $sn", s, r, mod_)
    println(io, "illposed $T | $name resc=$resc relax=$relax $sn | $r | $(e == :ill ? "IllPosed" : "Optimal") | 1 1")
end
close(io); close(io2)
