# statuses of small examples and tests if each nonzero entry is changed by a relative 1e-13, 200 times: do they depend on rounding?
using LinearAlgebra, Random, Logging
import Hypatia
const S = Hypatia.Solvers; const C = Hypatia.Cones; T = Float64; Logging.disable_logging(Logging.Error)
rt2 = sqrt(2.0); nn(k) = C.Nonnegative{T}(k); psd(k) = C.PosSemidefTri{T, T}(k)
function run(name, c, G, h, cone; options...)
    Random.seed!(1); res = Tuple{String, Int}[]; n = length(c); p(v) = v .* (1 .+ 1e-13 .* randn(size(v)))
    for i in 0:200
        q = (i == 0 ? identity : p)
        s = S.Solver{T}(; verbose = false, options...)
        S.load(s, Hypatia.Models.Model{T}(q(c), zeros(T, 0, n), T[], q(G), q(h), C.Cone{T}[cone])); S.solve(s); push!(res, (string(s.status), s.num_iters))
    end
    st = first.(res); print("RESULT ", rpad(name, 40), " unchanged ", res[1], " | ")
    for u in unique(st); its = [r[2] for r in res if r[1] == u]; print(u, " ", length(its), " (", minimum(its), " to ", maximum(its), ")  "); end
    println()
end
for resc in (true, false)
    run("weak SDP rescale=$resc", T[0], T[-1; 0; 0;;], T[0, rt2, 0], psd(3); rescale = resc)
    run("gap SDP rescale=$resc", T[1, 0], T[0 0; -rt2 0; 0 -1; 0 0; 0 0; -1 0], T[0, 0, 0, 0, 0, 1], psd(6); rescale = resc)
    M = 2.0^8
    run("LP M = 2^8, tol_illposed = 1e-2 resc=$resc", T[-1, 0], T[1 -M; 0 1; -1 0], T[0, M, 0], nn(3); rescale = resc, tol_illposed = 1e-2)
end
run("LP M = 2^20, rescale=false", T[-1, 0], T[1 -2.0^20; 0 1; -1 0], T[0, 2.0^20, 0], nn(3); rescale = false)
for c in (1e8, 1e9, 1e10, 1e11, 1e12), a in (1e-4, 1e-5, 1e-6, 1e-7), resc in (true, false)
    run("max $c x, $a x <= $a, x <= 2 resc=$resc", T[-c], T[a; 1;;], T[a, 2], nn(2); rescale = resc)
end
