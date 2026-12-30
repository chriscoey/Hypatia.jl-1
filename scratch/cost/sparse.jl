# sparse G without equalities, use_dense_model = false: time, memory and iterations of each form; k = q - n
import Hypatia
using LinearAlgebra, SparseArrays, Random, Printf
const S = Hypatia.Solvers
const C = Hypatia.Cones
const T = Float64
const HAS_FORMS = applicable(Core.kwcall, (; use_dual_form = true), S.QRCholDenseSystemSolver{T})
function go(n, k, soc, dual)
    rng = MersenneTwister(1)
    q = n + k
    G = [sparse(-1.0I, n, n); sprandn(rng, k, n, 5 / n)]
    if soc
        d = div(q, 100)
        cones = C.Cone{T}[C.EpiNormEucl{T}(d) for _ in 1:100]
        w = T[mod(i, d) == 1 for i in 1:q]
        h = G * rand(rng, n) + 10 * w
        c = -G' * w
    else
        cones = C.Cone{T}[C.Nonnegative{T}(q)]
        h = G * rand(rng, n) + rand(rng, q)
        c = -G' * rand(rng, q)
    end
    syssolver = HAS_FORMS ? S.QRCholDenseSystemSolver{T}(; use_dual_form = dual) : S.QRCholDenseSystemSolver{T}()
    s = S.Solver{T}(; verbose = false, use_dense_model = false, syssolver)
    S.load(s, Hypatia.Models.Model{T}(c, spzeros(0, n), T[], G, h, cones))
    a = @allocated S.solve(s)
    U = s.syssolver.GQ2
    @printf("n %d k %d %s dual %s: %s, %d iterations, %.2f s, setup %.2f, allocated %.0f MB, entries of G %d, of the basis %d, its density %.2f\n", n, k, soc ? "soc" : "lp", HAS_FORMS && dual, S.get_status(s), s.num_iters, s.solve_time, s.time_loadsys + s.time_initx, a / 1e6, nnz(G), count(!iszero, U), count(!iszero, U) / length(U))
    flush(stdout)
end
const FORMS = (HAS_FORMS ? (true, false) : (false,))
for soc in (false, true), dual in FORMS
    go(100, 100, soc, dual)
end
for k in (100, 500, 900), soc in (false, true), dual in FORMS
    go(1000, k, soc, dual)
end
