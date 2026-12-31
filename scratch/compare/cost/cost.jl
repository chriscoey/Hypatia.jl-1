# one cone of dimension 100 000, minimize the norm of A x - b: time and (on macOS) instructions per iteration of whole solves
# usage: cost.jl [repeats]
import Hypatia
using LinearAlgebra, Random, Printf
const S = Hypatia.Solvers
const C = Hypatia.Cones
const BUF = zeros(UInt64, 64)
# instructions of this process so far, or 0 where this is not known
instr() = Sys.isapple() ? (@ccall(proc_pid_rusage(getpid()::Cint, 6::Cint, BUF::Ptr{UInt64})::Cint); Int(BUF[32])) : 0
function model(kind, n; w = 100_000)
    rng = MersenneTwister(1); A = randn(rng, w, n); b = randn(rng, w); T = Float64
    k = (kind == "EpiNormEucl" ? 1 : 2); q = w + k
    G = zeros(q, k + n); for i in 1:k; G[i, i] = -1; end; G[(k + 1):end, (k + 1):end] = -A
    cone = k == 1 ? C.EpiNormEucl{T}(q) : C.GeneralizedPower{T}([0.5, 0.5], w)
    return Hypatia.Models.Model{T}([ones(k); zeros(n)], zeros(0, k + n), T[], G, [zeros(k); -b], C.Cone{T}[cone])
end
function once(kind, n)
    s = S.Solver{Float64}(; verbose = false); S.load(s, model(kind, n)); GC.gc()
    i = instr(); S.solve(s); i = instr() - i
    return (t = s.solve_time / s.num_iters, search = s.time_search / s.num_iters, i = i / s.num_iters, it = s.num_iters, st = string(s.status), v = s.primal_obj)
end
for kind in ("EpiNormEucl", "GeneralizedPower 2,n"), n in (20, 100)
    once(split(kind)[1] == "EpiNormEucl" ? "EpiNormEucl" : kind, 2) # compile
    r = [once(kind, n) for _ in 1:parse(Int, get(ARGS, 1, "5"))]; b = argmin(x -> x.t, r)
    @printf("%-21s n %3d | %.2f ms per iteration, line search %.2f ms | %.4g instructions per iteration | %d iterations %s value %.10g\n", kind, n, 1e3b.t, 1e3b.search, minimum(x -> x.i, r), b.it, b.st, b.v)
    flush(stdout)
end
