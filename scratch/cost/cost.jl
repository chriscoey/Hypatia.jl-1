# times of the default solver on dense LPs in the form A x = b, x >= 0; the best of 3 solves
import Hypatia
using LinearAlgebra, Random, Printf
const S = Hypatia.Solvers
const C = Hypatia.Cones
const T = Float64
function go(n, p; N = 3)
    rng = MersenneTwister(1)
    A = randn(rng, p, n)
    x = rand(rng, n)
    c = rand(rng, n)
    ts = map(1:N) do _
        cones = C.Cone{T}[C.Nonnegative{T}(n)]
        m = Hypatia.Models.Model{T}(copy(c), copy(A), A * x, -Matrix{T}(I, n, n), zeros(n), cones)
        s = S.Solver{T}(; verbose = false)
        S.load(s, m)
        a = @allocated S.solve(s)
        setup = s.time_loadsys + s.time_initx + s.time_inity + s.time_rescale
        return (s.solve_time, setup, s.time_upsys, s.time_getdir, s.time_search, s.num_iters, string(s.status), a / 1e6)
    end
    @printf("n %d p %d  total %.2f s, setup %.2f, matrix %.2f, directions %.2f, search %.2f, %d iterations %s, allocated %.0f MB\n", n, p, argmin(first, ts)...)
    flush(stdout)
end
go(50, 20)
go(2000, 200)
go(2000, 600)
go(2000, 800)
go(2000, 900)
go(2000, 980)
go(2000, 1700)
