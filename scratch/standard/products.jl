# G * x and G' * z with dense and sparse G of different densities
using LinearAlgebra, SparseArrays, Random
BLAS.set_num_threads(parse(Int, ENV["OPENBLAS_NUM_THREADS"]))
function best(f, secs)
    f(); t = Inf; stop = time() + secs
    while time() < stop
        t = min(t, @elapsed f())
    end
    return t
end
rng = Xoshiro(1)
for (q, n) in ((40, 20), (200, 100), (1000, 500), (4000, 2000), (8000, 4000)), density in (0.01, 0.05, 0.1, 0.2, 0.4)
    S = sprand(rng, q, n, density); D = Matrix(S)
    (x, z) = (randn(rng, n), randn(rng, q)); (gx, gz) = (zeros(q), zeros(n))
    f(M) = (mul!(gx, M, x, -1, true); mul!(gz, M', z, true, true))
    (td, ts) = (best(() -> f(D), 0.7), best(() -> f(S), 0.7))
    println(join(("PROD", q, n, density, BLAS.get_num_threads(), round(1e6 * td, sigdigits = 4), round(1e6 * ts, sigdigits = 4), round(ts / td, digits = 3)), ","))
end
