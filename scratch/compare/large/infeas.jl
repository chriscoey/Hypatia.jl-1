# infeasible and unbounded random LPs with (b, h) times f or c times g
include("common.jl")
function pinf(seed); rng = MersenneTwister(seed); (n, p) = (10, 4); y = randn(rng, p); A = randn(rng, p, n); z = rand(rng, n); A[1, :] = (z - A[2:end, :]' * y[2:end]) / y[1]; b = randn(rng, p); b[1] = (-1 - dot(b[2:end], y[2:end])) / y[1]; return M(randn(rng, n), A, b, -Id(n), zeros(n), (nn(n),)); end # A'y = z > 0, b'y = -1
function dinf(seed); rng = MersenneTwister(seed); (n, p) = (10, 4); d = rand(rng, n); A = randn(rng, p, n); A -= A * d * d' / dot(d, d); c = randn(rng, n); c -= (dot(c, d) + 1) * d / dot(d, d); return M(c, A, A * rand(rng, n), -Id(n), zeros(n), (nn(n),)); end
for (nm, mk, mode, expected) in (("primal inf, b f", pinf, 1, "PrimalInfeasible"), ("primal inf, c g", pinf, 2, "PrimalInfeasible"),
        ("dual inf, c g", dinf, 2, "DualInfeasible"), ("dual inf, b f", dinf, 1, "DualInfeasible")), f in 10.0 .^ (-10:2:10), k in 1:30
    m = mk(k)
    run("infeas", "$nm $f $k", M(mode == 2 ? f * m.c : m.c, m.A, mode == 1 ? f * m.b : m.b, m.G, m.h, m.cones); expected)
end
