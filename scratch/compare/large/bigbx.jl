# LPs min c'x, A x = b, x >= 0 with b times f
include("common.jl")
function lp(seed, f); rng = MersenneTwister(seed); (n, p) = (10, 4); A = Float64.(rand(rng, 0:3, p, n)); x0 = rand(rng, n); c = rand(rng, n); return M(c, A, f * A * x0, -Id(n), zeros(n), (nn(n),)); end
vs = [truth(lp(k, 1.0)) for k in 1:100]
for sys in SYS, f in (1.0, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e10), k in 1:100
    run("largeb", "$(nameof(sys)) $f $k", lp(k, f); v = vs[k] === nothing ? nothing : f * vs[k], syssolver = sys())
end
