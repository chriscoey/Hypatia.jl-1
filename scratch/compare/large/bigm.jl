# feasible LPs min c'x, A x = b, x >= 0 (n 10, p 4) with redundant rows of size M: the value is that of the model without them
include("common.jl")
function base(seed); rng = MersenneTwister(seed); (n, p) = (10, 4); A = randn(rng, p, n); x0 = rand(rng, n); z0 = rand(rng, n); return M(z0 - A' * randn(rng, p), A, A * x0, -Id(n), zeros(n), (nn(n),)); end
adds = (
    "x <= M (h)" => (m, B) -> M(m.c, m.A, m.b, [m.G; Id(10)], [m.h; fill(B, 10)], (nn(20),)),
    "x + t = M, t >= 0 (b)" => (m, B) -> M([m.c; zeros(10)], [m.A zeros(4, 10); Id(10) Id(10)], [m.b; fill(B, 10)], -Id(20), zeros(20), (nn(20),)),
    "one row sum(x) <= M (h)" => (m, B) -> M(m.c, m.A, m.b, [m.G; ones(1, 10)], [m.h; B], (nn(11),)),
    "one row sum(x) + t = M (b)" => (m, B) -> M([m.c; 0], [m.A zeros(4); ones(1, 10) 1], [m.b; B], -Id(11), zeros(11), (nn(11),)),
    "one variable w = M, cost 1e-3 (b)" => (m, B) -> M([m.c; 1e-3], [m.A zeros(4); zeros(1, 10) 1], [m.b; B], -Id(11), zeros(11), (nn(11),)))
vs = [truth(base(k)) for k in 1:30]
for (i, (nm, add)) in enumerate(adds), sys in SYS, B in (1e2, 1e4, 1e6, 1e8, 1e10), k in 1:30
    # the last kind adds cost 1e-3 M
    v = vs[k] === nothing ? nothing : i == 5 ? vs[k] + big(1e-3) * B : vs[k]
    run("bigm", "$nm $(nameof(sys)) $B $k", add(base(k), B); v, syssolver = sys())
end
