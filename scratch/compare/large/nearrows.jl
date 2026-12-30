# LPs min c'x, A x = b, x >= 0 whose first two rows are nearly parallel: A[2, :] = A[1, :] + d g
include("common.jl")
rng = MersenneTwister(1)
for k in 1:40
    A = randn(rng, 5, 15); A[2, :] = A[1, :] + 1e-10 * randn(rng, 15)
    m = M(A' * randn(rng, 5) + rand(rng, 15) .+ 0.1, A, A * (rand(rng, 15) .+ 0.1), -Id(15), zeros(15), (nn(15),)); v = truth(m)
    for sys in SYS, rescale in (true, false)
        run("nearrows", "$(nameof(sys)) rescale $rescale $k", m; v, rescale, syssolver = sys())
    end
end
