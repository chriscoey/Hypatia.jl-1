# feasible models with K cones and 20 variables, and the models with K variables per cone of the first study
include("common.jl")
const T = Float64
function interior(cone, rng, noise)
    dim = Cones.dimension(cone)
    p = zeros(T, dim)
    while true
        Cones.set_initial_point!(p, cone)
        p .*= exp(2 * randn(rng))
        p .+= noise * norm(p) / sqrt(dim) * randn(rng, dim)
        Cones.reset_data(cone)
        Cones.load_point(cone, p)
        Cones.is_feas(cone) && return copy(p), -copy(Cones.grad(cone))
    end
end
function random_cones(make, K, seed; n = 20)
    rng = MersenneTwister(seed)
    cones = Cones.Cone{T}[make() for _ in 1:K]
    probe = make()
    Cones.setup_data!(probe)
    s = reduce(vcat, [interior(probe, rng, 0.5)[1] for _ in 1:K])
    z = reduce(vcat, [interior(probe, rng, 0.5)[2] for _ in 1:K])
    G = randn(rng, length(s), n)
    x = randn(rng, n)
    return (-G' * z, zeros(0, n), T[], G, G * x + s, cones)
end
function lp(q, seed; n = 20) # known complementary solution
    rng = MersenneTwister(seed)
    G = randn(rng, q, n)
    z = zeros(q)
    active = randperm(rng, q)[1:n]
    z[active] = rand(rng, n) .+ 0.1
    s = rand(rng, q) .+ 0.1
    s[active] .= 0
    return (-G' * z, zeros(0, n), T[], G, G * randn(rng, n) + s, Cones.Cone{T}[Cones.Nonnegative{T}(q)])
end
function split_lp(q, blocks, seed)
    (c, A, b, G, h, _) = lp(q, seed)
    return (c, A, b, G, h, Cones.Cone{T}[Cones.Nonnegative{T}(q ÷ blocks) for _ in 1:blocks])
end
function exps(K, seed)
    rng = MersenneTwister(seed)
    a = 0.5 .+ rand(rng, K)
    G = zeros(3K, 2K)
    h = zeros(3K)
    for k in 1:K
        G[3k - 2, k] = -1
        h[3k - 1] = 1
        G[3k, K + k] = -1
    end
    return ([-ones(K); zeros(K)], [zeros(1, K) a'], [1.0], G, h, Cones.Cone{T}[Cones.HypoPerLog{T}(3) for _ in 1:K])
end
models = Pair{String, Function}[]
for q in (100, 1000, 10000, 100000, 1000000), seed in 1:3
    push!(models, "lp-$q-s$seed" => () -> lp(q, seed))
end
for blocks in (10, 100, 1000), seed in 1:3
    push!(models, "lpsplit-10000in$blocks-s$seed" => () -> split_lp(10000, blocks, seed))
end
kinds = ["exp" => () -> Cones.HypoPerLog{T}(3), "soc" => () -> Cones.EpiNormEucl{T}(3),
    "pow" => () -> Cones.GeneralizedPower{T}([0.3, 0.7], 1), "psd" => () -> Cones.PosSemidefTri{T, T}(6)]
for (kind, make) in kinds, K in (10, 100, 1000, 10000), seed in 1:3
    push!(models, "$kind-$K-s$seed" => () -> random_cones(make, K, seed))
end
for K in (10, 100, 1000), seed in 1:3
    push!(models, "expvars-$K-s$seed" => () -> exps(K, seed))
end
function Solvers.print_iteration_more(stepper::Solvers.CombinedStepper, solver::Solvers.Solver)
    s = stepper.searcher
    mu = (dot(solver.point.z, solver.point.s) + solver.point.tau[] * solver.point.kap[]) / (solver.model.nu + 1)
    r = sort(filter(isfinite, s.proxsqrs), rev = true)
    print("  alpha ", round(stepper.prev_alpha, sigdigits = 3), " r largest ", round.(first(r, 4), digits = 4), " above half ", count(>(0.5), r), " mean ", round(sum(r) / length(r), digits = 4),
        " tau kap ", round(s.taukap_proxsqr, digits = 4), " mu / t ", round(mu / solver.mu, digits = 4))
end
for name in ("soc-10000-s3", "psd-10000-s3", "exp-1000-s1", "psd-1000-s1")
    build = last(models[findfirst(m -> first(m) == name, models)])
    solver = Solvers.Solver{T}(; verbose = true, iter_limit = 60)
    Solvers.load(solver, Models.Model{T}(build()...))
    println("\n==== ", name)
    Solvers.solve(solver)
    println("END ", name, " ", solver.status, " ", solver.num_iters)
end
