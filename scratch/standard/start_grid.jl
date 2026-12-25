# iterations over a grid of sizes of the initial s and z
using LinearAlgebra
import Random: MersenneTwister, randperm
include(joinpath(@__DIR__, "../../examples/Examples.jl"))
import Hypatia
using Main.Examples
const Cones = Hypatia.Cones; const Models = Hypatia.Models; const Solvers = Hypatia.Solvers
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

const GRID = [(0.0, 0.0); vec([(a, b) for a in (0.1, 1.0, 10.0, 100.0), b in (0.01, 0.1, 1.0, 10.0)])]
short(s) = first(string(s), 6)
function grid(name, solve)
    Solvers.START_SIZES[] = (1.0, 1.0); solve(true)
    for g in GRID
        Solvers.START_SIZES[] = g
        r = try solve(false) catch e; (string(typeof(e)), 0, NaN) end
        u = Solvers.USED_SIZES[]
        println("GRID,", join((name, g..., round.(u, sigdigits = 3)..., r...), ","))
    end
    flush(stdout)
end
if ENV["PART"] == "random"
    kinds = ["exp" => () -> Cones.HypoPerLog{T}(3), "soc" => () -> Cones.EpiNormEucl{T}(3),
        "pow" => () -> Cones.GeneralizedPower{T}([0.3, 0.7], 1), "psd" => () -> Cones.PosSemidefTri{T, T}(6)]
    models = Pair{String, Function}[]
    for K in (10, 100, 1000, 10000), (kind, make) in kinds; push!(models, "$kind-$K" => () -> random_cones(make, K, 1)); end
    for q in (100, 10000, 1000000); push!(models, "lp-$q" => () -> lp(q, 1)); end
    for K in (10, 100, 1000); push!(models, "expvars-$K" => () -> exps(K, 1)); end
    for (name, build) in models
        data = build()
        grid(name, function (quick)
            solver = Solvers.Solver{T}(; verbose = false, iter_limit = (quick ? 2 : 500))
            Solvers.load(solver, Models.Model{T}(deepcopy(data)...)); Solvers.solve(solver)
            return (solver.status, solver.num_iters, round(solver.solve_time, digits = 2))
        end)
    end
else
    test_insts = Examples.get_test_instances()
    insts = Examples.include(joinpath(@__DIR__, "../../benchmarks/standard/instances.jl"))
    for i in parse.(Int, split(ENV["INSTANCES"]))
        (model_type, example, inst) = insts[i]
        ex_type = first(test_insts[model_type][example]){Float64}
        grid("$i-$example", function (quick)
            r = Examples.run_instance(ex_type, inst...; default_options = (verbose = false, iter_limit = (quick ? 2 : 500), time_limit = 60, reduce = false), test = false, verbose = false)
            return (r.status, r.iters, round(r.solve_time, digits = 2))
        end)
    end
end
