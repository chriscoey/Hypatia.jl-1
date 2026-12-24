# K6: growth of the iterations with the number of rows or cones
include(joinpath(@__DIR__, "study.jl"))
wanted = split(ENV["VARIANTS"])
models = Pair{String, Any}[]
for q in (100, 1000, 10000, 100000), seed in 51:53
    push!(models, "lpd-20-$q-s$seed" => () -> lpdual(Float64, 20, q, seed, 1))
end
for K in (10, 100, 1000), seed in 51:53
    push!(models, "psds-$(K)x3-s$seed" => () -> psds(Float64, K, 3, seed))
    push!(models, "exps-$K-s$seed" => () -> exps(Float64, K, seed))
end
for (name, build) in models
    m = build()
    for (v, opts) in VARIANTS
        v in wanted || continue
        solver = run_model(m, opts; time_limit = 200)
        row(name, v, solver, obj_err(m, solver))
    end
end
