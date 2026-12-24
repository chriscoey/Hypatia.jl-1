include(joinpath(@__DIR__, "study.jl"))
wanted = split(ENV["VARIANTS"])
models = Pair{String, Any}[]
for q in (100, 500, 2000), seed in 11:13
    push!(models, "lpd-50-$q-s$seed" => lpdual(Float64, 50, q, seed, 1))
end
for seed in 11:14
    push!(models, "lp-40-200-s$seed" => lp(Float64, 40, 200, seed, 1))
    push!(models, "socs-30-s$seed" => socs(Float64, 30, seed))
    push!(models, "exps-60-s$seed" => exps(Float64, 60, seed))
    push!(models, "psds-20x5-s$seed" => psds(Float64, 20, 5, seed))
    push!(models, "psd-1x20-s$seed" => psds(Float64, 1, 20, seed))
    push!(models, "relent-60-s$seed" => relent(Float64, 60, seed))
end
for (name, m) in models, (v, opts) in VARIANTS
    v in wanted || continue
    solver = run_model(m, opts)
    row(name, v, solver, obj_err(m, solver))
end
