include(joinpath(@__DIR__, "study.jl"))
wanted = isempty(get(ENV, "VARIANTS", "")) ? first.(VARIANTS) : split(ENV["VARIANTS"])
models = Pair{String, Any}[]
for (m, n) in ((20, 100), (60, 400)), seed in 1:2, blocks in (1, round(Int, sqrt(n)), n)
    push!(models, "lp-$m-$n-s$seed-b$blocks" => lp(Float64, m, n, seed, blocks))
end
for seed in 1:2
    push!(models, "socs-60-s$seed" => socs(Float64, 60, seed))
    push!(models, "exps-150-s$seed" => exps(Float64, 150, seed))
    push!(models, "psds-40x4-s$seed" => psds(Float64, 40, 4, seed))
    push!(models, "psd-1x25-s$seed" => psds(Float64, 1, 25, seed))
    push!(models, "relent-100-s$seed" => relent(Float64, 100, seed))
end
for M in (1e4, 1e6, 1e8)
    push!(models, "largelp-$M" => large_lp(Float64, M))
    push!(models, "largesoc-$M" => large_soc(Float64, M))
end
for (name, m) in models, (v, opts) in VARIANTS
    v in wanted || continue
    solver = run_model(m, opts)
    row(name, v, solver, obj_err(m, solver))
end
