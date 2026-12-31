# usage: julia noise.jl RUNS NAME:SEED...: classes of a model in both forms, with c changed by relative errors of size 1e-14 in RUNS runs
const ARGS_ = copy(ARGS)
empty!(ARGS)
append!(ARGS, ["1", "0"]) # only the definitions
include(joinpath(@__DIR__, "forms.jl"))
import Random
for a in ARGS_[2:end], dual in (true, false)
    (name, seed) = split(a, ':')
    M = build(String(name), parse(Int, seed))
    c0 = copy(M.c)
    counts = Dict{String, Int}()
    for r in 1:parse(Int, ARGS_[1])
        M.c .= c0 .* (1 .+ 1e-14 .* randn(Random.MersenneTwister(r), length(c0)))
        (C, iters) = solve(M, Solvers.QRCholDenseSystemSolver{Float64}(; use_dual_form = dual))
        (class, why, nums) = judge(M, C)
        key = string(class, " ", C.status, isempty(why) ? "" : " (" * join(why, ";") * ")")
        counts[key] = get(counts, key, 0) + 1
    end
    println("noise ", a, dual ? " dual   " : " primal ", join(["$v $k" for (k, v) in sort(collect(counts); by = last, rev = true)], ", "))
    flush(stdout)
end
