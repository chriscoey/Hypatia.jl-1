include("common.jl")
include(joinpath(ENV["REPO"], "examples/Examples.jl"))
using Main.Examples
test_insts = Examples.get_test_instances()
insts = Examples.include(joinpath(@__DIR__, "instances.jl"))
for i in parse.(Int, split(ENV["INSTANCES"])), k in parse.(Int, split(ENV["KS"]))
    (model_type, example, inst) = insts[i]
    ex_type = first(test_insts[model_type][example]){Float64}
    options = (; verbose = false, iter_limit = 1000, time_limit = 1800)
    reset_study(k)
    try
        t = @elapsed r = Examples.run_instance(ex_type, inst...; default_options = options, test = false, verbose = false)
        i == 1 && k == 0 && println(keys(r))
        row("std", "$i-$example", k, r.status, r.iters, get(r, :primal_obj, get(r, :prim_obj, NaN)), get(r, :rel_obj_diff, NaN), t)
    catch err
        println("ERR,std,$ARM,$i-$example,$k,", first(sprint(showerror, err), 200))
    end
end
