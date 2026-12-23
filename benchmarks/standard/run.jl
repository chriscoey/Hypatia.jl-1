#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
run the standard set; see README.md

usage: julia --project=examples benchmarks/standard/run.jl [results.csv]
=#

using Test
import DataFrames
import CSV
import Hypatia

include(joinpath(@__DIR__, "../../examples/Examples.jl"))
using Main.Examples

results_path = if isempty(ARGS)
    joinpath(mkpath(joinpath(@__DIR__, "raw")), "bench.csv")
else
    ARGS[1]
end

# every instance has the same options, so no tolerance is relaxed
default_options = (verbose = false, iter_limit = 1000, time_limit = 1800)

test_insts = Examples.get_test_instances()
insts = Examples.include(joinpath(@__DIR__, "instances.jl"))
perf = Examples.setup_benchmark_dataframe()
CSV.write(results_path, perf)

for (inst_num, (model_type, example, inst)) in enumerate(insts)
    println("$inst_num of $(length(insts)): $model_type $example $inst")
    ex_type = first(test_insts[model_type][example])
    # the first run compiles, and the second is recorded, also if it fails
    run_perf = nothing
    for _ in 1:2
        run_perf = try
            Examples.run_instance(
                ex_type{Float64},
                inst...;
                default_options,
                test = false,
                verbose = false,
            )
        catch err
            err isa InterruptException && rethrow()
            (; script_status = sprint(showerror, err))
        end
    end
    info = (;
        example,
        model_type,
        inst_set = "standard",
        inst_num,
        inst_data = inst[1],
        extender = length(inst) > 1 ? string(inst[2]) : missing,
        real_T = Float64,
        solver = "Hypatia",
    )
    Examples.write_perf(perf, results_path, (; info..., run_perf...))
end
