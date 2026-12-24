#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
run the standard set; see README.md

usage: julia --project=examples benchmarks/standard/run.jl [results.csv]
=#

import CSV

include(joinpath(@__DIR__, "../../examples/Examples.jl"))
import Hypatia
println("Hypatia at ", pathof(Hypatia))
using Main.Examples

results_path = isempty(ARGS) ? joinpath(@__DIR__, "raw", "bench.csv") : abspath(ARGS[1])
mkpath(dirname(results_path))

# every instance has the same options, so no tolerance is relaxed
default_options = (verbose = false, iter_limit = 1000, time_limit = 1800, (get(ENV, "DUAL_FORM", "") == "true" ? (; use_dual_form = true) : (;))...)

test_insts = Examples.get_test_instances()
insts = Examples.include(joinpath(@__DIR__, "../../benchmarks/standard/instances.jl"))
perf = Examples.setup_benchmark_dataframe()
CSV.write(results_path, perf)

chosen = parse.(Int, split(ENV["INSTANCES"]))
for inst_num in chosen
    (model_type, example, inst) = insts[inst_num]
    println("$inst_num of $(length(insts)): $model_type $example $inst")
    flush(stdout)
    ex_type = first(test_insts[model_type][example]){Float64}
    function solve(options)
        if get(ENV, "SUM_PROX", "") == "true"
            stepper = Hypatia.Solvers.CombinedStepper{Float64}(; use_max_prox = false)
            options = (; options..., stepper)
        end
        return Examples.run_instance(
            ex_type,
            inst...;
            default_options = options,
            test = false,
            verbose = false,
        )
    end

    # a failed instance also gets a row
    run_perf = try
        solve((; default_options..., iter_limit = 2)) # compile
        isdefined(Hypatia.Solvers, :CHECKS) && (Hypatia.Solvers.CHECKS .= 0)
        total_time = @elapsed stats = solve(default_options)
        # attempts, failed attempts and seconds of the test of the recovered result
        isdefined(Hypatia.Solvers, :CHECKS) && println("CHECKS $inst_num ", join(Hypatia.Solvers.CHECKS, ' '), " of $total_time")
        (; stats..., total_time)
    catch err
        err isa InterruptException && rethrow()
        (; script_status = sprint(showerror, err))
    end

    info = (;
        example,
        model_type,
        inst_set = "standard",
        inst_num,
        inst_data = inst[1],
        extender = Examples.get_extender(inst, ex_type),
        real_T = Float64,
        solver = "Hypatia",
    )
    Examples.write_perf(perf, results_path, (; info..., run_perf...))
end
println("peak memory GB ", Sys.maxrss() / 2^30)
