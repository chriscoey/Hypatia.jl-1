# iteration logs of the instances of the standard set in ENV["INSTANCES"]
import CSV
include(joinpath(@__DIR__, "../../examples/Examples.jl"))
import Hypatia; println(pathof(Hypatia)); using Main.Examples
ti = Examples.get_test_instances(); insts = Examples.include(joinpath(@__DIR__, "../../benchmarks/standard/instances.jl"))
for i in parse.(Int, split(ENV["INSTANCES"]))
    (mt, ex, inst) = insts[i]; E = first(ti[mt][ex]){Float64}
    println("#### $i $ex"); r = Examples.run_instance(E, inst...; default_options = (; verbose = true, iter_limit = 1000, time_limit = 700), test = false, verbose = false)
    println("RES $i $(r.status) $(r.iters) $(r.solve_time)"); flush(stdout)
end
