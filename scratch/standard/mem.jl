# peak memory of the first iterations of one instance: julia --project=<env> mem.jl <instance>
import CSV
include(joinpath(@__DIR__, "../../examples/Examples.jl"))
import Hypatia
using Main.Examples
insts = Examples.include(joinpath(@__DIR__, "../../benchmarks/standard/instances.jl"))
(model_type, example, inst) = insts[parse(Int, ARGS[1])]
ex_type = first(Examples.get_test_instances()[model_type][example]){Float64}
run_it(it) = Examples.run_instance(ex_type, inst...; default_options = (verbose = false, iter_limit = it, time_limit = 1800), test = false, verbose = false)
run_it(1); r1 = Sys.maxrss() / 2^30
run_it(4); r4 = Sys.maxrss() / 2^30
println("RESULT ", round(r1; digits = 3), " ", round(r4; digits = 3))
