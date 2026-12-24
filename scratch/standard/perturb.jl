# solve instances with the trial step lengths changed at the level of rounding errors, to
# see whether a status depends on the version or only on rounding
include(joinpath(@__DIR__, "../../examples/Examples.jl"))
using Main.Examples
import Hypatia
import Hypatia.Solvers
println("Hypatia at ", pathof(Hypatia))
version = ARGS[1]
test_insts = Examples.get_test_instances()
insts = Examples.include(joinpath(@__DIR__, "../../benchmarks/standard/instances.jl"))
for i in parse.(Int, split(ENV["INSTANCES"]))
    (model_type, example, inst) = insts[i]
    ex_type = first(test_insts[model_type][example]){Float64}
    for k in parse.(Int, split(ENV["KS"]))
        stepper = Solvers.CombinedStepper{Float64}(;
            alpha_sched = Solvers.default_alpha_sched(Float64) .* (1 - k * 1e-13),
            use_max_prox = (version != "sumprox"),
        )
        r = Examples.run_instance(
            ex_type,
            inst...;
            default_options = (; verbose = false, iter_limit = 1000, time_limit = 1800, stepper),
            test = false,
            verbose = false,
        )
        println("ROW,$version,$i,$k,$(r.status),$(r.iters),$(round(r.solve_time, digits = 3))")
        flush(stdout)
    end
end
