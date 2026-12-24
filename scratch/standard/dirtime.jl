# time of the directions and number of residuals (one after each solve of the linear system)
include(joinpath(@__DIR__, "../../examples/Examples.jl"))
using Main.Examples
import Hypatia
import Hypatia.Solvers
println("Hypatia at ", pathof(Hypatia))
(version, round_num) = ARGS
test_insts = Examples.get_test_instances()
insts = Examples.include(joinpath(@__DIR__, "../../benchmarks/standard/instances.jl"))
for i in parse.(Int, split(ENV["INSTANCES"]))
    (model_type, example, inst) = insts[i]
    ex_type = first(test_insts[model_type][example]){Float64}
    for (rep, iter_limit) in enumerate((3, 1000, 1000))
        Solvers.NUM_RES[] = 0
        default_options = (; verbose = false, iter_limit, time_limit = 1800)
        r = Examples.run_instance(ex_type, inst...; default_options, test = false, verbose = false)
        rep == 1 && continue
        G = Solvers.LAST[].model.G
        density = count(!iszero, G) / length(G)
        G_type = nameof(typeof(hasproperty(Solvers.LAST[], :G_prod) ? Solvers.LAST[].G_prod : G))
        println(join(("ROW", version, round_num, i, rep, r.status, r.iters, Solvers.NUM_RES[], round(r.time_getdir, digits = 4), round(r.solve_time, digits = 3), size(G)..., round(density, sigdigits = 3), G_type), ","))
        flush(stdout)
    end
end
