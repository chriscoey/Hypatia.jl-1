# instances that fail at the default tolerances, on a given version of the package
import LinearAlgebra
const ROOT = get(ENV, "HYP_ROOT", pwd())
include(joinpath(ROOT, "examples", "Examples.jl"))
import Hypatia
using Main.Examples
println("# ", get(ENV, "NAME", ""), " ", VERSION, " ", Sys.CPU_NAME)
opts = (; verbose = false, iter_limit = 1000, time_limit = 600)
show_row(name, r) = (println("ROW ", get(ENV, "NAME", ""), " ", name, " ", r.status, " ", r.iters, " ", round(r.solve_time; digits = 1), " ", r.primal_obj, " ", r.rel_obj_diff, " ", r.x_viol, " ", r.z_viol); flush(stdout))
type(mod, ex) = Examples.get_test_instances(mod, ex)[1]{Float64}
reg = ["reg1" => (false, 15, 10, 20, 0, 0.1, 0.1, 0, 0), "reg2" => (false, 100, 8, 12, 0, 0, 0, 0, 0), "reg3" => (false, 100, 8, 12, 0.1, 0.1, 0.1, 0.2, 0.2), "reg4" => (true, 100, 8, 12, 0, 0.1, 0.1, 0, 0)]
for (name, args) in reg, seed in 1:20
    show_row("$name $seed", Examples.run_instance(type("native", "matrixregression"), args; default_options = opts, test = false, rseed = seed, verbose = false))
end
for (name, ex, args) in (("region", "regionofattr", (10, true)), ("contraction", "contraction", (0.7, 4, 1e-3, true, true)), ("func4", "shapeconregr", (5, 500, :func4, 5, 6, true, true, true, true, false)))
    show_row("$name 1", Examples.run_instance(type("JuMP", ex), args; default_options = opts, test = false, verbose = false))
end
