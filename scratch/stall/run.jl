# verbose solves of one standard instance, to see where the dual residual stops decreasing
include(joinpath(@__DIR__, "../../examples/Examples.jl"))
import Hypatia
using Main.Examples
const S = Hypatia.Solvers
println("Hypatia at ", pathof(Hypatia))
insts = Examples.include(joinpath(@__DIR__, "../../benchmarks/standard/instances.jl"))
test_insts = Examples.get_test_instances()
num = parse(Int, ENV["INSTANCE"])
(model_type, example, inst) = insts[num]
ex_type = first(test_insts[model_type][example]){Float64}
run(options, verbose) = Examples.run_instance(ex_type, inst...; default_options = (; verbose, iter_limit = 400, options...), test = false, verbose = false)
T = Float64
variants = [
    "default" => (;),
    "noreduce qrchol" => (; reduce = false, syssolver = S.QRCholDenseSystemSolver{T}()),
    "noreduce symindef" => (; reduce = false, syssolver = S.SymIndefDenseSystemSolver{T}()),
]
run((; iter_limit = 2), false)
for (name, options) in variants
    println("\n==== instance $num $example $name")
    try
        s = run(options, true)
        println("RESULT | $num | $name | $(s.status) | $(s.iters) | gap $(s.rel_obj_diff) | x $(s.x_viol) | y $(s.y_viol) | z $(s.z_viol) | time $(s.solve_time)")
    catch err
        println("RESULT | $num | $name | failed ", first(sprint(showerror, err), 200))
    end
    flush(stdout)
end
