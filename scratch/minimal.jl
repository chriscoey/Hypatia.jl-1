# the instances in the minimal sets whose tolerances change, with many random seeds for the interpolation points
import LinearAlgebra, Random
const ROOT = get(ENV, "HYP_ROOT", pwd())
include(joinpath(ROOT, "examples", "Examples.jl"))
import Hypatia, JuMP
using Main.Examples, Test
println("# ", VERSION, " ", Sys.CPU_NAME)
type(mod, ex) = Examples.get_test_instances(mod, ex)[1]{Float64}
function jump(ex, args, ext, opts, seed)
    (model, _) = Examples.setup_model(type("JuMP", ex), args, ext, (; verbose = false, iter_limit = 250, opts...), Hypatia.Optimizer; rseed = seed)
    JuMP.optimize!(model); @testset "x" begin Examples.test_extra(model.ext[:inst], model) end
    return Hypatia.Solvers.get_status(JuMP.backend(model).optimizer.model.optimizer.solver)
end
native(ex, args, seed) = (r = nothing; @testset "x" begin r = Examples.run_instance(type("native", ex), args; default_options = (; verbose = false, iter_limit = 250), rseed = seed, verbose = false) end; r.status)
cases = [
    "contraction 0.7 wsos, tol_abs_opt 1e-4" => s -> jump("contraction", (0.7, 4, 1e-3, true, true), nothing, (; tol_abs_opt = 1e-4), s),
    "contraction 0.7 wsos, tol_abs_opt 1e-5" => s -> jump("contraction", (0.7, 4, 1e-3, true, true), nothing, (; tol_abs_opt = 1e-5), s),
    "contraction 0.7 wsos, default" => s -> jump("contraction", (0.7, 4, 1e-3, true, true), nothing, (;), s),
    "contraction 0.7 SOCExpPSD, default" => s -> jump("contraction", (0.7, 4, 1e-3, false, true), :SOCExpPSD, (;), s),
    "contraction 2.0 wsos, default" => s -> jump("contraction", (2.0, 4, 1e-3, true, false), nothing, (;), s),
    "contraction 2.0 SOCExpPSD, default" => s -> jump("contraction", (2.0, 4, 1e-3, false, false), :SOCExpPSD, (;), s),
    "polymin JuMP motzkin_ellipsoid false true" => s -> jump("polymin", (false, :motzkin_ellipsoid, 3, false, true), nothing, (;), s),
    "polymin native motzkin_ellipsoid false true" => s -> native("polymin", (false, :motzkin_ellipsoid, 3, false, true), s),
    "polymin native motzkin_ellipsoid true true" => s -> native("polymin", (false, :motzkin_ellipsoid, 3, true, true), s),
    "polyenvelope native 10 1 3 1 false" => s -> native("polyenvelope", (10, 1, 3, 1, false), s),
]
for (name, f) in cases
    count = Dict{String, Int}()
    for s in 1:40
        r = open(tempname(), "w") do io
            redirect_stdio(stdout = io, stderr = io) do
                try string(f(s), " pass") catch e; e isa Test.TestSetException ? "FAIL " * first(string(e.errors_and_fails[1].data), 90) : "ERROR " * first(sprint(showerror, e), 100) end
            end
        end
        count[r] = get(count, r, 0) + 1
    end
    println("SEEDS ", name, " | ", join(["$v x $k" for (k, v) in sort(collect(count), by = last, rev = true)], " ;; ")); flush(stdout)
end
