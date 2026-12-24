# models with coefficients that cancel up to rounding, a constant on the boundary of a cone, and the example of a description
using JuMP, Hypatia
import MathOptInterface as MOI
println("RESULT ", pathof(Hypatia), " Julia ", VERSION)
function run(f, name; opts...)
    model = Model(() -> Hypatia.Optimizer(; opts...)); set_silent(model); f(model)
    out = try optimize!(model); "$(raw_status(model)) $(termination_status(model)) $(MOI.get(model, MOI.BarrierIterations()))" catch e; "THROW $(typeof(e))" end
    println("RESULT ", rpad(name, 52), rpad(string(values(opts)), 22), out)
end
r = 0.1 + 0.2 - 0.3
for opts in ((;), (; rescale = false))
    for (n, e) in (("r", r), ("0", 0.0), ("1e-14", 1e-14), ("1e-10", 1e-10), ("1e-6", 1e-6))
        run(m -> (@variable(m, x >= 0); @constraint(m, e * x >= 1); @objective(m, Min, x)), "min x, $n x >= 1, x >= 0"; opts...)
        run(m -> (@variable(m, x >= 0); @constraint(m, e * x >= 1)), "feasibility, $n x >= 1, x >= 0"; opts...)
        run(m -> (@variable(m, x >= 0); @variable(m, 0 <= y <= 3); @constraint(m, e * x + y >= 5); @objective(m, Min, x + y)), "min x + y, $n x + y >= 5, y <= 3"; opts...)
        run(m -> (@variable(m, 0 <= x <= 10); @constraint(m, e * x >= 1); @objective(m, Min, x)), "min x, $n x >= 1, 0 <= x <= 10"; opts...)
        run(m -> (@variable(m, x >= 0); @variable(m, y >= 0); @constraint(m, x <= 1 + e * y); @objective(m, Max, x + y)), "max x + y, x <= 1 + $n y"; opts...)
    end
    for v in ([5, 3, 4], [5.0, 3.0, 4.0] ./ 7, [sqrt(2.0), 1.0, 1.0])
        run(m -> (@variable(m, x); @constraint(m, 0 * x .+ v in SecondOrderCone()); @constraint(m, x <= 1)), "min 0, constant $(round.(v, digits = 3)) in SOC"; opts...)
    end
    run(m -> (@variable(m, x); @constraint(m, 1e-5 * x <= 1e-5); @constraint(m, x <= 2); @objective(m, Max, 1e9 * x)), "example of the ill-posed text"; opts...)
end
