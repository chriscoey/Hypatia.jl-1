# small models with a bounded solution set and a large cost, so that the dual solution is large: status and iterations for each cost
using JuMP, Hypatia
function run(name, k, build)
    c = exp10(k); model = Model(() -> Hypatia.Optimizer(verbose = false)); build(model, c); optimize!(model)
    println("RESULT scan | ", rpad(name, 22), " cost 1e$k ", raw_status(model), " ", barrier_iterations(model), " ", has_values(model) ? objective_value(model) / c : NaN)
end
models = (
    "SOC of the draft" => (m, c) -> (@variable(m, x[1:2]); @constraint(m, [1, x[1] + x[2], 1 - x[2]] in SecondOrderCone()); @objective(m, Max, c * x[1])),
    "ball, x1 + x2" => (m, c) -> (@variable(m, x[1:2]); @constraint(m, [1, x[1], x[2]] in SecondOrderCone()); @objective(m, Max, c * (x[1] + x[2]))),
    "ball, x1" => (m, c) -> (@variable(m, x[1:2]); @constraint(m, [1, x[1], x[2]] in SecondOrderCone()); @objective(m, Max, c * x[1])),
    "ball, x1 + 2 x2" => (m, c) -> (@variable(m, x[1:2]); @constraint(m, [1, x[1], x[2]] in SecondOrderCone()); @objective(m, Max, c * (x[1] + 2 * x[2]))),
    "PSD, x1 + x2" => (m, c) -> (@variable(m, x[1:2]); @constraint(m, [x[1] 1; 1 x[2]] in PSDCone()); @objective(m, Min, c * (x[1] + x[2]))),
    "PSD, off diagonal" => (m, c) -> (@variable(m, x); @constraint(m, [1 x; x 1] in PSDCone()); @objective(m, Max, c * x)),
    "exp" => (m, c) -> (@variable(m, x); @constraint(m, [x, 1, 2] in MOI.ExponentialCone()); @objective(m, Max, c * x)),
    "LP" => (m, c) -> (@variable(m, 0 <= x[1:2] <= 1); @objective(m, Max, c * (x[1] + 2 * x[2]))),
)
for (name, build) in models, k in 11:0.5:16; run(name, k, build); end
