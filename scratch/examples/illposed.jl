# the example of the description, as it is there
using JuMP, Hypatia
model = Model(Hypatia.Optimizer)
@variable(model, x[1:2])
@constraint(model, [1, x[1] + x[2], 1 - x[2]] in SecondOrderCone())
@objective(model, Max, 1e12 * x[1])
optimize!(model)
raw_status(model)  # "IllPosed" before, "Optimal" after 2 more iterations
println("RESULT illposed | ", raw_status(model), " | iterations ", barrier_iterations(model), " | ", has_values(model) ? (objective_value(model), dual_objective_value(model)) : "no values", " | ", pathof(Hypatia))
