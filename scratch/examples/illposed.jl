# the example of the description, as it is there
using JuMP, Hypatia
model = Model(() -> Hypatia.Optimizer(rescale = false))
@variable(model, x)
@constraint(model, 1e-5 * x <= 1e-5)
@constraint(model, x <= 2)
@objective(model, Max, 1e9 * x)
optimize!(model)
raw_status(model)  # "IllPosed" before, "Optimal" after one more iteration
println("RESULT illposed | ", raw_status(model), " | iterations ", barrier_iterations(model), " | ", objective_value(model), " ", dual_objective_value(model))
