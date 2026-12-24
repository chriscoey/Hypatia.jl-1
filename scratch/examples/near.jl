# the example of the description, as it is there
using JuMP, Hypatia
model = GenericModel{Float32}(() -> Hypatia.Optimizer{Float32}(iter_limit = 0))
@variable(model, x >= 10)
@objective(model, Min, x)
optimize!(model)
raw_status(model)  # "NearOptimal" before, "IterationLimit" after
println("RESULT near | ", raw_status(model), " | iterations ", barrier_iterations(model), " | ", has_values(model) ? (objective_value(model), dual_objective_value(model)) : "no values", " | ", pathof(Hypatia))
