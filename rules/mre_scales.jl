# Min cost flow through JuMP with default options: balanced and unbalanced supplies at several
# scales; each a new model. Prints the termination status per case.
using JuMP, Hypatia, LinearAlgebra
BLAS.set_num_threads(1)
const TOLKW = haskey(ENV, "TOL_INCONSISTENT") ? (tol_inconsistent = parse(Float64, ENV["TOL_INCONSISTENT"]),) : NamedTuple()
println("tol_inconsistent override: ", TOLKW)
println("Hypatia from ", dirname(dirname(pathof(Hypatia))))
arcs = [(1, 2, 1.0), (1, 3, 2.0), (2, 3, 1.0), (2, 4, 3.0), (3, 4, 1.0)]
function flow(supply)
    model = Model(() -> Hypatia.Optimizer(; TOLKW...))
    set_silent(model)
    @variable(model, f[1:5] >= 0)
    @constraint(model, [i in 1:4], sum(f[k] for k in 1:5 if arcs[k][1] == i) - sum(f[k] for k in 1:5 if arcs[k][2] == i) == supply[i])
    @objective(model, Min, sum(arcs[k][3] * f[k] for k in 1:5))
    optimize!(model)
    return termination_status(model)
end
for (name, s) in [
    ("balanced, supplies 2", [2, 0, 0, -2]),
    ("balanced, supplies 2e6", [2e6, 0, 0, -2e6]),
    ("balanced, supplies 2e-9", [2e-9, 0, 0, -2e-9]),
    ("supply 3, demand 2", [3, 0, 0, -2]),
    ("supply 3e6, demand 2e6", [3e6, 0, 0, -2e6]),
    ("supply 3e-6, demand 2e-6", [3e-6, 0, 0, -2e-6]),
    ("supply 2e6 + 1, demand 2e6", [2e6 + 1, 0, 0, -2e6]),
    ("supply 2.002e-9, demand 2e-9", [2.002e-9, 0, 0, -2e-9]),
]
    println(rpad(name, 32), flow(s))
end
# nearly parallel rows: x1 + x2 = 1, x1 + (1 + d) x2 = 2, 2 x1 + (2 + d) x2 = 3 + gamma (row 3 = row 1 + row 2)
for gamma in (0.0, 1e-4)
    m = Model(() -> Hypatia.Optimizer(; TOLKW...)); set_silent(m)
    @variable(m, x[1:2]); @variable(m, t >= 0)
    @constraint(m, x[1] + x[2] == 1)
    @constraint(m, x[1] + (1 + 1e-9) * x[2] == 2)
    @constraint(m, 2 * x[1] + (2 + 1e-9) * x[2] == 3 + gamma)
    @objective(m, Min, t)
    optimize!(m)
    println(rpad("nearly parallel rows, gamma $gamma", 32), termination_status(m))
end
