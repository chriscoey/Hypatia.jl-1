# nearly parallel rows x1 + x2 = 1, x1 + (1 + d) x2 = 2, 2 x1 + (2 + d) x2 = 3 + gamma; status per (d, gamma)
using JuMP, Hypatia, LinearAlgebra
BLAS.set_num_threads(1)
println("Hypatia from ", dirname(dirname(pathof(Hypatia))))
for (d, gamma) in ((1e-9, 0.0), (1e-9, 1e-4), (1e-9, 1e-6), (1e-6, 0.0), (1e-6, 3e-7), (1e-3, 0.0), (1e-3, 1e-6))
    m = Model(Hypatia.Optimizer); set_silent(m)
    @variable(m, x[1:2]); @variable(m, t >= 0)
    @constraint(m, x[1] + x[2] == 1)
    @constraint(m, x[1] + (1 + d) * x[2] == 2)
    @constraint(m, 2 * x[1] + (2 + d) * x[2] == 3 + gamma)
    @objective(m, Min, t)
    optimize!(m)
    println("d=$d gamma=$gamma ", termination_status(m))
end
