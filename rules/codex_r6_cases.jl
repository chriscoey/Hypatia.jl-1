# Codex round-6 cases: exactly consistent rows with 1e4 coefficients and small b (primal and dual),
# and a small-row contradiction next to a 1e6 row. Default options, Float64.
using LinearAlgebra
BLAS.set_num_threads(1)
import Hypatia, Hypatia.Solvers, Hypatia.Cones, Hypatia.Models
println("Hypatia from ", dirname(dirname(pathof(Hypatia))))
T = Float64
function run(name, c, A, b, G, h)
    s = Solvers.Solver{T}(; verbose = false)
    Solvers.load(s, Models.Model{T}(c, A, b, G, h, Cones.Cone{T}[Cones.Nonnegative{T}(length(h))]))
    Solvers.solve(s)
    st = Solvers.get_status(s)
    extra = st == Solvers.Optimal ? " x=$(Solvers.get_x(s)) |Ax-b|=$(norm(A * Solvers.get_x(s) - b, Inf))" : ""
    println(rpad(name, 58), st, extra)
end
run("primal: A=[1e4 2e4 0; 1 0 0; 0 1 0], b=[0,2,-1] (consistent)", [0.0, 0, 1], [1e4 2e4 0; 1 0 0; 0 1 0], [0.0, 2, -1], [0.0 0 -1], [0.0])
run("dual: c=[0,2,-1], G=[-1e4 -1 0; 2e4 0 1] (consistent, z=[2,1])", [0.0, 2, -1], zeros(0, 3), Float64[], [-1e4 -1 0; 2e4 0 1], zeros(2))
run("primal: 1e-8 x1 = 0, 1e-8 x1 = 1e-7, x2 = 1e6 (x1 = 0 vs 10)", [0.0, 0, 1], [1e-8 0 0; 1e-8 0 0; 0 1 0], [0.0, 1e-7, 1e6], [0.0 0 -1], [0.0])
