# Codex's mixed-scale cases: two duplicate rows with a small contradiction next to a large unrelated row.
# Also with preprocessing off (no consistency check): what the IPM's own feasibility test accepts.
using LinearAlgebra
BLAS.set_num_threads(1)
import Hypatia, Hypatia.Solvers, Hypatia.Cones, Hypatia.Models
println("Hypatia from ", dirname(dirname(pathof(Hypatia))))
T = Float64
cases = [
    ("unit rows, b = [1e-7, 1.001e-7, 1e6]", T[1 0 0; 1 0 0; 0 1 0], T[1e-7, 1.001e-7, 1e6]),
    ("unit rows, b = [1e-7, 1.1e-7, 1e6]", T[1 0 0; 1 0 0; 0 1 0], T[1e-7, 1.1e-7, 1e6]),
    ("unit rows, b = [1, 1.001, 1e6]", T[1 0 0; 1 0 0; 0 1 0], T[1, 1.001, 1e6]),
    ("1e19 rows, b = [1, 1.001, 1]", T[1e19 0 0; 1e19 0 0; 0 1 0], T[1, 1.001, 1]),
]
for (name, A, b) in cases, (label, opts) in (("default", (;)), ("preprocess=false", (preprocess = false, reduce = false, syssolver = Solvers.SymIndefDenseSystemSolver{T}())))
    s = Solvers.Solver{T}(; verbose = false, opts...)
    Solvers.load(s, Models.Model{T}(T[0, 0, 1], A, b, T[0 0 -1], T[0], Cones.Cone{T}[Cones.Nonnegative{T}(1)]))
    Solvers.solve(s)
    st = Solvers.get_status(s)
    x = Solvers.get_x(s)
    viol = st in (Solvers.Optimal, Solvers.NearOptimal) ? norm(A * x - b, Inf) : NaN
    println(rpad(name, 40), rpad(label, 18), rpad(string(st), 20), "max |Ax - b| = ", viol)
end
