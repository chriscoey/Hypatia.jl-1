# Codex round-4 cases: (1) unbounded LP with dependent G columns whose cost gap is just below tol_feas;
# (2) duplicate rows off by 2e-8; (4) tol_feas set after construction (as MOI raw attributes do).
using LinearAlgebra
BLAS.set_num_threads(1)
import Hypatia, Hypatia.Solvers, Hypatia.Cones, Hypatia.Models
src = dirname(dirname(pathof(Hypatia)))
println("Hypatia from ", src, " rev ", strip(read(ignorestatus(`git -C $src rev-parse --short HEAD`), String)))
T = Float64
ss() = Solvers.SymIndefDenseSystemSolver{T}()
function solve(c, A, b, G, h; kw...)
    s = Solvers.Solver{T}(; verbose = false, kw...)
    Solvers.load(s, Models.Model{T}(c, A, b, G, h, Cones.Cone{T}[Cones.Nonnegative{T}(length(h))]))
    Solvers.solve(s)
    return s
end
println("--- (1) min -5e-9 x1 - 1.9e-8 x2, x1 + x2 >= 0 (unbounded: gap 1.4e-8 per unit)")
c = [-5e-9, -1.9e-8]; A = zeros(0, 2); b = T[]; G = [-1.0 -1.0]; h = [0.0]
for (name, kw) in (("default", ()), ("reduce=false", (reduce = false,)), ("preprocess=false", (preprocess = false, reduce = false, syssolver = ss())))
    s = solve(c, A, b, G, h; kw...)
    z = Solvers.get_z(s)
    st = Solvers.get_status(s)
    println(rpad(name, 18), rpad(string(st), 18), " tol_feas=", s.tol_feas, " full dual residual norm(G'z + c) = ", norm(G' * z + c, Inf), " z = ", z)
end
println("--- (2) x1 = 0, x1 = 2e-8 (duplicate rows), min t")
for (name, kw) in (("default", ()), ("preprocess=false", (preprocess = false, reduce = false, syssolver = ss())))
    s = solve([0.0, 1.0], [1.0 0; 1.0 0], [0.0, 2e-8], [0.0 -1.0], [0.0]; kw...)
    println(rpad(name, 18), Solvers.get_status(s), " y_feas=", s.y_feas)
end
println("--- (4) tol_feas changed after construction (MOI raw attribute path sets the field)")
s = Solvers.Solver{T}(; verbose = false); s.tol_feas = 1e-10
println("tol_inconsistent after setting tol_feas = 1e-10 on the field: ", s.tol_inconsistent)
