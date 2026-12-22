# Codex round-2 cases: unit-scale c in the row space of A (reduce), tiny rescaled row, 1e-12 column mixed case.
using LinearAlgebra
BLAS.set_num_threads(1)
import Hypatia, Hypatia.Solvers, Hypatia.Cones, Hypatia.Models
println("Hypatia from ", dirname(dirname(pathof(Hypatia))))
T = Float64
cases = [
    ("c in row space of A", T[1, 1, 0], T[1 1 0], T[1], T[0 0 -1], T[0], 1),
    ("tiny row 1e-18", T[0, 1], T[1e-18 0], T[1e-18], T[-1 0; 0 -1], zeros(T, 2), 2),
    ("dup rows 1 vs 1.00001, 1e-12 column", T[0, 0, 1], T[1 0 0; 1 0 0; 0 1e-12 0], T[1, 1.00001, 1], T[0 0 -1], T[0], 1),
]
for (name, c, A, b, G, h, q) in cases, reduce in (true, false)
    s = Solvers.Solver{T}(verbose = false, reduce = reduce)
    Solvers.load(s, Models.Model{T}(c, A, b, G, h, Cones.Cone{T}[Cones.Nonnegative{T}(q)]))
    Solvers.solve(s)
    println(rpad(name, 40), "reduce=", rpad(reduce, 6), Solvers.get_status(s), " obj=", Solvers.get_primal_obj(s))
end
