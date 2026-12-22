# Gemini's c in the row space of A at large scale; LP dual of the 4-node flow (dependent columns of G);
# each over reduce x rescale. Prints status and, for Optimal, the objective.
using LinearAlgebra
BLAS.set_num_threads(1)
import Hypatia, Hypatia.Solvers, Hypatia.Cones, Hypatia.Models
println("Hypatia from ", dirname(dirname(pathof(Hypatia))), " julia ", VERSION)
T = Float64
function run(c, A, b, G, h; kw...)
    s = Solvers.Solver{T}(; verbose = false, kw...)
    Solvers.load(s, Models.Model{T}(c, A, b, G, h, Cones.Cone{T}[Cones.Nonnegative{T}(length(h))]))
    Solvers.solve(s)
    st = Solvers.get_status(s)
    return st in (Solvers.Optimal, Solvers.NearOptimal) ? "$st($(round(Solvers.get_primal_obj(s), sigdigits = 6)))" : string(st)
end
opts = [(reduce, rescale) for reduce in (true, false) for rescale in (true, false)]
optstr(o) = "reduce=$(o[1]) rescale=$(o[2])"
println("--- c = S * [1, 1, 0] in the row space of A = [1 1 0], b = [1], G = [0 0 -1], h = [0]")
for S in (1.0, 1e6, 1e8, 1e9, 1e12, 1e18)
    r = [optstr(o) * ": " * run(S .* [1.0, 1, 0], [1.0 1 0], [1.0], [0.0 0 -1], [0.0]; reduce = o[1], rescale = o[2]) for o in opts]
    println("S=$S | ", join(r, " | "))
end
arcs = [(1, 2, 1.0), (1, 3, 2.0), (2, 3, 1.0), (2, 4, 3.0), (3, 4, 1.0)]
Af = zeros(4, 5); for (k, (i, j, _)) in enumerate(arcs); Af[i, k] = -1; Af[j, k] = 1; end
cf = [a[3] for a in arcs]
println("--- LP dual of the 4-node flow: max sup'y s.t. A'y <= cost (G = A', dependent columns), as min -sup'y")
for (label, sup) in (("balanced 2", [2.0, 0, 0, -2]), ("balanced 2e3", [2e3, 0, 0, -2e3]), ("balanced 2e6", [2e6, 0, 0, -2e6]), ("2e6 + 1 vs 2e6", [2e6 + 1, 0, 0, -2e6]), ("3 vs 2", [3.0, 0, 0, -2]))
    r = [optstr(o) * ": " * run(-sup, zeros(0, 4), Float64[], Matrix(Af'), cf; reduce = o[1], rescale = o[2]) for o in opts]
    println("$label | ", join(r, " | "))
end
println("--- consistent4 shape: A = [1 1 1], b = [1], G = [-1 -1 0; 0 0 -1], c = S * [1, 1 + delta, 2]")
for S in (1.0, 1e6, 1e-6), delta in (0.0, 1e-3)
    r = [optstr(o) * ": " * run(S .* [1.0, 1 + delta, 2], [1.0 1 1], [1.0], [-1.0 -1 0; 0 0 -1], [0.0, 0]; reduce = o[1], rescale = o[2]) for o in opts]
    println("S=$S delta=$delta | ", join(r, " | "))
end
