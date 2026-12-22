# Contract-rule probes: nearpar (default / reduce=false / preprocess=false), Float32, dual duplicate
# columns, and a scale sweep of the 4-node flow (consistent and 1e-3 relative mismatch).
using LinearAlgebra, SparseArrays
BLAS.set_num_threads(1)
import Hypatia, Hypatia.Solvers, Hypatia.Cones, Hypatia.Models
src = dirname(dirname(pathof(Hypatia)))
println("Hypatia from ", src, " julia ", VERSION)
println("rule: ", strip(read(ignorestatus(`grep -n -e "res_tol = " -e "> solver.tol_inconsistent" $src/src/Solvers/process.jl`), String)))
function run(T, c, A, b, G, h, cones; kw...)
    s = Solvers.Solver{T}(; verbose = false, kw...)
    Solvers.load(s, Models.Model{T}(T.(c), T.(A), T.(b), T.(G), T.(h), cones))
    Solvers.solve(s)
    st = Solvers.get_status(s)
    return st in (Solvers.Optimal, Solvers.NearOptimal) ? "$st obj=$(round(Float64(Solvers.get_primal_obj(s)), sigdigits = 6))" : string(st)
end
opts = [
    ("default", ()),
    ("reduce=false", (reduce = false,)),
    ("preprocess=false", (preprocess = false, reduce = false, syssolver = Solvers.SymIndefDenseSystemSolver{Float64}())),
]
println("--- nearpar: x1 + x2 = 1, x1 + (1+d) x2 = 2, 2 x1 + (2+d) x2 = 3 + gamma; min t, t >= 0")
for (d, gamma) in ((1e-9, 0.0), (1e-9, 1e-4), (1e-9, 1e-6), (1e-6, 0.0), (1e-6, 3e-7), (1e-6, 3e-8), (1e-3, 0.0), (1e-3, 1e-6), (1e-3, 1e-8))
    A = [1.0 1 0; 1 1+d 0; 2 2+d 0]; b = [1, 2, 3 + gamma]; c = [0.0, 0, 1]
    G = [0.0 0 -1]; h = [0.0]
    row = [name * ": " * run(Float64, c, A, b, G, h, Cones.Cone{Float64}[Cones.Nonnegative{Float64}(1)]; kw...) for (name, kw) in opts]
    println("d=$d gamma=$gamma | ", join(row, " | "))
end
arcs = [(1, 2, 1.0), (1, 3, 2.0), (2, 3, 1.0), (2, 4, 3.0), (3, 4, 1.0)]
Af = zeros(4, 5); for (k, (i, j, _)) in enumerate(arcs); Af[i, k] = -1; Af[j, k] = 1; end
cf = [a[3] for a in arcs]
println("--- 4-node flow, b = -supply (A x = b, x >= 0), scale sweep")
for T in (Float64, Float32), S in (1e-12, 1e-9, 1e-6, 1.0, 1e3, 2e6, 1e9, 1e12), (label, sup) in (("balanced", [2.0, 0, 0, -2]), ("mismatch 1e-3", [2.002, 0, 0, -2]))
    T == Float32 && S in (1e-12, 1e12) && continue
    b = -S .* sup
    G = -Matrix{Float64}(I, 5, 5)
    r = [name * ": " * run(T, cf, Af, b, G, zeros(5), Cones.Cone{T}[Cones.Nonnegative{T}(5)]; (T == Float64 ? kw : NamedTuple(k => (k == :syssolver ? Solvers.SymIndefDenseSystemSolver{T}() : v) for (k, v) in pairs(kw)))...) for (name, kw) in opts]
    println("$T S=$S $label | ", join(r, " | "))
end
println("--- Float32 nearpar d=1e-3: 0.1% and 1% mismatch")
for gamma in (0.0, 3e-3, 3e-2)
    d = 1e-3
    A = [1.0 1 0; 1 1+d 0; 2 2+d 0]; b = [1, 2, 3 + gamma]
    println("F32 gamma=$gamma | ", run(Float32, [0.0, 0, 1], A, b, [0.0 0 -1], [0.0], Cones.Cone{Float32}[Cones.Nonnegative{Float32}(1)]))
end
println("--- dual: duplicate columns of [A; G], c = S * [1, 1 + delta, 0], A = [1 1 0], b = [1], G = [0 0 -1], h = [0]")
for S in (1e-6, 1.0, 1e6, 1e8), delta in (0.0, 1e-3, 1e-9)
    c = S .* [1.0, 1 + delta, 0]
    r = [name * ": " * run(Float64, c, [1.0 1 0], [1.0], [0.0 0 -1], [0.0], Cones.Cone{Float64}[Cones.Nonnegative{Float64}(1)]; kw...) for (name, kw) in opts]
    println("S=$S delta=$delta | ", join(r, " | "))
end
