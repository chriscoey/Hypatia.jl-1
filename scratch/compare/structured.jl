# usage: structured.jl <T> <out>. Small models with zero, duplicate and proportional rows and columns, whose status is known
using LinearAlgebra, SparseArrays, Logging
import Hypatia
const S = Hypatia.Solvers; const C = Hypatia.Cones
println(pathof(Hypatia)); Logging.disable_logging(Logging.Error)
T = getfield(Main, Symbol(ARGS[1])); io = open(ARGS[2], "w")
include(joinpath(@__DIR__, "check.jl")); io2 = open(ARGS[end] * ".tsv", "w")
nn(k) = C.Nonnegative{T}(k); soc(k) = C.EpiNormEucl{T}(k); rsoc(k) = C.EpiPerSquare{T}(k); psd(k) = C.PosSemidefTri{T, T}(k); logc() = C.HypoPerLog{T}(3)
I2 = [1.0 0; 0 1]; I3 = Matrix(1.0I, 3, 3); r2 = sqrt(2.0)
(P, D, O) = ("PrimalInfeasible", "DualInfeasible", "Optimal")
models = Any[]
# minimize c'x subject to A x = b and h - G x in the cones
add(name, truth, c, G, h, cones...; A = zeros(0, length(c)), b = Float64[]) = push!(models, (name, truth, Float64.(c), Float64.(A), Float64.(b), G isa UniformScaling ? G : Float64.(G), Float64.(h), cones))
col(v...) = reshape(collect(Float64, v), :, 1)

# zero rows of G in the nonnegative cone; 0 x >= r needs only the zero row
add("zero row alone, 0 >= 1", P, [0], col(0), [-1], nn(1))
add("zero row alone, 0 <= 1", O, [0], col(0), [1], nn(1))
for r in (1e-3, 1, 1e3)
    add("0 x >= $r, x >= 0", P, [1], col(0, -1), [-r, 0], nn(2))
    add("0 x >= $r, x <= 4", P, [-1], col(1, 0), [4, -r], nn(2))
    add("0 x >= $r among 5 rows", P, [1, 2, 3], [-I3; 1 1 1; 0 0 0], [0, 0, 0, 5, -r], nn(5))
    add("0 x >= $r in an own cone", P, [1, 2, 3], [-I3; 1 1 1; 0 0 0], [0, 0, 0, 5, -r], nn(4), nn(1))
end
for (n, r) in (("0 x <= 1", 1), ("0 x <= 1e3", 1e3), ("0 x <= 0", 0))
    add("$n, optimal", O, [1, 2], [-I2; -1 -1; 0 0], [0, 0, -1, r], nn(4))
    add("$n, x1 + x2 <= -1", P, [1, 2], [-I2; 1 1; 0 0], [0, 0, -1, r], nn(4))
    add("$n, unbounded", D, [-1, 0], [-I2; -1 1; 0 0], [0, 0, 1, r], nn(4))
end
add("two rows 0 >= 1", P, [1], col(0, 0, -1), [-1, -1, 0], nn(3))
add("0 >= 1 and 0 <= 1", P, [1], col(0, 0, -1), [-1, 1, 0], nn(3))
add("0 >= 1 and x >= 2, x <= 1", P, [1], col(0, -1, 1), [-1, -2, 1], nn(3)) # two certificates

add("0 >= 1 and x <= 1, c = 0", P, [0], col(0, 1), [-1, 1], nn(2))
add("zero SOC of dimension 2 outside, x <= 1, c = 0", P, [0], col(0, 0, 1), [1, 2, 1], soc(2), nn(1))
add("zero column with cost -1, first, 0 <= x2 <= 1", D, [-1, 0], [0 -1; 0 1], [0, 1], nn(2))

# a cone whose rows are all zero
for (cn, k, K, hin, hout) in (("SOC", 3, soc, [2, 1, 0], [1, 2, 0]), ("rotated SOC", 3, rsoc, [1, 1, 1], [1, 1, 2]), ("PSD", 3, d -> psd(3), [2, r2, 2], [1, 2r2, 1]), ("log", 3, d -> logc(), [0, 1, 2], [1, 1, 2]))
    Z = zeros(k, 2)
    add("zero $cn inside, optimal", O, [1, 2], [-I2; -1 -1; Z], [0, 0, -1, hin...], nn(3), K(k))
    add("zero $cn inside, x1 + x2 <= -1", P, [1, 2], [-I2; 1 1; Z], [0, 0, -1, hin...], nn(3), K(k))
    add("zero $cn inside, unbounded", D, [-1, 0], [-I2; -1 1; Z], [0, 0, 1, hin...], nn(3), K(k))
    add("zero $cn outside", P, [1, 2], [-I2; -1 -1; Z], [0, 0, -1, hout...], nn(3), K(k))
    add("zero $cn outside, no other cone", P, [0, 0], Z, [hout...], K(k))
end

# a cone with one zero row
add("SOC (x1, x2, 3), optimal", O, [1, 0], [-1 0; 0 -1; 0 0], [0, 0, 3], soc(3))
add("SOC (1, x1, x2), optimal", O, [1, 1], [0 0; -1 0; 0 -1], [1, 0, 0], soc(3))
add("SOC (1, x1, 2), infeasible", P, [1], col(0, -1, 0), [1, 0, 2], soc(3))
add("SOC (-1, x1, x2), infeasible", P, [1, 0], [0 0; -1 0; 0 -1], [-1, 0, 0], soc(3))
add("SOC (x1, x2, 1), unbounded", D, [-1, 0], [-1 0; 0 -1; 0 0], [0, 0, 1], soc(3))
add("PSD (x 1; 1 x), optimal", O, [1], col(-1, 0, -1), [0, r2, 0], psd(3))
add("PSD (-1 x; x 1), infeasible", P, [1], col(0, -r2, 0), [-1, 0, 1], psd(3))
add("PSD (x 1; 1 x), unbounded", D, [-1], col(-1, 0, -1), [0, r2, 0], psd(3))
add("log (x, 1, 2), optimal", O, [-1], col(-1, 0, 0), [0, 1, 2], logc())
add("log (x, 1, 2) and x >= 1, infeasible", P, [-1], col(-1, 0, 0, -1), [0, 1, 2, -1], logc(), nn(1))

# zero columns
for c0 in (1e-3, 1, 1e3)
    add("zero column with cost $c0, x1 >= 1", D, [1, c0], [-1 0], [-1], nn(1))
    add("zero column with cost -$c0, 0 <= x1 <= 1", D, [1, -c0], [-1 0; 1 0], [0, 1], nn(2))
    add("zero column with cost $c0, x1 + x3 = 2", D, [1, c0, 1], [-1 0 0; 0 0 -1], [0, 0], nn(2); A = [1 0 1], b = [2])
end
add("only a zero column with cost", D, [0, 1], [-1 0], [0], nn(1))
add("zero column with cost and max x1", D, [-1, 1], [-1 0], [0], nn(1))
add("zero column without cost, optimal", O, [1, 0], [-1 0], [-1], nn(1))
add("zero column without cost, infeasible", P, [1, 0], [-1 0; 1 0], [-2, 1], nn(2))
add("zero column without cost, unbounded", D, [-1, 0], [-1 0], [0], nn(1))
add("zero column with cost, SOC (x1, 1)", D, [1, 1], [-1 0; 0 0], [0, 1], soc(2))

# zero rows of A, with x >= 0
for (n, b0, st) in (("0 = 0", 0, nothing), ("0 = 1", 1, P), ("0 = -1", -1, P), ("0 = 1e-2", 1e-2, P))
    add("$n and x1 + x2 = 2", something(st, O), [1, 2], -I2, [0, 0], nn(2); A = [1 1; 0 0], b = [2, b0])
    add("$n alone", something(st, O), [1, 2], -I2, [0, 0], nn(2); A = [0 0], b = [b0])
end
add("0 = 0 and x1 + x2 = -1", P, [1, 2], -I2, [0, 0], nn(2); A = [1 1; 0 0], b = [-1, 0])
add("0 = 0 and x1 = x2, unbounded", D, [-1, 0], -I2, [0, 0], nn(2); A = [1 -1; 0 0], b = [0, 0])

# duplicate and proportional rows
for q in (1, 1e-3, 1e3)
    add("rows of G repeated times $q, optimal", O, [1, 2], [-I2; -1 -1; -q -q], [0, 0, -1, -q], nn(4))
    add("rows of G repeated times $q, infeasible", P, [1, 2], [-I2; 1 1; q q], [0, 0, -1, -q], nn(4))
    add("rows of G repeated times $q, contradicting", P, [1, 2], [-I2; 1 1; -q -q], [0, 0, 1, -2q], nn(4))
    add("rows of G repeated times $q, unbounded", D, [-1, 0], [-I2; -1 1; -q q], [0, 0, 1, q], nn(4))
    add("rows of A repeated times $q, optimal", O, [1, 2], -I2, [0, 0], nn(2); A = [1 1; q q], b = [2, 2q])
    add("rows of A repeated times $q, infeasible", P, [1, 2], -I2, [0, 0], nn(2); A = [1 1; q q], b = [-1, -q])
    add("rows of A repeated times $q, contradicting", P, [1, 2], -I2, [0, 0], nn(2); A = [1 1; q q], b = [1, 2q])
    add("columns repeated times $q, optimal", O, [1, q], [-1 0; 0 -1; -1 -q], [0, 0, -1], nn(3))
    add("columns repeated times $q, infeasible", P, [1, q], [-1 0; 0 -1; 1 q], [0, 0, -1], nn(3))
    add("columns repeated times $q, unbounded", D, [-1, -q], [-1 0; 0 -1; -1 -q], [0, 0, -1], nn(3))
end

# fixed variables and contradicting bounds
add("3 <= x1 <= 3, optimal", O, [1, 1], [-1 0; 1 0; 0 -1], [-3, 3, 0], nn(3))
add("x1 = 3, optimal", O, [1, 1], -I2, [0, 0], nn(2); A = [1 0], b = [3])
add("x1 = 3 and x1 <= 1", P, [1, 1], [-I2; 1 0], [0, 0, 1], nn(3); A = [1 0], b = [3])
add("x1 = 3, unbounded", D, [1, -1], -I2, [0, 0], nn(2); A = [1 0], b = [3])
add("x1 = 3 and x1 = 4", P, [1, 1], -I2, [0, 0], nn(2); A = [1 0; 1 0], b = [3, 4])
for (lo, hi) in ((2, 1), (1.01, 1), (1e3, -1e3), (1e-2, 0))
    add("$lo <= x1 <= $hi", P, [1], col(-1, 1), [-lo, hi], nn(2))
    add("$lo <= x1 <= $hi among other rows", P, [1, 1, -1], [-1 0 0; 1 0 0; 0 -1 0; 0 0 -1; 1 1 1], [-lo, hi, 0, 0, 1e3], nn(5))
end
add("x1 >= 1, x2 >= 1, x1 + x2 <= 1", P, [1, 1], [-I2; 1 1], [-1, -1, 1], nn(3))

# transportation: flows on arcs, supplies of at most s, demands of at least or exactly d
function transport(name, truth, s, d, arcs; eq)
    (m, n) = (length(s), length(arcs)); cost = [1.0 + i + 2j for (i, j) in arcs]
    out = [Float64(a[1] == i) for i in 1:m, a in arcs]; into = [Float64(a[2] == j) for j in eachindex(d), a in arcs]
    eq ? add("$name, equalities", truth, cost, [out; -Matrix(1.0I, n, n)], [s; zeros(n)], nn(m + n); A = into, b = d) :
    add("$name, inequalities", truth, cost, [out; -into; -Matrix(1.0I, n, n)], [s; -d; zeros(n)], nn(m + length(d) + n))
end
for eq in (false, true)
    full = [(i, j) for i in 1:2 for j in 1:3]
    transport("transport", O, [10, 12], [4, 5, 6], full; eq)
    transport("transport, supply too small", P, [6, 7], [4, 5, 6], full; eq)
    transport("transport, demand 3 without arc", P, [10, 12], [4, 5, 6], filter(a -> a[2] != 3, full); eq)
    transport("transport, demand 3 of 0 without arc", O, [10, 12], [4, 5, 0], filter(a -> a[2] != 3, full); eq)
    transport("transport, supply 2 without arc", O, [16, 12], [4, 5, 6], filter(a -> a[1] != 2, full); eq)
    transport("transport, supply 2 without arc, 1 too small", P, [14, 12], [4, 5, 6], filter(a -> a[1] != 2, full); eq)
end

# a direction (1, 1, 1, 1) of the feasible set whose cost -0.1 - 1 + 1 + 0.1 is 0, but not if it is summed up with rounding, and
# the same for the right-hand sides of rows whose sum is 0 (these models are feasible, but have no interior point)
for q in (1, 1e-3, 1e5 / 3)
    c4 = q * [-0.1, -1, 1, 0.1]; diffs = [1.0 -1 0 0; 0 1 -1 0; 0 0 1 -1]
    add("rounded cost times $q, free line", O, c4, [diffs; -diffs], ones(6), nn(6))
    add("rounded cost times $q, ray", O, c4, [diffs; -diffs; -Matrix(1.0I, 4, 4)], [ones(6); zeros(4)], nn(10))
    add("rounded cost times $q, ray, equalities", O, c4, [-Matrix(1.0I, 4, 4); 1 -1 0 0; -1 1 0 0], [zeros(4); 1; 1], nn(6); A = [0 1 -1 0; 0 0 1 -1], b = [1, -1])
    add("rounded cost times $q, unbounded in x1", D, c4, [diffs[2:3, :]; -diffs[2:3, :]; -Matrix(1.0I, 4, 4)], [ones(4); zeros(4)], nn(8))
    cycle = [diffs; -1 0 0 1]
    add("rounded right-hand sides times $q", O, [1, 1, 1, 1], [cycle; -Matrix(1.0I, 4, 4)], [q * [0.1, 1, -1, -0.1]; zeros(4)], nn(8))
    add("rounded right-hand sides times $q, strictly feasible", O, [1, 1, 1, 1], [cycle; -Matrix(1.0I, 4, 4)], [q * [0.1, 1, -1, 0.1]; zeros(4)], nn(8))
    add("rounded right-hand sides times $q, infeasible", P, [1, 1, 1, 1], [cycle; -Matrix(1.0I, 4, 4)], [q * [0.1, 1, -1, -0.2]; zeros(4)], nn(8))
end

# zero vectors
add("c = 0, optimal", O, [0, 0], [-I2; 1 1], [0, 0, 1], nn(3))
add("c = 0, infeasible", P, [0, 0], [-I2; 1 1], [0, 0, -1], nn(3))
add("h = 0, optimal", O, [1, 1], [-I2; -1 1], [0, 0, 0], nn(3))
add("h = 0, unbounded", D, [-1, 0], [-I2; -1 1], [0, 0, 0], nn(3))
add("h = 0, x1 + x2 = 1", O, [1, 2], -I2, [0, 0], nn(2); A = [1 1], b = [1])
add("h = 0, x1 + x2 = -1", P, [1, 2], -I2, [0, 0], nn(2); A = [1 1], b = [-1])
add("b = h = 0, optimal", O, [1, 1], -I2, [0, 0], nn(2); A = [1 -1], b = [0])
add("b = h = 0, unbounded", D, [-1, 0], -I2, [0, 0], nn(2); A = [1 -1], b = [0])
add("b = 0, h = 1, unbounded", D, [-1, 0], -I2, [1, 1], nn(2); A = [1 -1], b = [0])
add("c = b = h = 0", O, [0, 0], -I2, [0, 0], nn(2); A = [1 -1], b = [0])

# G a multiple of I
add("G = -I, optimal", O, [1, 2], -1.0I, [0, 0], nn(2); A = [1 1], b = [2])
add("G = -I, infeasible", P, [1, 2], -1.0I, [0, 0], nn(2); A = [1 1], b = [-1])
add("G = -I, unbounded", D, [-1, 0], -1.0I, [0, 0], nn(2); A = [1 -1], b = [0])
add("G = -I, 0 = 1", P, [1, 2], -1.0I, [0, 0], nn(2); A = [0 0], b = [1])
add("G = -I, SOC, no equalities, optimal", O, [2, 1, 1], -1.0I, [0, 1, 1], soc(3))
add("G = -I, SOC, no equalities, unbounded", D, [-1, 0, 0], -1.0I, [0, 1, 1], soc(3))
add("G = 0 I, h outside the SOC", P, [0, 0], 0.0I, [1, 2], soc(2))
add("G = 0 I, h inside the SOC, cost", D, [1, 0], 0.0I, [2, 1], soc(2))

for (name, truth, c, A, b, G, h, cones) in models, form in ("dense", "sparse"), pre in (true, false), resc in (true, false)
    G isa UniformScaling && form == "sparse" && continue
    conv(M) = (M isa UniformScaling ? T(M.λ) * I : form == "sparse" ? sparse(T.(M)) : Matrix{T}(M))
    sys = (pre ? (;) : (; syssolver = S.SymIndefDenseSystemSolver{T}())) # does not need independent equalities
    s = S.Solver{T}(; verbose = false, rescale = resc, preprocess = pre, sys...)
    mod_ = Hypatia.Models.Model{T}(T.(c), conv(A), T.(b), conv(G), T.(h), C.Cone{T}[deepcopy.(cones)...]); out = try S.load(s, mod_); S.solve(s); "$(s.status) $(s.num_iters)" catch err; "THROW_$(typeof(err)) 0" end
    check(io2, "$T structured | $name | $form preprocess=$pre rescale=$resc", s, out, mod_)
    println(io, "$T structured | $name | $form preprocess=$pre rescale=$resc | $out | $truth")
end
close(io); close(io2)
