# usage: special.jl <T> <out>. Models with interior points on both sides for which an ill-posed condition could hold by mistake, and solvable models without
# interior points (1 <= x <= 1, dependent rows), whose multipliers are not bounded
using LinearAlgebra, Logging, Random
import Hypatia
const S = Hypatia.Solvers; const C = Hypatia.Cones
println(pathof(Hypatia)); Logging.disable_logging(Logging.Error)
T = getfield(Main, Symbol(ARGS[1])); io = open(ARGS[2], "w"); include(joinpath(@__DIR__, "check.jl")); io2 = open(ARGS[end] * ".tsv", "w")
nn(k) = C.Nonnegative{T}(k); models = Any[]
add(name, truth, c, G, h, cones...; A = zeros(0, length(c)), b = Float64[]) = push!(models, (name, truth, c, A, b, G, h, cones))
O = "Optimal"
for n in (10, 100, 1000)
    add("interior: min sum x, x >= +-1, n=$n", O, ones(n), -Matrix(1.0I, n, n), [(-1.0)^i for i in 1:n], nn(n))
    add("interior: min sum x, x >= 0, n=$n", O, ones(n), -Matrix(1.0I, n, n), zeros(n), nn(n))
    Random.seed!(n); A = [ones(1, n); randn(2, n)]
    add("interior: transport like, bounds 1e4, n=$n", O, rand(n), [-Matrix(1.0I, n, n); Matrix(1.0I, n, n)], [zeros(n); fill(1e4, n)], nn(2n); A, b = A * ones(n))
end
for k in 1:2:13 # the multipliers are 1 / a
    a = 10.0^-k; add("multipliers 1e$k", O, [0, 1], [1 1; -1 -1-a], [1, -1], nn(2))
end
for k in 1:2:13 # the solution is 10^k and the multipliers are at most 1
    add("solution 1e$k", O, [1.0], [-1.0;;], [-10.0^k], nn(1))
    add("solution 1e$k with cost 0", O, [0.0], [-1.0;;], [-10.0^k], nn(1))
    add("solution (1, 1e$k) with cost x1", O, [1.0, 0], [-1.0 0; 0 -1], [-1, -10.0^k], nn(2))
    add("solution 1e$k of 1e-$k x >= 1 with cost y >= 1", O, [0.0, 1], [-10.0^-k 0; 0 -1], [-1, -1], nn(2))
end
add("no interior: 1 <= x <= 1", O, [1.0], [1.0; -1;;], [1, -1], nn(2))
add("no interior: 1 <= x <= 1, cost 0", O, [0.0], [1.0; -1;;], [1, -1], nn(2))
add("no interior: 1 <= x1 <= 1, x2 >= 0", O, [1.0, 1], [1.0 0; -1 0; 0 -1], [1, -1, 0], nn(3))
add("no interior: x1 + x2 <= 1 >= 1 <= 1, x >= 0", O, [1.0, 2], [1.0 1; -1 -1; 1 1; -1 0; 0 -1], [1, -1, 1, 0, 0], nn(5))
add("dependent rows twice", O, [1.0, 2], -Matrix(1.0I, 2, 2), [0, 0], nn(2); A = [1.0 1; 1 1], b = [2, 2])
add("dependent rows, scaled", O, [1.0, 2, 3], -Matrix(1.0I, 3, 3), [0, 0, 0], nn(3); A = [1.0 1 0; 3 3 0; 0 1 1; 1 2 1], b = [2, 6, 2, 4])
add("dependent columns", O, [1.0, 1], [-1.0 -1; 1 1], [-1, 3], nn(2))
add("SOC touching the boundary", O, [1.0, 0], [-1.0 0; -1 0; 0 -1], [0, 0, 0], C.EpiNormEucl{T}(3))
for (name, truth, c, A, b, G, h, cones) in models, pre in (true, false), resc in (true, false)
    sys = (pre ? (;) : (; syssolver = S.SymIndefDenseSystemSolver{T}()))
    s = S.Solver{T}(; verbose = false, rescale = resc, preprocess = pre, sys...)
    mod_ = Hypatia.Models.Model{T}(T.(c), Matrix{T}(A), T.(b), Matrix{T}(G), T.(h), C.Cone{T}[deepcopy.(cones)...])
    out = try S.load(s, mod_); S.solve(s); "$(s.status) $(s.num_iters)" catch err; "THROW_$(typeof(err)) 0" end
    check(io2, "$T special | $name | preprocess=$pre rescale=$resc", s, out, mod_)
    println(io, "$T special | $name | preprocess=$pre rescale=$resc | $out | $truth")
end
close(io); close(io2)
