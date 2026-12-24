# usage: large.jl <T> <out>. Linear models whose objective and right-hand side are both of size M, where the rescaling of the solver changes the relative residual
# of a certificate from about 1 / M to M^-1.5: min M x + y, x >= M, 0 <= y <= 1, its dual, and the mirror image max M x + y, x <= M, 0 <= y <= 1; and intervals
# 1 - w <= x <= 1 without objective, which have interior points of both problems, but only just, stopped by themselves or at the initial point
using LinearAlgebra, Logging
import Hypatia
const S = Hypatia.Solvers; const C = Hypatia.Cones
println(pathof(Hypatia)); Logging.disable_logging(Logging.Error)
T = getfield(Main, Symbol(ARGS[1])); io = open(ARGS[2], "w"); include(joinpath(@__DIR__, "check.jl")); io2 = open(ARGS[end] * ".tsv", "w")
none = zeros(0, 2); models = Any[]
for M in (T == Float32 ? (1e2, 1e3, 1e4, 1e5, 1e6) : (1e4, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12))
    (c, G, h) = ([M, 1], [-1.0 0; 0 -1; 0 1], [-M, 0, 1])
    push!(models, ("min M x + y, x >= M, M=$M", c, none, Float64[], G, h))
    push!(models, ("dual of it, M=$M", h, Matrix(G'), -c, -Matrix(1.0I, 3, 3), zeros(3)))
    push!(models, ("max M x + y, x <= M, M=$M", -c, none, Float64[], -G, [M, 1, 0]))
end
for k in (T == Float32 ? (5, 10, 15, 20) : (10, 20, 30, 41))
    push!(models, ("interval of width 2^-$k", [0.0], zeros(0, 1), Float64[], [1.0; -1;;], [1, -1 + 2.0^-k]))
end
for (name, c, A, b, G, h) in models, resc in (true, false), lim in (startswith(name, "interval") ? (300, 0) : (300,))
    s = S.Solver{T}(; verbose = false, rescale = resc, iter_limit = lim)
    mod_ = Hypatia.Models.Model{T}(T.(c), Matrix{T}(A), T.(b), Matrix{T}(G), T.(h), C.Cone{T}[C.Nonnegative{T}(length(h))])
    out = try S.load(s, mod_); S.solve(s); "$(s.status) $(s.num_iters)" catch err; "THROW_$(typeof(err)) 0" end
    check(io2, "$T large | $name | limit=$lim rescale=$resc", s, out, mod_)
    println(io, "$T large | $name | limit=$lim rescale=$resc | $out | Optimal")
end
close(io); close(io2)
