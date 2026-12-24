# usage: unit.jl <T> <out>. Small models in different units: the first row (or the whole second-order cone) and the
# columns are multiplied by 1e-6, 1 or 1e6 (one constraint also by 1e-12), with or without a
# redundant bound. The status should not depend on that
using LinearAlgebra, Logging
import Hypatia
const S = Hypatia.Solvers; const C = Hypatia.Cones
println(pathof(Hypatia)); Logging.disable_logging(Logging.Error)
T = getfield(Main, Symbol(ARGS[1])); io = open(ARGS[2], "w"); N(n) = C.Cone{T}[C.Nonnegative{T}(n)]
include(joinpath(@__DIR__, "check.jl")); io2 = open(ARGS[end] * ".tsv", "w")
big_x = (T == Float32 ? 1e6 : 1e12) # a solution that is not larger than the tolerances can tell from infinity
cost = (T == Float32 ? 1e5 : 1e10)
# each gives (c, A, b, G, h, cones) for a factor r of the first row, f of the column and with or without the extra row
col(v) = reshape(collect(Float64, v), :, 1); none = zeros(0, 1); neg(n) = Matrix{Float64}(-I, n, n)
opt(e, v...) = e ? [v...] : Float64[] # the extra row
ge(r, f, e) = ([f], none, [], col([-r * f; opt(e, -f)]), [-r * big_x; opt(e, 0)], N(1 + e)) # min x, x >= big (and x >= 0)
ge_dual(r, f, e) = ([-r * big_x; opt(e, 0)], [r * f; opt(e, f)]', [f], neg(1 + e), zeros(1 + e), N(1 + e)) # its dual
le(r, f, e) = ([-cost * f], none, [], col([r * f; opt(e, f)]), [r; opt(e, 2)], N(1 + e)) # max cost x, x <= 1 (and x <= 2)
le_dual(r, f, e) = ([r; opt(e, 2)], [r * f; opt(e, f)]', [cost * f], neg(1 + e), zeros(1 + e), N(1 + e))
soc(r, f, e) = ([-cost * f], none, [], col([0; r * f; opt(e, f)]), [r; 0; opt(e, 2)], C.Cone{T}[C.EpiNormEucl{T}(2); (e ? N(1) : C.Cone{T}[])]) # max cost x, |x| <= 1
pinf(r, f, e) = ([0], none, [], col([-r * f; f; opt(e, f)]), [0; -1; opt(e, 1)], N(2 + e)) # x >= 0 and x <= -1 (and x <= 1)
dinf(r, f, e) = ([-f], none, [], col([-r * f; opt(e, -f)]), [0; opt(e, 1)], N(1 + e)) # max x, x >= 0 (and x >= -1)
for (name, model, want) in (("x >= big", ge, "Optimal"), ("x >= big dual", ge_dual, "Optimal"), ("big x with x <= 1", le, "Optimal"), ("big x with x <= 1 dual", le_dual, "Optimal"),
    ("big x with norm(x) <= 1", soc, "Optimal"), ("0 <= x <= -1", pinf, "PrimalInfeasible"), ("max x with x >= 0", dinf, "DualInfeasible"))
    for r in (1e-12, 1e-6, 1, 1e6), f in (1e-6, 1, 1e6), e in (false, true), resc in (true, false)
        (c, A, b, G, h, K) = model(Float64(r), Float64(f), e)
        r == 1e-12 && (T == Float32 || f != 1 || !(name in ("0 <= x <= -1", "max x with x >= 0"))) && continue
        s = S.Solver{T}(; verbose = false, rescale = resc, iter_limit = 300)
        mod_ = Hypatia.Models.Model{T}(T.(c), Matrix{T}(A), T.(b), T.(G), T.(h), K); out = try S.load(s, mod_); S.solve(s); "$(s.status) $(s.num_iters)" catch err; "THROW $(typeof(err))" end
        check(io2, "$T $name | row=$r col=$f extra=$e resc=$resc", s, out, mod_)
        println(io, "$T $name | row=$r col=$f extra=$e resc=$resc | $out | $want")
    end
end
close(io); close(io2)
