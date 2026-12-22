# models found by the readers, with the known answer
import Hypatia; using LinearAlgebra, SparseArrays; const S = Hypatia.Solvers; const Cn = Hypatia.Cones
println(pathof(Hypatia))
function st(c, A, b, G = zeros(1, length(c)), h = [1.0]; T = Float64, kw...)
    m = Hypatia.Models.Model{T}(T.(c), T.(A), T.(b), T.(G), T.(h), Cn.Cone{T}[Cn.Nonnegative{T}(length(h))])
    s = S.Solver{T}(; verbose = false, iter_limit = 60, kw...); S.load(s, m)
    try; S.solve(s); catch e; return "passed the check, then $(typeof(e))"; end; return "$(s.status) $(round(S.get_primal_obj(s); sigdigits = 9))"
end
show_(nm, want, args...; kw...) = println(rpad(nm, 34), " want ", rpad(want, 16), " got ", st(args...; kw...), " | reduce=false ", st(args...; reduce = false, kw...))
for Y in (1e3, 1e4, 1e6, 1e9)
    show_("cost Y = $Y next to small", "Optimal", [Y + 1/3, 2, 1, 1/2], [1 1 1 0; 0 1 0 1/2; 0 1 1 0], [3, 3/2, 2])
end
show_("1e6, 3e6", "Optimal", [1e6, 3e6], [1 3], [1])
A1 = [20000.0 20000; 60000 40000; 0 1]; b1 = [4e7, 1.2e8, 0]; A2 = [1e6 1e6; 3e6 -1e6; 0 1]; b2 = [1e11, 3e11, 0]
show_("primal, x = [2000, 0]", "Optimal", zeros(2), A1, b1); show_("primal, x = [1e5, 0]", "Optimal", zeros(2), A2, b2)
show_("its transpose", "Optimal", b2, A2', zeros(2))
show_("unused third variable", "Optimal", [1.0, 0, 0], [1e-9 0 0], [1.0], [1.0 1e-8 0], [1.0])
show_("nearly parallel cost", "not Optimal", [0, 1.0], [100.0 100], [0.0], [1.0 1 + 3e-10], [1e4])
show_("scaled by 1e26", "PrimalInconsist.", [0.0], fill(1e26, 2, 1), [0.0, 1])
for T in (Float64, Float32); M = floatmax(T)
    show_("huge, contradiction $T", "PrimalInconsist.", zeros(2), [1 0; 0 1; 0.6875 -0.6875], M .* T[0.75, 0.75, 0.25]; T, rescale = false)
    show_("huge, solvable $T", "Optimal", zeros(2), [0.5 0.5; 0.5 -0.5; 0.5 0], M .* T[0.75, 0, 0.375]; T, rescale = false)
end
for d in (0.01, 0.1, 1); show_("Float32, costs 0, $d of equal columns", "DualInconsistent", [0, 1, d], [1 1 1; 1 1 + 1f-3 1], [3, 3 + 1f-3]; T = Float32); end
for d in (1e-3, 1e-6); show_("nearly parallel rows $d", "Optimal", zeros(2), [1 1; 1 1 + d; 2 2 + d], [2, 2 + d, 4 + d]); end
