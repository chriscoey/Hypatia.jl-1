# Which solves throw? The same random models for every build: single and several cones, F32 and F64,
# at tolerances from the defaults to unreachable, plus models with extreme data
using LinearAlgebra, Random, Logging
import Hypatia
const S = Hypatia.Solvers; const C = Hypatia.Cones
println(pathof(Hypatia)); Logging.disable_logging(Logging.Error)
SYS = get(ENV, "SYS", ""); opts(T) = SYS == "" ? (;) : SYS == "PredOrCent" ? (; stepper = S.PredOrCentStepper{T}()) : (; syssolver = getfield(S, Symbol(SYS)){T}(), reduce = false)
(N, out) = (parse(Int, ARGS[1]), ARGS[2])
io = open(out, "w")
tab = Dict{Any, Dict{Any, Int}}()
function rec(group, id, f)
    r = try
        s = f(); string(s.status, " ", s.num_iters, " ", (isdefined(s, :point) ? hash(s.point.vec) : "no point"))
    catch err
        string("THROW ", first(split(sprint(showerror, err), '\n')))
    end
    println(io, "$group | $id | $r")
    key = startswith(r, "THROW") ? first(r, 60) : "returns"
    d = get!(tab, group, Dict()); d[key] = get(d, key, 0) + 1
end
function mk(T, seed, multi)
    Random.seed!(seed)
    one_(j) = j <= 1 ? C.EpiNormEucl{T}(rand(3:5)) : j == 2 ? C.EpiPerSquare{T}(rand(3:5)) : j == 3 ? C.PosSemidefTri{T, T}(6) : j == 4 ? C.HypoPerLog{T}(rand(3:5)) : C.Nonnegative{T}(3)
    Ks = C.Cone{T}[one_(rand(0:5)) for _ in 1:(multi ? rand(2:4) : 1)]
    q = sum(C.dimension, Ks); k = rand(1:2); G = randn(q, k); M = 10.0^rand(0:3)
    return (T.(randn(k)), zeros(T, 0, k), T[], T.(G), T.(randn(q) .* M), Ks)
end
for T in (Float32, Float64), relax in (1, 1e-3, 1e-6), multi in (false, true), seed in 1:N
    rec("$T relax=$relax", "multi=$multi seed=$seed", () -> begin
        s = S.Solver{T}(; verbose = false, default_tol_relax = T(relax), iter_limit = 300, opts(T)...)
        S.load(s, Hypatia.Models.Model{T}(mk(T, seed, multi)...)); S.solve(s); s
    end)
end
for T in (Float32, Float64), e in (0.25, 0.4, 0.5, 0.6, 0.75, 0.9), resc in (true, false), kind in 1:4
    M = floatmax(T)^T(e)
    d = kind == 1 ? (T[M], zeros(T, 0, 1), T[], fill(-one(T), 1, 1), T[-1]) : kind == 2 ? (T[1], zeros(T, 0, 1), T[], fill(-one(T), 1, 1), T[-M]) :
        kind == 3 ? (T[M], zeros(T, 0, 1), T[], fill(-one(T), 1, 1), T[-M]) : (T[1], zeros(T, 0, 1), T[], fill(-M, 1, 1), T[-1])
    rec("$T extreme data", "kind=$kind e=$e resc=$resc", () -> begin
        s = S.Solver{T}(; verbose = false, rescale = resc, iter_limit = 300, opts(T)...)
        S.load(s, Hypatia.Models.Model{T}(d..., C.Cone{T}[C.Nonnegative{T}(1)])); S.solve(s); s
    end)
end
close(io)
for g in sort(collect(keys(tab))); println(rpad(g, 24), join(["$k: $v" for (k, v) in sort(collect(tab[g]))], ", ")); end
