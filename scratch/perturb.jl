# statuses of instances whose c and h change by a few rounding errors, for several tolerances, with and without
# the numerical check of the line search. args: number of runs, cases...
using Printf, Random, LinearAlgebra, Test
include(joinpath(@__DIR__, "big.jl"))
import Hypatia.Solvers
println("# ", pkgdir(Hypatia), " ", VERSION, " ", Sys.CPU_NAME, " blas ", BLAS.get_num_threads())
const CHECK = Ref(true)
C.check_numerics(cone::C.Cone{T}) where {T <: Real} = CHECK[] ? C.check_numerics(cone, sqrt(sqrt(eps(T)))) : true
const CAP = Any[]
text = read(joinpath(ROOT, "test", "nativeinstances.jl"), String); old = "Hypatia.Models.Model{T}(c, A, b, G, h, cones, obj_offset = obj_offset)"
module Inst end
Core.eval(Inst, :(const CAP = $CAP))
Core.eval(Inst, :(include_string(@__MODULE__, $(replace(text, old => "(CAP_m = $old; push!(CAP, CAP_m); CAP_m)")), $(joinpath(ROOT, "test", "nativeinstances.jl")))))
instances["ellipsoid-jump-ft"] = ("JuMP", "polymin", (false, :motzkin_ellipsoid, 3, false, true))
instances["ellipsoid-native-ft"] = ("native", "polymin", (false, :motzkin_ellipsoid, 3, false, true))
instances["ellipsoid-native-tt"] = ("native", "polymin", (false, :motzkin_ellipsoid, 3, true, true))
instances["envelope"] = ("native", "polyenvelope", (10, 1, 3, 1, false))
instances["contraction2"] = ("JuMP", "contraction", (2.0, 4, 1e-3, true, false))
function models(name)
    haskey(instances, name) && return [float_model(name)]
    empty!(CAP)
    redirect_stdio(stdout = devnull, stderr = devnull) do; try; Base.invokelatest(getfield(Inst, Symbol(name)), Float64; solver = S.Solver{Float64}(; verbose = false)); catch; end; end
    return [deepcopy(m) for m in CAP]
end
nopre = (; rescale = false, preprocess = false, reduce = false, syssolver = :symindef)
def = (;)
dual = (; syssolver = :dual); primal = (; syssolver = :primal)
sys(o) = haskey(o, :syssolver) ? (; o..., syssolver = o.syssolver == :symindef ? S.SymIndefDenseSystemSolver{Float64}() : S.QRCholDenseSystemSolver{Float64}(; use_dual_form = o.syssolver == :dual)) : o
list = [
    "doublynonnegativetri1" => [(c, r) for c in (def, nopre, primal, dual) for r in (1, 10)],
    "hyporootdettri3" => [(def, r) for r in (1, 10, 100)],
    "wsosinterpepinormone1" => [(nopre, r) for r in (1, 10, 100)],
    "ellipsoid-jump-ft" => [(def, 1), (def, 10)], "ellipsoid-native-ft" => [(def, 1), (def, 10)], "ellipsoid-native-tt" => [(def, 1), (def, 10)],
    "envelope" => [(def, 1), (def, 10)], "contraction2" => [(def, 1)],
    "contraction" => vcat([(def, r) for r in (1, 10, 100, 1000)], [((; tol_abs_opt = t), 1) for t in (1e-4, 1e-3, 1e-2)]),
    "reg1" => [(def, 1), (def, 10)], "reg2" => [(def, 1), (def, 10)], "reg3" => [(def, 1), (def, 10)], "reg4" => [(def, 1), (def, 10)],
    "region" => [(def, 1), (def, 100), (def, 1000)], "func4" => [(def, 1), (def, 100)],
]
num = parse(Int, ARGS[1])
for (name, cases) in list
    (length(ARGS) == 1 || name in ARGS[2:end]) || continue
    for (j, m) in enumerate(models(name)), (opts, relax) in cases, check in (true, false)
        (!check && relax != 1) && continue
        CHECK[] = check; sts = Dict{String, Int}(); its = Int[]; worst = 0.0
        for k in 1:(name == "func4" ? min(num, 4) : num)
            rng = Xoshiro(k); q = deepcopy(m); w = (k == 1 ? 0 : 4 * eps())
            q.c .*= 1 .+ w .* randn(rng, q.n); q.h .*= 1 .+ w .* randn(rng, q.q)
            s = S.Solver{Float64}(; verbose = false, default_tol_relax = relax, sys(opts)...)
            Base.invokelatest() do; S.load(s, q); S.solve(s); end
            st = string(S.get_status(s)) * (k == 1 ? " (unchanged data)" : ""); sts[st] = get(sts, st, 0) + 1; push!(its, S.get_num_iters(s))
            S.get_status(s) == S.Optimal || (worst = max(worst, s.claim_ratios[1]))
        end
        println("PERT ", name, " ", j, " ", opts, " relax ", relax, check ? "" : " NO CHECK", " | ", join(["$v $k" for (k, v) in sort(collect(sts), by = last, rev = true)], ", "), " | iterations ", extrema(its), " largest ratio ", @sprintf("%.2g", worst)); flush(stdout)
    end
end
