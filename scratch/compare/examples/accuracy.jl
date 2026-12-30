# usage: julia accuracy.jl RUNS MODEL... Example models (set:number of heldout.jl or heldout2.jl, or example:arguments), solved
# RUNS times with c changed by rounding errors, with the default form and, if the solver has the option, both forms
include(joinpath(@__DIR__, "..", "..", "..", "examples", "Examples.jl"))
import Hypatia; using LinearAlgebra, Main.Examples; const S = Hypatia.Solvers; const T = Float64
BLAS.set_num_threads(1)
include(joinpath(@__DIR__, "..", "row.jl"))
# a system solver that only keeps the model the example builds
struct Grab{T} <: S.SystemSolver{T} end
const MODEL = Ref{Any}(nothing); S.load(::Grab, solver::S.Solver) = (MODEL[] = solver.orig_model; error("grabbed"))
const TI = Examples.get_test_instances()
const LIST = [(set, i, inst) for set in ("heldout", "heldout2") for (i, inst) in enumerate(Examples.include(joinpath(@__DIR__, "$set.jl")))]
function get_model(mt, ex, args)
    MODEL[] = nothing
    noreduce = hasfield(S.Solver{T}, :reduce) ? (; reduce = false) : (;)
    try Examples.run_instance(first(TI[mt][ex]){T}, args...; default_options = (; verbose = false, syssolver = Grab{T}(), preprocess = false, noreduce...), test = false, verbose = false) catch end
    return MODEL[]
end
using Random
function find(name)
    (a, b) = split(name, ":"; limit = 2)
    a in ("heldout", "heldout2") && return only(inst for (set, i, inst) in LIST if set == a && i == parse(Int, b))
    for mt in ("native", "JuMP"), (_, sub) in (haskey(TI[mt], a) ? TI[mt][a][2] : ()), x in sub
        replace(string(x[1]), " " => "") == b && return (mt, String(a), length(x) > 1 && x[2] isa Symbol ? (x[1], x[2]) : (x[1],))
    end
    error("no model $name")
end
const HAS_FORMS = applicable(Core.kwcall, (; use_dual_form = true), S.QRCholDenseSystemSolver{T})
for name in ARGS[2:end]
    o = get_model(find(name)...); c = copy(o.c)
    for form in ("default", "dual", "primal"), r in 1:parse(Int, ARGS[1])
        kw = (HAS_FORMS && form != "default" ? (; use_dual_form = (form == "dual")) : (;))
        o.c .= c .* (1 .+ (r > 1) * 1e-14 .* randn(MersenneTwister(r), length(c)))
        s = S.Solver{T}(; verbose = false, time_limit = 300, syssolver = S.QRCholDenseSystemSolver{T}(; kw...)); S.load(s, o)
        try Base.invokelatest(S.solve, s) catch e; println(name, ": ", first(sprint(showerror, e), 200)) end
        (p, d) = isnothing(s.measures) ? (NaN, NaN) : (S.get_primal_obj(s), S.get_dual_obj(s))
        row("accuracy", "$name $form $r", S.get_status(s), S.get_num_iters(s), p, d, nothing, "-")
    end
end
