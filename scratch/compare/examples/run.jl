# usage: julia run.jl PART PARTS. 210 example models (heldout.jl, heldout2.jl) with the default solver, 60 seconds each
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
(part, parts) = parse.(Int, ARGS)
for k in part:parts:length(LIST)
    (set, i, (mt, ex, args)) = LIST[k]; id = "$set $i $ex"
    try
        o = get_model(mt, ex, args)
        o === nothing && (row("examples", id, "NOMODEL", 0, NaN, NaN, nothing, "-"); continue)
        s = S.Solver{T}(; verbose = false, time_limit = 60); S.load(s, o); Base.invokelatest(S.solve, s)
        r = S.get_status(s)
        (p, d) = isnothing(s.measures) ? (NaN, NaN) : (S.get_primal_obj(s), S.get_dual_obj(s))
        row("examples", id, r, S.get_num_iters(s), p, d, nothing, "-")
    catch e
        row("examples", id, "ERROR", 0, NaN, NaN, nothing, "-")
        println(id, ": ", first(sprint(showerror, e), 200))
    end
end
