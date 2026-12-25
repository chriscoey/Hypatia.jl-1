# the smaller standard instances in other units: every column, equality, inequality or cone, the objective and
# the right-hand side are multiplied by random powers of ten. Iterations and status of the default solver.
include(joinpath(@__DIR__, "../../examples/Examples.jl"))
import Hypatia
import Hypatia.Cones
using Main.Examples
using LinearAlgebra, SparseArrays, Random, Printf
const S = Hypatia.Solvers
const Models = Hypatia.Models
const T = Float64
struct Captured <: Exception end
const CAPTURE = Ref(false)
const MODEL = Ref{Any}(nothing)
function S.check_options(solver::S.Solver)
    # the constructor also calls this, before a model is loaded
    if CAPTURE[] && isdefined(solver, :orig_model)
        MODEL[] = solver.orig_model
        throw(Captured())
    end
    return
end
function in_units(o, width, rng)
    unit(n...) = exp10.(width .* (2 .* rand(rng, T, n...) .- 1))
    (x, y, z) = (unit(o.n), unit(o.p), ones(T, o.q))
    for (cone, idxs) in zip(o.cones, o.cone_idxs)
        z[idxs] .= cone isa Cones.Nonnegative ? unit(length(idxs)) : unit()
    end
    (obj, rhs) = (unit(), unit())
    A = Diagonal(y) * o.A * Diagonal(x)
    G = Diagonal(z) * o.G * Diagonal(x)
    return Models.Model{T}(o.c .* x .* obj, A, o.b .* y .* rhs, G, o.h .* z .* rhs, deepcopy(o.cones))
end
test_insts = Examples.get_test_instances()
insts = Examples.include(joinpath(@__DIR__, "../../benchmarks/standard/instances.jl"))
println("inst,width,seed,status,iters,time")
for i in parse.(Int, split(ENV["UNIT_INSTANCES"]))
    (model_type, example, inst) = insts[i]
    ex_type = first(test_insts[model_type][example]){T}
    MODEL[] = nothing
    CAPTURE[] = true
    try
        Examples.run_instance(ex_type, inst...; default_options = (; verbose = false), test = false, verbose = false)
    catch e
        e isa Captured || println("# $i ", first(sprint(showerror, e), 300))
    end
    CAPTURE[] = false
    isnothing(MODEL[]) && (println("# $i no model"); continue)
    for (width, seed) in ((0, 1), (1, 1), (1, 2), (2, 1), (2, 2))
        try
            solver = S.Solver{T}(; verbose = false, time_limit = 60, reduce = get(ENV, "NOREDUCE", "") != "true")
            S.load(solver, in_units(MODEL[], width, Xoshiro(1000 * i + seed)))
            S.solve(solver)
            @printf("%d,%d,%d,%s,%d,%.3f\n", i, width, seed, solver.status, solver.num_iters, solver.solve_time)
        catch e
            println("# $i $width $seed ", first(sprint(showerror, e), 300))
        end
        flush(stdout)
    end
end
