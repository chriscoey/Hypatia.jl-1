# whole solves with the chordal cone: status, iterations, objective, smallest time of repeated solves
module Ex
using LinearAlgebra, Test, Printf
import Random, CliqueTrees
import DataStructures: OrderedDict
import Hypatia
import Hypatia: PolyUtils, Cones, Models, Solvers
const D = joinpath(ENV["HYP"], "examples")
include(joinpath(D, "model_utils.jl"))
include(joinpath(D, "JuMP_utils.jl"))
for ex in ("trussdesign", "maxcut", "nearestpsd", "lovasztheta", "covarianceselection", "optimalpowerflow")
    include(joinpath(D, ex, "JuMP.jl"))
end
end
using .Ex: JuMP, MOI, Hypatia, Random
T = Float64
insts = [
    "trussdesign 20 x 3" => () -> Ex.TrussDesignJuMP{T}(20, 3, :chordal),
    "trussdesign 20 x 5" => () -> Ex.TrussDesignJuMP{T}(20, 5, :chordal),
    "trussdesign 40 x 3" => () -> Ex.TrussDesignJuMP{T}(40, 3, :chordal),
    "maxcut torus 13, dual" => () -> Ex.MaxCutJuMP{T}(13, false, true),
    "maxcut torus 25, dual" => () -> Ex.MaxCutJuMP{T}(25, false, true),
    "maxcut torus 13, completable" => () -> Ex.MaxCutJuMP{T}(13, true, true),
    "maxcut can_292, dual" => () -> Ex.MaxCutJuMP{T}("can_292", false, true),
    "maxcut can_292, completable" => () -> Ex.MaxCutJuMP{T}("can_292", true, true),
    "nearestpsd 200" => () -> Ex.NearestPSDJuMP{T}(200, false, true, true, false),
    "nearestpsd 300" => () -> Ex.NearestPSDJuMP{T}(300, false, true, true, false),
    "nearestpsd 200, completable" => () -> Ex.NearestPSDJuMP{T}(200, true, true, true, false),
    "lovasztheta 101" => () -> Ex.LovaszThetaJuMP{T}(101, false, true),
    "covarianceselection 100, 3" => () -> Ex.CovarianceSelectionJuMP{T}(100, 3, true),
    "covarianceselection 200, 3" => () -> Ex.CovarianceSelectionJuMP{T}(200, 3, true),
    "covarianceselection 100, 10" => () -> Ex.CovarianceSelectionJuMP{T}(100, 10, true),
    "optimalpowerflow 39" => () -> Ex.OptimalPowerFlowJuMP{T}("pglib_opf_case39_epri", true),
    "optimalpowerflow 57" => () -> Ex.OptimalPowerFlowJuMP{T}("pglib_opf_case57_ieee", true),
]
shard = parse(Int, ENV["SHARD"])
for (k, (name, make)) in enumerate(insts)
    k % 6 == shard || continue
    Random.seed!(1); model = Ex.build(make()); best = Inf; local st, it, obj
    JuMP.set_optimizer(model, () -> Hypatia.Optimizer{T}(verbose = false, time_limit = 900)); t0 = time()
    for r in 1:30
        JuMP.optimize!(model)
        s = JuMP.solve_time(model); (r > 1 || s > 60) && (best = min(best, s))
        (st, it, obj) = (JuMP.termination_status(model), JuMP.barrier_iterations(model), JuMP.objective_value(model))
        ((r >= 3 && time() - t0 > 20) || s > 60) && break
    end
    println("R,", name, ",", st, ",", it, ",", round(obj, sigdigits = 9), ",", best); flush(stdout)
end
