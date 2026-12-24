# the native test instances with the default tolerances
include(joinpath(@__DIR__, "study.jl"))
using Test
root = ENV["REPO"]
include(joinpath(root, "test/nativeinstances.jl"))
include(joinpath(root, "test/nativesets.jl"))
wanted = split(ENV["VARIANTS"])
inst_list = vcat(inst_preproc, inst_infeas, inst_cones_many)
for name in inst_list, (v, opts) in VARIANTS
    v in wanted || continue
    relax = (name in ("doublynonnegativetri1", "hyporootdettri3") ? 100 : nothing)
    solver = Solvers.Solver{Float64}(; verbose = false, default_tol_relax = relax, stepper = make_stepper(Float64, opts))
    ts = Test.DefaultTestSet(name)
    failed = false
    try
        @testset "$name" begin
            Base.invokelatest(getfield(Main, Symbol(name)), Float64; solver)
        end
    catch err
        failed = true
    end
    if isdefined(solver.stepper, :searcher)
        row(name, v, solver, failed ? 1.0 : 0.0)
    else
        println("NOSTEP,$name,$v,$(solver.status)")
    end
end
