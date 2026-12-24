include("common.jl")
using Test
import GenericLinearAlgebra
root = ENV["REPO"]
include(joinpath(root, "test/nativeinstances.jl"))
include(joinpath(root, "test/nativesets.jl"))
T = getfield(Main, Symbol(ENV["REAL"]))
for name in unique(vcat(inst_preproc, inst_infeas, inst_cones_many, inst_cones_few))
    solver = Solvers.Solver{T}(; verbose = false, default_tol_relax = 10)
    reset_study()
    failed = false
    t = @elapsed try
        redirect_stdout(devnull) do
            @testset "$name" begin
                Base.invokelatest(getfield(Main, Symbol(name)), T; solver)
            end
        end
    catch err
        failed = true
    end
    isdefined(solver, :num_iters) || continue
    row("native$T", name, 0, solver.status, solver.num_iters, NaN, Int(failed), t)
end
