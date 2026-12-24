using Test, LinearAlgebra
import Hypatia
import Hypatia.Solvers
import Hypatia.Cones
import Hypatia.Cones.Cone
println(pathof(Hypatia))
all_reals = [Float32, Float64, BigFloat]
@testset "all" begin
    @testset "step search, $T" for T in all_reals
        # every step length is acceptable at the initial point if the directions are zero
        cones = Cone{T}[Cones.Nonnegative{T}(2)]
        data = (zeros(T, 1), zeros(T, 0, 1), T[], ones(T, 2, 1), ones(T, 2))
        solver = Solvers.Solver{T}(; verbose = false, iter_limit = 0)
        Solvers.load(solver, Hypatia.Models.Model{T}(data..., cones))
        Solvers.solve(solver)
        (point, model, stepper) = (solver.point, solver.model, solver.stepper)
        (; dir_cent, dir_centadj, dir_pred, dir_predadj, searcher) = stepper
        for dir in (dir_cent, dir_centadj, dir_pred, dir_predadj)
            dir.vec .= 0
        end
        alphas = searcher.alpha_sched
        logs = log1p.(-alphas)
        @test alphas[1] ≈ T(0.9999)
        @test 0.0005 <= alphas[end] < 0.0005 / 0.75
        @test all(logs[2:end] ./ logs[1:(end - 1)] .≈ T(0.75))
        @test Solvers.search_alpha(point, model, stepper) == alphas[1]
        # the search starts two values above the last step
        searcher.prev_sched = 10
        @test Solvers.search_alpha(point, model, stepper) == alphas[8]
        @test searcher.prev_sched == 8
        # a failed search does not change where the next one starts
        point.tau[] *= -1
        @test iszero(Solvers.search_alpha(point, model, stepper))
        @test searcher.prev_sched == 8
        point.tau[] *= -1
        # a search for a centering step starts from the longest step
        stepper.cent_only = true
        @test Solvers.search_alpha(point, model, stepper) == alphas[1]
    end

end
