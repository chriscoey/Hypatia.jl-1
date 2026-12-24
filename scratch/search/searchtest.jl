using Test, LinearAlgebra
import Hypatia
import Hypatia.Solvers
import Hypatia.Cones
import Hypatia.Cones.Cone
println(pathof(Hypatia))
all_reals = [Float32, Float64, BigFloat]
@testset "all" begin
    @testset "step search, $T" for T in all_reals
        # solver at the initial point for minimizing 0 over nonnegative rows
        function initial_solver(dims::Vector{Int})
            q = sum(dims)
            cones = Cone{T}[Cones.Nonnegative{T}(dim) for dim in dims]
            data = (zeros(T, 1), zeros(T, 0, 1), T[], ones(T, q, 1), ones(T, q))
            solver = Solvers.Solver{T}(; verbose = false, rescale = false, iter_limit = 0)
            Solvers.load(solver, Hypatia.Models.Model{T}(data..., cones))
            Solvers.solve(solver)
            return solver
        end

        # if the directions are zero, every step length is acceptable at the initial point
        solver = initial_solver([2])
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

        # proximity of a point with s = 1, τ = 1 and mean product 1
        function is_accepted(dims::Vector{Int}, z::Vector{T}, kap::T)
            solver = initial_solver(dims)
            cand = solver.stepper.temp
            foreach(s_k -> s_k .= 1, cand.primal_views)
            (cand.tau[], cand.kap[]) = (1, kap)
            split_z = [z[(stop - dim + 1):stop] for (dim, stop) in zip(dims, cumsum(dims))]
            copyto!.(cand.dual_views, split_z)
            return Solvers.check_cone_points(solver.model, solver.stepper)
        end
        # the partition of the rows into cones does not matter
        z = T[fill(1.4, 8); fill(0.6, 8)]
        for dims in ([16], [8, 8], [4, 12], fill(1, 16))
            @test is_accepted(dims, z, one(T))
        end
        # the proximity of each row and of τ and κ is below 1
        @test is_accepted([2], T[1.995, 0.005], one(T))
        @test is_accepted([2], T[0.5, 0.505], T(1.995))
        @test !is_accepted([2], T[2.1, 0.45], T(0.45))
        @test !is_accepted([2], T[0.45, 0.45], T(2.1))
    end

end
