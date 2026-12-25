#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
run native instance tests from test/nativeinstances.jl and display basic benchmarks
=#

using Test
using Printf
import Hypatia
import Hypatia.Solvers
include(joinpath(@__DIR__, "nativeinstances.jl"))
include(joinpath(@__DIR__, "nativesets.jl"))

# default options to solvers
default_options = (
    # verbose = true,
    verbose = false,
)

all_reals = [Float32, Float64, BigFloat]
diff_reals = [Float64, BigFloat]

string_nameof(T) = string(nameof(T))

function test_instance_solver(
    inst_name::String,
    T::Type{<:Real},
    options::NamedTuple,
    test_info::String = "",
)
    test_info = "$inst_name $T $test_info"
    @testset "$test_info" begin
        println(test_info, " ...")
        solver = Solvers.Solver{T}(; options...)
        test_time = @elapsed eval(Symbol(inst_name))(T, solver = solver)
        @printf("%8.2e seconds\n", test_time)
    end
    return nothing
end

# system solver with inaccurate solutions, to test the refinement of the directions
struct InaccurateSystemSolver{T <: Real} <: Solvers.SystemSolver{T}
    syssolver::Solvers.SymIndefDenseSystemSolver{T}
    perturb!::Function # of the solution, given whether it is for the refinement
end

function Solvers.load(s::InaccurateSystemSolver, solver::Solvers.Solver)
    Solvers.load(s.syssolver, solver)
    return s
end

function Solvers.update_lhs(s::InaccurateSystemSolver, solver::Solvers.Solver)
    return Solvers.update_lhs(s.syssolver, solver)
end

function Solvers.solve_system(s::InaccurateSystemSolver, solver::Solvers.Solver, sol, rhs)
    Solvers.solve_system(s.syssolver, solver, sol, rhs)
    s.perturb!(sol, rhs === solver.stepper.temp)
    return sol
end

# system solver that fails in the second iteration
struct FailingLHSSystemSolver{T <: Real} <: Solvers.SystemSolver{T}
    syssolver::Solvers.SystemSolver{T}
end

function Solvers.load(s::FailingLHSSystemSolver, solver::Solvers.Solver)
    Solvers.load(s.syssolver, solver)
    return s
end

function Solvers.update_lhs(s::FailingLHSSystemSolver, solver::Solvers.Solver)
    return Solvers.update_lhs(s.syssolver, solver) && solver.num_iters < 1
end

function Solvers.solve_system(s::FailingLHSSystemSolver, solver::Solvers.Solver, sol, rhs)
    return Solvers.solve_system(s.syssolver, solver, sol, rhs)
end

# system solver that cannot be loaded, to test an interrupted setup
struct FailingSystemSolver{T <: Real} <: Solvers.QRCholSystemSolver{T} end

Solvers.load(::FailingSystemSolver, ::Solvers.Solver) = error("load failed")

@testset "native tests" begin
    @testset "printing" begin
        cones = Hypatia.Cones.Cone{Float64}[
            Hypatia.Cones.EpiNormEucl{Float64}(3),
            Hypatia.Cones.Nonnegative{Float64}(2),
            Hypatia.Cones.EpiNormEucl{Float64}(3),
            Hypatia.Cones.EpiNormEucl{Float64}(4),
        ]
        c = Float64[1, 0, 0, 1, 1, 1, 0, 0, 1, 0, 0, 0]
        # the second equality is twice the first one
        A = Float64[0 1 0 0 0 0 0 0 0 0 0 0; 0 2 0 0 0 0 0 0 0 0 0 0]
        model = Hypatia.Models.Model{Float64}(c, A, [1.0, 2.0], -1.0I, zeros(12), cones)
        sizes = "12 variables, 2 equality constraints and 4 cones"
        @test repr(model) == "$(typeof(model)) with $sizes"

        solver = Solvers.Solver{Float64}()
        @test repr(solver) == "$(typeof(solver)): NotLoaded"
        Solvers.load(solver, model)
        @test repr(solver) == "$(typeof(solver)): Loaded; $sizes"
        function get_log(solver)
            return mktemp() do path, io
                redirect_stdout(() -> Solvers.solve(solver), io)
                flush(io)
                return read(path, String)
            end
        end
        log = get_log(solver)
        @test occursin(
            """
            Problem with $sizes:
            3-dimensional Euclidean norm cone (2 times).
            2-dimensional nonnegative cone.
            4-dimensional Euclidean norm cone.
            Solving with 12 variables and 1 equality constraint after preprocessing.
            """,
            log,
        )
        @test repr(solver) == "$(typeof(solver)): Optimal; $sizes"

        # nothing to preprocess, and one iteration
        model = Hypatia.Models.Model{Float64}(
            Float64[1, 0, 0],
            zeros(0, 3),
            Float64[],
            -1.0I,
            zeros(3),
            cones[1:1],
        )
        solver = Solvers.Solver{Float64}(iter_limit = 1)
        Solvers.load(solver, model)
        log = get_log(solver)
        @test occursin("3 variables, 0 equality constraints and 1 cone:\n3-dim", log)
        @test !occursin("after preprocessing", log)
        @test occursin("after 1 iteration and", log)
    end

    @testset "rescaling $T" for T in all_reals
        c = T[0, -16, 0, 0]
        b = T[0, -4, 0]
        h = T[0, -1, 0, -4, 0, 0, -256]
        A = sparse(Int32[1, 2, 1, 2], Int32[1, 1, 3, 3], T[-16, -1, -1, 4], 3, 4)
        # a stored zero in the last column, two orthant rows, then two cones, which have one scale
        G = sparse([1, 2, 4, 3, 6], [1, 4, 3, 2, 1], T[-4, -0.0, -64, -4, -1], 7, 4)
        cones = [Cones.Nonnegative{T}(2), Cones.EpiNormEucl{T}(3), Cones.EpiNormEucl{T}(2)]
        groups = [[1], [2], [3], [4], [5], [6], [7], [8], [9], 10:12, 13:14, [15]]

        # the scaled embedding, given the units of its columns, rows and tau
        function scaled_embedding(Am, Gm, x_unit, y_unit, z_unit, tau_unit)
            model = Hypatia.Models.Model{T}(
                x_unit .* c * tau_unit,
                Diagonal(y_unit) * Am * Diagonal(x_unit),
                y_unit .* b * tau_unit,
                Diagonal(z_unit) * Gm * Diagonal(x_unit),
                z_unit .* h * tau_unit,
                cones,
            )
            solver = Solvers.Solver{T}(verbose = false)
            solver.model = model
            (c_new, A_new, h_new) = (model.c, model.A, model.h)
            @test Solvers.rescale_data(solver)
            (x_scale, z_scale) = (solver.c_scale, solver.h_scale)
            @test z_scale[3] == z_scale[4] == z_scale[5] && z_scale[6] == z_scale[7]
            @test solver.model.A ≈ Diagonal(solver.b_scale) \ A_new / Diagonal(x_scale)
            @test solver.model.c ≈ c_new ./ x_scale * solver.tau_scale
            @test solver.model.h ≈ h_new ./ z_scale * solver.tau_scale
            model = solver.model
            lower = zeros(T, 15, 15)
            lower[5:7, 1:4] = model.A
            lower[8:14, 1:4] = model.G
            lower[15, 1:14] = vcat(model.c, model.b, model.h)
            return lower + lower'
        end

        # the nonzeros of each row have root mean square 1
        ones_ = (ones(T, 4), ones(T, 3), ones(T, 7), one(T))
        K = scaled_embedding(A, G, ones_...)
        for group in groups
            v = filter(!iszero, K[group, :])
            isempty(v) || @test sum(abs2, v) / length(v) ≈ 1 rtol = 0.15
        end
        # the scaled embedding does not depend on how A and G are stored or on the units
        @test scaled_embedding(Matrix(A), G, ones_...) ≈ K
        @test scaled_embedding(A, Matrix(G), ones_...) ≈ K
        units = (T[2, 1000, 1, 0.01], T[1e-3, 5, 1], T[7, 1, 30, 30, 30, 0.1, 0.1], T(100))
        @test scaled_embedding(A, G, units...) ≈ K rtol = 0.2
    end

    @testset "rescaling with wider entries" begin
        # the square root of an entry beyond floatmax(Float32) is representable
        T = Float32
        for G in (sparse(fill(-1e40, 1, 1)), Matrix{Real}(fill(-1e40, 1, 1)), -1e40 * I)
            solver = Solvers.Solver{T}(verbose = false)
            cones = [Cones.Nonnegative{T}(1)]
            solver.model =
                Hypatia.Models.Model{T}(T[0], zeros(T, 0, 1), T[], G, T[0], cones)
            Hypatia.Models.convert_operators!(solver.model, false)
            @test Solvers.rescale_data(solver)
            @test solver.c_scale ≈ solver.h_scale ≈ T[1e20]
        end
        # the absolute value of typemin(Int32) is not an Int32
        for G in (sparse(fill(typemin(Int32), 1, 1)), fill(typemin(Int32), 1, 1))
            solver = Solvers.Solver{T}(verbose = false)
            cones = [Cones.Nonnegative{T}(1)]
            solver.model =
                Hypatia.Models.Model{T}(T[1], zeros(T, 0, 1), T[], G, T[-1], cones)
            @test Solvers.rescale_data(solver)
            @test solver.c_scale[1] * solver.h_scale[1] ≈ T(2)^31 rtol = 0.1
        end
        # the entries have type T after rescaling
        for G in (sparse(fill(-1e40, 1, 1)), fill(-1e40, 1, 1), -1e40 * I),
            syssolver in
            (Solvers.QRCholDenseSystemSolver{T}(), Solvers.SymIndefDenseSystemSolver{T}())

            cones = Cone{T}[Cones.Nonnegative{T}(1)]
            model =
                Hypatia.Models.Model{T}(T[1e20], zeros(T, 0, 1), T[], G, T[-1e20], cones)
            solver = Solvers.Solver{T}(; verbose = false, syssolver)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.Optimal
            @test Solvers.get_primal_obj(solver) ≈ 1
        end
    end

    @testset "repeated setup" begin
        T = Float64
        # a solve that reuses the setup starts from the same state as the first solve
        cones = Cone{T}[Cones.EpiNormEucl{T}(3)]
        (A, b) = (T[1 1 1], T[4])
        model = Hypatia.Models.Model{T}(T[4, 2, 1], A, b, -one(T) * I, zeros(T, 3), cones)
        solver = Solvers.Solver{T}(verbose = false)
        Solvers.load(solver, model)
        Solvers.solve(solver)
        @test Solvers.get_status(solver) == Solvers.Optimal
        @test solver.reuse_setup
        (iters, obj) = (Solvers.get_num_iters(solver), Solvers.get_primal_obj(solver))
        Solvers.modify_b(solver, b)
        Solvers.solve(solver)
        @test Solvers.get_status(solver) == Solvers.Optimal
        @test Solvers.get_num_iters(solver) == iters
        @test Solvers.get_primal_obj(solver) == obj

        # after modifying b, the start with an operator G is that of a new setup
        G = LinearMaps.LinearMap(Matrix{T}(-I, 2, 2))
        cones = Cone{T}[Cones.Nonnegative{T}(2)]
        starts = map((T[1, 4], T[1, 2])) do b
            (c, A, h) = (zeros(T, 2), T[1 0; 0 2], ones(T, 2))
            model = Hypatia.Models.Model{T}(c, A, b, G, h, cones)
            syssolver = Solvers.SymIndefIndirectSystemSolver{T}()
            solver = Solvers.Solver{T}(; verbose = false, iter_limit = 0, syssolver)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test solver.reuse_setup
            if b != T[1, 4]
                Solvers.modify_b(solver, T[1, 4])
                Solvers.solve(solver)
            end
            return Solvers.get_x(solver)
        end
        @test starts[1] ≈ starts[2]
    end

    @testset "modifying entries of vectors that are shared" begin
        # minimize x subject to x = 1 and x ≥ 1
        T = Float64
        (v, w) = (T[1], T[-1])
        cones = Cone{T}[Cones.Nonnegative{T}(1)]
        model = Hypatia.Models.Model{T}(v, T[1;;], v, T[-1;;], w, cones)
        solver = Solvers.Solver{T}(verbose = false)
        Solvers.load(solver, model)
        Solvers.modify_b(solver, [1], T[2])
        Solvers.modify_h(solver, [1], T[0])
        Solvers.modify_obj_offset(solver, T(1))
        Solvers.solve(solver)
        @test Solvers.get_primal_obj(solver) ≈ 3
        for modify in (Solvers.modify_c, Solvers.modify_b)
            modify(solver, v)
            modify(solver, [1], T[4])
        end
        Solvers.modify_h(solver, w)
        Solvers.modify_h(solver, [1], T[0])
        Solvers.solve(solver)
        @test Solvers.get_primal_obj(solver) ≈ 17
        @test (v, w) == (T[1], T[-1])
        @test (model.c, model.b, model.h, model.obj_offset) == (T[1], T[1], T[-1], 0)
    end

    @testset "certificate after modifying a model with equalities" begin
        # minimize x₂ subject to x₁ = 1 and x₂ ≥ 0, then maximize x₂
        T = Float64
        cones = Cone{T}[Cones.Nonnegative{T}(1)]
        model = Hypatia.Models.Model{T}(T[0, 1], T[1 0], T[1], T[0 -1], T[0], cones)
        solver = Solvers.Solver{T}(verbose = false)
        Solvers.load(solver, model)
        Solvers.solve(solver)
        @test Solvers.get_status(solver) == Solvers.Optimal
        @test Solvers.get_x(solver) ≈ T[1, 0] atol = 1e-6
        Solvers.modify_c(solver, T[0, -1])
        Solvers.solve(solver)
        @test Solvers.get_status(solver) == Solvers.DualInfeasible
        # x₁ is zero in the certificate
        x = Solvers.get_x(solver)
        @test x[2] > 0
        @test abs(x[1]) < 1e-6 * x[2]
    end

    @testset "modify and solve after an interrupted setup" begin
        T = Float64
        cones = Cone{T}[Cones.Nonnegative{T}(1)]
        model = Hypatia.Models.Model{T}(T[1], zeros(T, 0, 1), T[], T[-1;;], T[0], cones)
        solver = Solvers.Solver{T}(verbose = false, syssolver = FailingSystemSolver{T}())
        Solvers.load(solver, model)
        @test_throws "load failed" Solvers.solve(solver)
        # the setup is repeated, not reused
        Solvers.modify_h(solver, T[-1])
        @test_throws "load failed" Solvers.solve(solver)
    end

    @testset "consistency check with large data" begin
        # x₁ is fixed to 1 and x₂ is free with zero cost
        T = Float64
        cones = Cone{T}[Cones.Nonnegative{T}(1)]
        (A, b, c) = (T[2401 0], T[2401], T[2.0 ^ 28, 0])
        model = Hypatia.Models.Model{T}(c, A, b, zeros(T, 1, 2), T[1], cones)
        solver = Solvers.Solver{T}(verbose = false)
        Solvers.load(solver, model)
        Solvers.solve(solver)
        @test Solvers.get_status(solver) == Solvers.Optimal
        @test Solvers.get_primal_obj(solver) ≈ 2.0^28
    end

    @testset "consistency check with nearly parallel equalities" begin
        # the solution of the first two equalities is about 10⁸, so it has large rounding errors,
        # and the last two equalities are x₃ = 1 and x₃ = 1 or 2
        T = Float64
        cones = Cone{T}[Cones.Nonnegative{T}(1)]
        A = T[1 1 0; 1 1+1e-8 0; 0 0 1; 0 0 1]
        for (b_last, primal_status, dual_status) in (
            (1, Solvers.Optimal, Solvers.Optimal),
            (2, Solvers.PrimalInconsistent, Solvers.DualInconsistent),
        )
            b = T[1, 2, 1, b_last]
            for (c, A, b, status) in (
                (zeros(T, 3), A, b, primal_status),
                (b, Matrix(A'), zeros(T, 3), dual_status),
            )
                G = zeros(T, 1, length(c))
                model = Hypatia.Models.Model{T}(c, A, b, G, T[1], cones)
                solver = Solvers.Solver{T}(; verbose = false)
                Solvers.load(solver, model)
                Solvers.solve(solver)
                @test Solvers.get_status(solver) == status
            end
        end
    end

    @testset "invalid options" begin
        T = Float64
        for (options, message) in (
            ((; preprocess = false), "system solvers require `preprocess = true`"),
            ((; near_factor = 0.5), "`near_factor` is 0.5"),
            ((; tol_feas = -1), "`tol_feas` is -1.0"),
            ((; init_tol_qr = NaN), "`init_tol_qr` is NaN"),
        )
            @test_throws message Solvers.Solver{T}(; options...)
        end
    end

    @testset "equalities without variables" begin
        T = Float64
        cones = Cone{T}[Cones.Nonnegative{T}(1)]
        for A in (zeros(T, 2, 0), spzeros(T, 2, 0))
            model =
                Hypatia.Models.Model{T}(T[], A, zeros(T, 2), zeros(T, 1, 0), T[1], cones)
            solver = Solvers.Solver{T}(verbose = false)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.Optimal
            @test isempty(Solvers.get_x(solver))
            @test Solvers.get_y(solver) == zeros(T, 2)
        end
    end

    @testset "absolute gap of the solution, not of the scaled point" begin
        T = Float64
        for scale in (1e4, 1e8)
            cones = Cone{T}[Cones.Nonnegative{T}(1)]
            model = Hypatia.Models.Model{T}(
                [scale],
                zeros(T, 0, 1),
                T[],
                T[-1;;],
                [-inv(scale)],
                cones,
            )
            solver = Solvers.Solver{T}(verbose = false)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.Optimal
            @test Solvers.get_primal_obj(solver) ≈ 1 atol = 1e-7
        end
    end

    @testset "repeated cone object" begin
        T = Float64
        cones = fill(Cones.Nonnegative{T}(1), 2)
        model =
            Hypatia.Models.Model{T}(T[1], zeros(T, 0, 1), T[], T[-1; 1;;], T[-1, 2], cones)
        @test model.cones[1] !== model.cones[2]
        solver = Solvers.Solver{T}(verbose = false)
        Solvers.load(solver, model)
        Solvers.solve(solver)
        @test Solvers.get_status(solver) == Solvers.Optimal
        @test Solvers.get_primal_obj(solver) ≈ 1 atol = 1e-7
    end

    if Hypatia.USE_GPL_LIBS
        @testset "singular sparse matrix" begin
            cache = Hypatia.UMFPACKNonSymCache{Float64}()
            matrix(d) = sparse([1, 2, 2, 3, 3], [1, 1, 2, 2, 3], [1.0, 2, 1, 1, d], 3, 3)
            (nonsingular, singular) = (matrix(4), matrix(0))
            b = [1.0, 3, 5]
            for A in (singular, nonsingular, singular, singular, nonsingular)
                @test Hypatia.update_fact(cache, A)
                x = Hypatia.inv_prod(cache, zeros(3), A, b)
                shift = (A === singular ? sqrt(eps()) : 0.0)
                @test (A + shift * I) * x ≈ b
            end
        end

        @testset "singular sparse matrix after the shift" begin
            for (cache, shift) in (
                (Hypatia.UMFPACKNonSymCache{Float64}(), sqrt(eps())),
                (Hypatia.CHOLMODSymCache{Float64}(), 1e-4),
            )
                @test !Hypatia.update_fact(cache, sparse([1, 2], [1, 2], [0, -shift]))
                @test Hypatia.update_fact(cache, sparse([1, 2], [1, 2], [1, -shift]))
            end
        end
    end

    @testset "UniformScaling and LinearMap data" begin
        T = Float64
        (c, b, h) = (T[2, 1], T[1], zeros(T, 2))
        cones = Cone{T}[Cones.Nonnegative{T}(2)]
        (A_op, G_op) = LinearMaps.LinearMap.((T[1 1], Matrix{T}(-I, 2, 2)))
        syssolver = Solvers.SymIndefIndirectSystemSolver{T}()
        for (A, b, G, opt_val) in (
                (I, T[1, 2], -I, 4),
                (T[1 1], T[1], -I, 1),
                (T[1 1], T[1], G_op, 1),
                (A_op, T[1], T[-1 0; 0 -1], 1),
                (A_op, T[1], G_op, 1),
                (zeros(T, 0, 2), T[], G_op, 0),
            ),
            rescale in (false, true),
            options in (
                (;),
                (; syssolver = Solvers.SymIndefDenseSystemSolver{T}()),
                (; syssolver),
                (; syssolver, preprocess = false),
            )

            model = Hypatia.Models.Model{T}(c, A, b, G, h, cones)
            solver = Solvers.Solver{T}(; verbose = false, rescale, options...)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.Optimal
            @test Solvers.get_primal_obj(solver) ≈ opt_val atol = 1e-6
            is_matrix(M) = isa(M, AbstractMatrix)
            if !isempty(options) && options.syssolver === syssolver
                # the operators are not converted
                @test is_matrix(solver.model.G) == !(G === G_op)
                @test is_matrix(solver.model.A) == !(A === A_op)
            else
                @test solver.used_rescaling == rescale
            end

            # solve again after modifying the model
            Solvers.modify_h(solver, T[1, 1])
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.Optimal
            shift = (A === I ? 0 : isempty(b) ? 3 : 1)
            @test Solvers.get_primal_obj(solver) ≈ opt_val - shift atol = 1e-6
        end

        # dependent equalities with an operator G
        for (b, status) in
            ((T[1, 2], Solvers.Optimal), (T[1, 3], Solvers.PrimalInconsistent))
            solver = Solvers.Solver{T}(; verbose = false, syssolver)
            model = Hypatia.Models.Model{T}(c, T[1 1; 2 2], b, G_op, h, cones)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == status
        end
    end

    @testset "reason for stopping with a near status" begin
        # minimize x subject to x ≥ 10, stopped at the initial point, where the relative residual
        # is 0.3 and the gap is 1
        T = Float64
        cones = Cone{T}[Cones.Nonnegative{T}(1)]
        model = Hypatia.Models.Model{T}(T[1], zeros(T, 0, 1), T[], T[-1;;], T[-10], cones)
        for (near_factor, status) in (
            (1, r"IterationLimit after 0 iterations and [0-9.]+ seconds"),
            (1000, r"NearOptimal after 0 .* seconds \(stopped by IterationLimit\)"),
        )
            tols = (; tol_feas = 0.2, tol_abs_opt = 2)
            solver = Solvers.Solver{T}(; iter_limit = 0, near_factor, tols...)
            Solvers.load(solver, model)
            output = mktemp() do path, io
                redirect_stdout(() -> Solvers.solve(solver), io)
                close(io)
                return read(path, String)
            end
            @test occursin("status is " * status * "\n", output)
        end
    end

    @testset "inconsistent equalities with large data" begin
        # after rescaling, the inconsistent entries are small relative to the largest in b or c
        T = Float32
        M = T(2)^22
        cones = Cone{T}[Cones.Nonnegative{T}(1)]
        unbounded = (T[16, 0, 1], T[1 0 0; 0 M M], T[256, 0])
        infeasible = (T[256, 0], T[1 0; 0 M; 0 M], T[16, 0, 1])
        for ((c, A, b), status) in (
            (unbounded, Solvers.DualInconsistent),
            (infeasible, Solvers.PrimalInconsistent),
        )
            G = zeros(T, 1, length(c))
            model = Hypatia.Models.Model{T}(c, A, b, G, T[1], cones)
            solver = Solvers.Solver{T}(; verbose = false)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == status
        end

        # a contradiction in equalities with large terms that cancel, or with huge entries
        A = T[1 1 0; 1 1 0; 0 1/1024 0]
        (b, c) = (T[0, 1 / 8, 1], T[0, 0, 1])
        # a contradiction that is smaller than the tolerance relative to the largest entry of b
        A5 = sparse(T[2 0 0; 0 2 0; 1 -1 0; 1 -1 0])
        b5 = T[2.0 ^ 27, 2.0 ^ 27, 0, 1]
        # a contradiction next to an unrelated large entry
        A4 = T[1 1 0 0; 1 1 0 0; 0 1/64 0 0; 0 0 1 0]
        b4 = T[0, 16, 1 / 16, 2 ^ 14]
        M = floatmax(T)
        for (c, A, b, G, h, status) in (
            (c, A, b, T[0 0 -1], T[-4096], Solvers.PrimalInconsistent),
            (T[0, 0, 1], A5, b5, T[0 0 -1], T[0], Solvers.Optimal),
            (T[0, 0, 0, 1], A4, b4, T[0 0 0 -1], T[0], Solvers.PrimalInconsistent),
            (b, zeros(T, 0, 3), T[], Matrix(A'), ones(T, 3), Solvers.DualInconsistent),
            (
                T[1],
                ones(T, 2, 1),
                T[3 * (M / 4), 5 * (M / 8)],
                T[0;;],
                T[1],
                Solvers.PrimalInconsistent,
            ),
        )
            cones = Cone{T}[Cones.Nonnegative{T}(length(h))]
            model = Hypatia.Models.Model{T}(c, A, b, G, h, cones)
            solver = Solvers.Solver{T}(; verbose = false, rescale = false)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == status
        end
    end

    @testset "dependent dual equalities, types of G" begin
        # minimize x₂ subject to x₂ ≥ 0, where x₁ is free with zero cost
        T = Float64
        for G in (T[0 -1], sparse(T[0 -1]), T[0, -1]')
            solver = Solvers.Solver{T}(; verbose = false, rescale = false)
            cones = Cone{T}[Cones.Nonnegative{T}(1)]
            model = Hypatia.Models.Model{T}(T[0, 1], zeros(T, 0, 2), T[], G, T[0], cones)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.Optimal
            @test Solvers.get_primal_obj(solver) ≈ 0 atol = 1e-6
        end
    end

    @testset "refinement of the directions, $T" for T in all_reals
        # minimize the norm of x subject to sum(x) = 6
        model() = Hypatia.Models.Model{T}(
            T[1, 0, 0, 0],
            T[0 1 1 1],
            T[6],
            -one(T) * I,
            zeros(T, 4),
            Cone{T}[Cones.EpiNormEucl{T}(4)],
        )
        # fixed point refinement diverges for the first perturbation, and no refinement is
        # possible for the second
        scale_x!(sol, is_refinement) = (sol.x .*= 2:5)
        function make_nonfinite!(sol, is_refinement)
            sol.x .*= (is_refinement ? T(NaN) : 1 + eps(T)^T(0.75))
            return sol
        end
        for perturb! in (scale_x!, make_nonfinite!)
            syssolver =
                InaccurateSystemSolver{T}(Solvers.SymIndefDenseSystemSolver{T}(), perturb!)
            solver = Solvers.Solver{T}(; verbose = false, syssolver)
            Solvers.load(solver, model())
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.Optimal
            @test Solvers.get_primal_obj(solver) ≈ sqrt(T(12)) rtol = test_tol(T)
            @test Solvers.get_num_iters(solver) <= 25
        end

        # the solve stops at the current point if the residual of a direction is NaN, which
        # can happen for a finite direction: -c'x - κ and -b'y overflow with opposite signs
        steppers = (Solvers.CombinedStepper{T}, Solvers.PredOrCentStepper{T})
        for (stepper, num_dirs) in zip(steppers, (3, 2)), failed_dir in 1:num_dirs
            num_solves = 0
            function spoil!(sol, is_refinement)
                is_refinement || (num_solves += 1)
                num_solves == failed_dir || return sol
                sol.x .= floatmax(T)
                sol.y .= -floatmax(T)
                sol.kap[] = floatmax(T)
                return sol
            end
            syssolver =
                InaccurateSystemSolver{T}(Solvers.SymIndefDenseSystemSolver{T}(), spoil!)
            solver = Solvers.Solver{T}(;
                verbose = false,
                rescale = false,
                stepper = stepper(),
                syssolver,
            )
            Solvers.load(solver, model())
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.NumericalFailure
            @test Solvers.get_num_iters(solver) == 0
            @test all(isfinite, Solvers.get_x(solver))
        end
    end

    @testset "failed factorization of the linear system, $T" for T in all_reals
        # minimize the norm of x subject to sum(x) = 6
        cones = Cone{T}[Cones.EpiNormEucl{T}(4)]
        (c, A, G) = (T[1, 0, 0, 0], T[0 1 1 1], -one(T) * I)
        model = Hypatia.Models.Model{T}(c, A, T[6], G, zeros(T, 4), cones)
        for stepper in (Solvers.CombinedStepper{T}(), Solvers.PredOrCentStepper{T}())
            syssolver = FailingLHSSystemSolver{T}(Solvers.SymIndefDenseSystemSolver{T}())
            solver =
                Solvers.Solver{T}(; verbose = false, near_factor = 1, stepper, syssolver)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.NumericalFailure
            @test Solvers.get_num_iters(solver) == 1
            @test all(isfinite, Solvers.get_x(solver))
        end
    end

    @testset "singular Hessian of a cone, $T" for T in all_reals
        # the barriers depend only on sums of some variables, and the entries of the Hessians at
        # the initial points are powers of 4, for which the factorizations have no rounding
        for use_dual in (false, true),
            cone in (
                Cones.LinMatrixIneq{T, T}(fill(Matrix{T}(I, 4, 4), 2); use_dual),
                Cones.WSOSInterpEpiNormOne{T}(2, 4, fill(ones(T, 4, 1), 2); use_dual),
            )

            Cones.setup_data!(cone)
            point = zeros(T, Cones.dimension(cone))
            Cones.set_initial_point!(point, cone)
            Cones.load_point(cone, point)
            @test Cones.is_feas(cone)
            @test all(isnan, Cones.inv_hess_prod!(zero(point), Cones.grad(cone), cone))
            @test all(isnan, Cones.inv_hess(cone))
            @test !Cones.check_numerics(cone)

            # a solve ends with a status, which depends on the rounding
            (c, A, G) = (T[1], zeros(T, 0, 1), -point[:, :])
            model = Hypatia.Models.Model{T}(c, A, T[], G, point, Cone{T}[cone])
            syssolvers = Solvers.SystemSolver{T}[Solvers.SymIndefDenseSystemSolver{T}()]
            if T == Float64 && Hypatia.USE_GPL_LIBS
                push!(syssolvers, Solvers.SymIndefSparseSystemSolver{T}())
            end
            for syssolver in syssolvers
                solver = Solvers.Solver{T}(; verbose = false, syssolver)
                Solvers.load(solver, model)
                Solvers.solve(solver)
                @test Solvers.get_status(solver) != Solvers.SolveCalled
            end
        end
    end

    @testset "progress if the residuals are proportional to tau $T" for T in all_reals
        # x₁ = -1, x ≥ 0 is infeasible, and minimizing -x₂ with x₁ = 1, x₂ ≥ 0 is unbounded
        for (c, b, G, status) in (
            (T[0, 0], T[-1], T[-1 0; 0 -1], Solvers.PrimalInfeasible),
            (T[0, -1], T[1], T[0 -1], Solvers.DualInfeasible),
        )
            q = size(G, 1)
            cones = Cone{T}[Cones.Nonnegative{T}(q)]
            model = Hypatia.Models.Model{T}(c, T[1 0], b, G, zeros(T, q), cones)
            solver = Solvers.Solver{T}(verbose = false)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == status
        end
    end

    @testset "near tolerances" begin
        for T in all_reals
            solver = Solvers.Solver{T}()
            @test solver.near_factor * solver.tol_feas ≈ sqrt(solver.tol_feas)
            @test Solvers.Solver{T}(; near_factor = 3).near_factor == 3
        end

        # minimize the sum of four variables x ≥ 10, stopped at the initial point, where the
        # objective values are 0 and 40, the relative residual is 1 and the gap is 4
        T = Float32
        (c, A, h) = (ones(T, 4), zeros(T, 0, 4), fill(T(-10), 4))
        cones = Cone{T}[Cones.Nonnegative{T}(4)]
        model = Hypatia.Models.Model{T}(c, A, T[], -one(T) * I, h, cones)
        for (options, status) in (
            ((;), Solvers.IterationLimit),
            ((; tol_abs_opt = 100), Solvers.IterationLimit), # because of tol_feas
            ((; tol_feas = 1), Solvers.IterationLimit), # tol_rel_opt
            (
                (; tol_feas = 1, tol_rel_opt = 1e-6, tol_abs_opt = 1e-2),
                Solvers.IterationLimit,
            ),
            ((; tol_feas = 1, tol_abs_opt = 5), Solvers.Optimal),
            # one factor for all tolerances
            ((; near_factor = 1e4, tol_abs_opt = 1e-2), Solvers.NearOptimal),
        )
            solver = Solvers.Solver{T}(;
                verbose = false,
                rescale = false,
                iter_limit = 0,
                options...,
            )
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == status
        end
    end

    @testset "interior points close to zero" begin
        # maximize x₁ subject to 0 ≤ x₁ ≤ M x₂ and x₂ ≤ M, where the point becomes small since it
        # is scaled by tau, which is about 1 / M²
        T = Float64
        M = T(2)^20
        (c, G, h) = (T[-1, 0], T[1 -M; 0 1; -1 0], T[0, M, 0])
        cones = Cone{T}[Cones.Nonnegative{T}(3)]
        model = Hypatia.Models.Model{T}(c, zeros(T, 0, 2), T[], G, h, cones)
        solver = Solvers.Solver{T}(; verbose = false, rescale = false)
        Solvers.load(solver, model)
        Solvers.solve(solver)
        @test Solvers.get_status(solver) == Solvers.Optimal
        @test Solvers.get_primal_obj(solver) ≈ -M^2
    end

    @testset "certificates of models without interior points" begin
        T = Float64
        function solve_model(c, G, h, cone; options...)
            model =
                Hypatia.Models.Model{T}(c, zeros(T, 0, length(c)), T[], G, h, Cone{T}[cone])
            solver = Solvers.Solver{T}(; verbose = false, rescale = false, options...)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            return solver
        end
        rt2 = sqrt(T(2))
        no_opt = (; tol_feas = 0, tol_rel_opt = 0, tol_abs_opt = 0)

        # maximize x₁ subject to 0 ≤ x₁ ≤ M x₂ and x₂ ≤ M, so tau is about 1 / M², which proves
        # nothing about interior points
        M = T(2)^8
        lp = (T[-1, 0], T[1 -M; 0 1; -1 0], T[0, M, 0], Cones.Nonnegative{T}(3))
        solver = solve_model(lp...; tol_illposed = 1e-4)
        @test Solvers.get_status(solver) == Solvers.Optimal
        solver = solve_model(lp...; tol_illposed = 1e-4, no_opt...)
        @test Solvers.get_tau(solver) < 1e-4
        @test Solvers.get_status(solver) in (Solvers.SlowProgress, Solvers.NumericalFailure)

        # [x 1; 1 0] is not positive semidefinite for any x, but nearly so if x is large; how
        # accurate the certificate is depends on rounding errors
        weak = (T[0], T[-1; 0; 0;;], T[0, rt2, 0], Cones.PosSemidefTri{T, T}(3))
        @test Solvers.get_status(solve_model(weak...)) in
              (Solvers.PrimalInfeasible, Solvers.NearPrimalInfeasible)

        # minimize x₁ subject to [0 x₁ 0; x₁ x₂ 0; 0 0 1 + x₁] positive semidefinite, where the
        # optimal value is 0 but that of the dual is -1. The first diagonal entry is zero for all
        # feasible x, and only the dual matrix with a one there proves it
        G = T[0 0; -rt2 0; 0 -1; 0 0; 0 0; -1 0]
        gap = (T[1, 0], G, T[0, 0, 0, 0, 0, 1], Cones.PosSemidefTri{T, T}(6))
        for (options, status) in (
            ((;), Solvers.PrimalIllPosed),
            ((; iter_limit = 60, tol_illposed = 1e-6), Solvers.PrimalIllPosed),
            ((; time_limit = 0), Solvers.TimeLimit),
        )
            solver = solve_model(gap...; options...)
            @test Solvers.get_status(solver) == status
            if status == Solvers.PrimalIllPosed
                z = Solvers.get_z(solver)
                @test z / norm(z, Inf) ≈ T[1, 0, 0, 0, 0, 0] atol = 1e-6
                @test max(norm(G' * z, Inf), abs(z[6])) <= 1e-6 * norm(z, Inf)
            end
        end

        # minimize x₁ subject to [x₁ 1; 1 x₂] positive semidefinite, where the optimal value 0 is
        # only approached for large x₂, so that the second diagonal entry is zero in the dual
        G = T[-1 0; 0 0; 0 -1]
        no_attain = (T[1, 0], G, T[0, rt2, 0], Cones.PosSemidefTri{T, T}(3))
        @test Solvers.get_status(solve_model(no_attain...)) == Solvers.Optimal
        solver = solve_model(no_attain...; tol_illposed = 1e-6, no_opt...)
        @test Solvers.get_status(solver) == Solvers.DualIllPosed
        (x, s) = (Solvers.get_x(solver), Solvers.get_s(solver))
        @test x / norm(x, Inf) ≈ T[0, 1] atol = 1e-6
        @test norm(G * x + s, Inf) <= 1e-6 * norm(x, Inf)
    end

    @testset "independent columns, $T" for T in (Float32, Float64, BigFloat)
        is_independent = Solvers.has_independent_columns
        A = T[1 2 0 3; 0 1 5 0]
        G = T[3 0 1 1; 0 4 0 1; 1 1 1 0]
        for to_matrix in (Matrix{T}, SparseMatrixCSC{T, Int})
            (A1, G1) = (to_matrix(A), to_matrix(G))
            @test is_independent(A1, G1)
            @test !is_independent(G1)
            # the units of the columns do not matter
            D = Diagonal(T[1e12, 1, 1e-12, 1])
            @test is_independent(A1 * D, G1 * D)
            # a combination of the other columns, or zero
            for last_col in (T[1 // 3, -1 // 7, 1], zeros(T, 3))
                M = vcat(A, G)
                M[:, 4] = M[:, 1:3] * last_col
                @test !is_independent(to_matrix(M))
            end
        end
        # linear operators are not checked
        @test is_independent(A, LinearMaps.LinearMap(G))
    end

    @testset "unbounded in any units, $T" for T in all_reals
        # minimize x subject to M x <= 1
        for M in (exp2(T(-60)), one(T), exp2(T(60)))
            cones = Cone{T}[Cones.Nonnegative{T}(1)]
            model = Hypatia.Models.Model{T}(T[1], zeros(T, 0, 1), T[], T[M;;], T[1], cones)
            solver = Solvers.Solver{T}(; verbose = false)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.DualInfeasible
        end
    end

    @testset "dependent equalities are not ill-posed" begin
        # minimize x₁ + x₂ subject to x₁ + 2 x₂ = 2 twice, and its dual, which has a free line. The
        # dependence proves nothing about interior points, even if it is not removed
        T = Float64
        (A, b) = (T[1 2; 1e-3 2e-3], T[2, 2e-3])
        nonneg = Cone{T}[Cones.Nonnegative{T}(2)]
        primal = (ones(T, 2), A, b, -one(T) * I, zeros(T, 2), nonneg)
        dual = (-b, zeros(T, 0, 2), T[], Matrix(A'), ones(T, 2), nonneg)
        for data in (primal, dual), preprocess in (false, true), rescale in (false, true)
            syssolver = Solvers.SymIndefDenseSystemSolver{T}()
            solver = Solvers.Solver{T}(; verbose = false, syssolver, preprocess, rescale)
            Solvers.load(solver, Hypatia.Models.Model{T}(data...))
            Solvers.solve(solver)
            @test !in(
                Solvers.get_status(solver),
                (Solvers.PrimalIllPosed, Solvers.DualIllPosed),
            )
            preprocess && @test Solvers.get_status(solver) == Solvers.Optimal
            preprocess && @test abs(Solvers.get_primal_obj(solver)) ≈ 1
        end
    end

    @testset "certificates with BigFloat and with large data" begin
        function get_status(T, c, A, b, G, h; rescale = false)
            solver = Solvers.Solver{T}(; verbose = false, rescale)
            cones = Cone{T}[Cones.Nonnegative{T}(length(h))]
            Solvers.load(solver, Hypatia.Models.Model{T}(c, A, b, G, h, cones))
            Solvers.solve(solver)
            return Solvers.get_status(solver)
        end
        T = BigFloat
        status = get_status(T, zeros(T, 2), ones(T, 2, 2), T[0, 1], T[-1 0], T[1])
        @test status == Solvers.PrimalInconsistent

        # the objective -32 x with x ≤ 2^1020 is not finite, which proves nothing
        T = Float64
        status = get_status(T, T[-32], zeros(T, 0, 1), T[], T[1;;], T[2.0 ^ 1020])
        @test !in(status, (Solvers.DualInfeasible, Solvers.NearDualInfeasible))

        # minimize x subject to x ≥ 2^40, rescaled to 2^-20 x ≥ 2^20, where z = 1 has the residual
        # 2^-20, which is small relative to the objective 2^20 but not relative to z
        (G, h) = (T[-1;;], T[-2.0 ^ 40])
        status = get_status(T, T[1], zeros(T, 0, 1), T[], G, h; rescale = true)
        @test status == Solvers.Optimal
    end

    @testset "certificates of inconsistent equalities, rescale = $rescale" for rescale in
                                                                               (true, false)
        T = Float64
        nonneg = Cones.Nonnegative{T}
        function solve_model(c, A, b, G, h; options...)
            cones = Cone{T}[nonneg(length(h))]
            solver = Solvers.Solver{T}(; verbose = false, rescale, options...)
            Solvers.load(solver, Hypatia.Models.Model{T}(c, A, b, G, h, cones))
            Solvers.solve(solver)
            return solver
        end
        # these check the equalities in a different order
        for solver_type in
            (Solvers.QRCholDenseSystemSolver{T}, Solvers.SymIndefDenseSystemSolver{T})
            syssolver = solver_type()
            # 1000 x₁ + 2000 x₂ = 1000 and 2 x₁ + 4 x₂ = 3, where the third column is dependent
            (A, b, G) = (T[1000 2000 0; 2 4 0], T[1000, 3], T[0 0 0])
            solver = solve_model(zeros(T, 3), A, b, G, T[1]; syssolver)
            @test Solvers.get_status(solver) == Solvers.PrimalInconsistent
            y = Solvers.get_y(solver)
            @test y / y[1] ≈ T[1, -500]
            @test dot(b, y) < 0
            @test Solvers.get_dual_obj(solver) ≈ -dot(b, y)
            @test iszero(Solvers.get_z(solver))

            # the same equalities in the dual, where the last primal equality is dependent
            (A2, G2) = (T[0 0; 1000 2; 0 0], T[2000 4])
            solver = solve_model(b, A2, zeros(T, 3), G2, T[1]; syssolver)
            @test Solvers.get_status(solver) == Solvers.DualInconsistent
            x = Solvers.get_x(solver)
            @test x / x[1] ≈ T[1, -500]
            @test dot(b, x) < 0
            @test Solvers.get_primal_obj(solver) ≈ dot(b, x)
            @test iszero(Solvers.get_s(solver))

            # inconsistent columns next to dependent rows
            (A3, G3) = (T[0 0 1; 0 0 2], T[2000 4 0])
            solver = solve_model(T[1000, 3, 0], A3, zeros(T, 2), G3, T[1]; syssolver)
            @test Solvers.get_status(solver) == Solvers.DualInconsistent
            x = Solvers.get_x(solver)
            @test x / x[1] ≈ T[1, -500, 0]

            # the second column is nearly dependent, but it matters for the solution (1 - 2²³, 2²³)
            (A4, b4) = (T[1 1; 1 1+exp2(-43)], T[1, 1 + exp2(-20)])
            solver = solve_model(zeros(T, 2), A4, b4, zeros(T, 1, 2), T[1]; syssolver)
            @test Solvers.get_status(solver) == Solvers.NearPrimalInfeasible

            # 0.1 x₁ + 0.7 x₂ = 0.1 and 0.3 x₁ + 2.1 x₂ = 0.3 + d, where the certificate has rounding
            # errors that are not small enough relative to d
            A = T[0.1 0.7; 0.3 2.1]
            for (d, status) in (
                (1, Solvers.PrimalInconsistent),
                (1e-5, Solvers.PrimalInconsistent),
                (1e-10, Solvers.Optimal), # within the tolerances, and nothing proves more
            )
                solver =
                    solve_model(zeros(T, 2), A, T[0.1, 0.3 + d], T[-1 0], T[1]; syssolver)
                @test Solvers.get_status(solver) == status
                status == Solvers.Optimal && continue
                y = Solvers.get_y(solver)
                @test y / y[2] ≈ T[-3, 1]
            end
        end
    end

    @testset "dependent dual equalities, G a multiple of I" begin
        # minimize x₁ subject to x₁ = 1, where x₂ is free with zero cost
        T = Float64
        cones = Cone{T}[Cones.Nonnegative{T}(2)]
        syssolver = Solvers.SymIndefDenseSystemSolver{T}()
        solver =
            Solvers.Solver{T}(; verbose = false, rescale = false, syssolver = syssolver)
        model =
            Hypatia.Models.Model{T}(T[1, 0], T[1 0], T[1], zero(T) * I, ones(T, 2), cones)
        Solvers.load(solver, model)
        Solvers.solve(solver)
        @test Solvers.get_status(solver) == Solvers.Optimal
        @test Solvers.get_primal_obj(solver) ≈ 1
    end

    @testset "QRChol without rescaling, types of A and G" begin
        # minimize x₂ subject to x₂ ≥ 0, and x₁ = 1 unless A is empty
        T = Float64
        As = [T[1 0], sparse(T[1 0]), sparse(Int32[1], Int32[1], T[1], 1, 2)]
        Gs = [T[0 -1], sparse(T[0 -1]), T[0, -1]', -one(T) * I]
        for A in vcat(As, [zeros(T, 0, 2)]), G in Gs
            q = (G isa UniformScaling ? 2 : 1)
            iszero(size(A, 1)) && q == 1 && continue
            b = ones(T, size(A, 1))
            cones = Cone{T}[Cones.Nonnegative{T}(q)]
            solver = Solvers.Solver{T}(; verbose = false, rescale = false)
            model = Hypatia.Models.Model{T}(T[0, 1], A, b, G, zeros(T, q), cones)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.Optimal
            @test Solvers.get_primal_obj(solver) ≈ 0 atol = 1e-6
        end
    end

    @testset "default options tests" begin
        println("starting default options tests")
        inst_defaults = vcat(inst_preproc, inst_infeas, inst_cones_many)
        # these instances do not reliably reach the default tolerances
        inst_relaxed = ["doublynonnegativetri1", "hyporootdettri3"]
        for inst_name in inst_defaults
            default_tol_relax = (inst_name in inst_relaxed ? 100 : nothing)
            options = (; default_options..., default_tol_relax)
            test_instance_solver(inst_name, Float64, options)
        end
    end

    @testset "no preprocess tests" begin
        println("\nstarting no preprocess tests")
        for inst_name in inst_cones_few
            T = Float64
            options = (;
                default_options...,
                rescale = false,
                preprocess = false,
                default_tol_relax = 10, # less accurate with these options
                syssolver = Solvers.SymIndefDenseSystemSolver{T}(),
            )
            test_instance_solver(inst_name, T, options)
        end
    end

    @testset "singular LHS, dependent equalities" begin
        T = Float64
        for syssolver in (
            Solvers.NaiveDenseSystemSolver,
            Solvers.NaiveElimDenseSystemSolver,
            Solvers.SymIndefDenseSystemSolver,
        )
            n = 6
            model = Hypatia.Models.Model{T}(
                T.(1:n),
                ones(T, 2, n),
                fill(T(n), 2),
                Matrix{T}(-I, n, n),
                zeros(T, n),
                Cone{T}[Cones.Nonnegative{T}(n)],
            )
            solver = Solvers.Solver{T}(;
                verbose = false,
                iter_limit = 30,
                preprocess = false,
                rescale = false,
                syssolver = syssolver{T}(),
            )
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.Optimal
            @test Solvers.get_primal_obj(solver) ≈ n atol = 1e-5
        end
    end

    @testset "indirect solvers tests" begin
        println("\nstarting indirect solvers tests")
        for inst_name in inst_indirect, T in diff_reals
            options = (;
                default_options...,
                preprocess = false,
                syssolver = Solvers.SymIndefIndirectSystemSolver{T}(),
                tol_feas = 1e-4,
                tol_rel_opt = 1e-4,
                tol_abs_opt = 1e-4,
                tol_infeas = 1e-6,
            )
            test_instance_solver(inst_name, T, options)
        end
    end

    @testset "system solvers tests" begin
        println("\nstarting system solvers tests")
        syssolvers = [
            (Solvers.NaiveDenseSystemSolver, diff_reals),
            (Solvers.NaiveSparseSystemSolver, [Float64]),
            (Solvers.NaiveElimDenseSystemSolver, diff_reals),
            (Solvers.NaiveElimSparseSystemSolver, [Float64]),
            (Solvers.SymIndefDenseSystemSolver, all_reals),
            (Solvers.SymIndefSparseSystemSolver, [Float64]),
            (Solvers.QRCholDenseSystemSolver, all_reals),
        ]
        # default sparse caches use GPL UMFPACK/CHOLMOD
        Hypatia.USE_GPL_LIBS || filter!(s -> !(s[2] == [Float64]), syssolvers)
        for inst_name in inst_minimal,
            (syssolver, real_types) in syssolvers,
            T in real_types

            options = (; default_options..., syssolver = syssolver{T}())
            test_instance_solver(inst_name, T, options, string_nameof(syssolver))
        end

        if Hypatia.USE_GPL_LIBS
            @testset "sparse LHS matches dense" begin
                T = Float64
                # diagonal, sparse and dense (inverse) Hessians in both orientations
                cones = Cone{T}[
                    Cones.Nonnegative{T}(3),
                    Cones.EpiNormInf{T, T}(4, use_dual = true),
                    Cones.EpiRelEntropy{T}(5),
                    Cones.HypoPerLog{T}(4, use_dual = true),
                    Cones.EpiNormInf{T, Complex{T}}(5),
                    Cones.EpiRelEntropy{T}(7, use_dual = true),
                    Cones.HypoPerLog{T}(3),
                ]
                q = sum(Cones.dimension, cones)
                Random.seed!(1)
                c = rand(T, q)
                A = sparse(rand(T, 2, q))
                b = rand(T, 2)
                G = sparse(-one(T) * I, q, q)
                model = Hypatia.Models.Model{T}(c, A, b, G, rand(T, q), cones)
                for (sparse_type, dense_type) in [
                    (Solvers.NaiveSparseSystemSolver, Solvers.NaiveDenseSystemSolver),
                    (
                        Solvers.NaiveElimSparseSystemSolver,
                        Solvers.NaiveElimDenseSystemSolver,
                    ),
                    (Solvers.SymIndefSparseSystemSolver, Solvers.SymIndefDenseSystemSolver),
                ]
                    solver = Solvers.Solver{T}(;
                        verbose = false,
                        iter_limit = 3,
                        syssolver = sparse_type{T}(),
                    )
                    Solvers.load(solver, model)
                    Solvers.solve(solver)
                    @test Solvers.get_status(solver) == Solvers.IterationLimit
                    dense = dense_type{T}()
                    Solvers.load(dense, solver)
                    Solvers.update_lhs(dense, solver)
                    Solvers.update_lhs(solver.syssolver, solver)

                    if sparse_type == Solvers.NaiveSparseSystemSolver
                        @test Matrix(solver.syssolver.lhs) == dense.lhs
                    elseif sparse_type == Solvers.NaiveElimSparseSystemSolver
                        @test Matrix(solver.syssolver.lhs_sub) == dense.lhs_sub
                    else
                        # the sparse LHS has a diagonal perturbation in the x and y blocks
                        lhs = Matrix(solver.syssolver.lhs_sub)
                        n_p = solver.model.n + solver.model.p
                        lhs[diagind(lhs)[1:n_p]] .= 0
                        @test lhs == tril(dense.lhs_sub.data)
                    end
                end
            end
        end
    end

    @testset "elimination with use_inv_hess = false" begin
        T = Float64
        dense(use_inv_hess) = Solvers.NaiveElimDenseSystemSolver{T}(; use_inv_hess)
        options = default_options
        syssolver = dense(false)
        @test !syssolver.use_inv_hess
        test_instance_solver(
            "epinormeucl1",
            T,
            (; options..., syssolver),
            "forward elimination",
        )

        # with rescaling off, a UniformScaling G becomes a multiple of the identity
        test_instance_solver(
            "epipersquare2",
            T,
            (; options..., syssolver, rescale = false),
            "implicit G",
        )

        # An integer G reaches the cones' Hessian products as an array of T.
        c = T[-1, 0, 0, 0, 0]
        A = T[0 1 0 0 0; 0 0 1 0 0; 0 0 0 1 0; 0 0 0 0 1]
        b = T[1, 1, 0, 1]
        cones = Cone{T}[Cones.HypoPerLogdetTri{T, T}(5)]
        solver = Solvers.Solver{T}(; options..., syssolver, rescale = false)
        r = build_solve_check(c, A, b, -I, zeros(T, 5), cones, test_tol(T); solver)
        @test r.status == Solvers.Optimal
        @test r.primal_obj ≈ 0 atol = test_tol(T)

        # Both forms eliminate the same equations, so their first steps agree.
        function first_steps(use_inv_hess)
            c = T[0, -1, -1]
            A = T[10 0 0; 0 10 0]
            b = T[10, 10 / sqrt(T(2))]
            G = Matrix{T}(-I, 3, 3)
            cones = Cone{T}[Cones.EpiNormEucl{T}(3)]
            solver = Solvers.Solver{T}(;
                options...,
                iter_limit = 2,
                syssolver = dense(use_inv_hess),
            )
            r = build_solve_check(c, A, b, G, T[1, 0, 0], cones, test_tol(T); solver)
            @test r.num_iters == 2
            return vcat(r.x, r.y, r.z, r.s)
        end
        @test first_steps(false) ≈ first_steps(true)

        if Hypatia.USE_GPL_LIBS
            # Sparse elimination supports only the inverse form.
            fallback = @test_logs (:warn, r"NaiveElimSparseSystemSolver") begin
                Solvers.NaiveElimSparseSystemSolver{T}(use_inv_hess = false)
            end
            @test fallback.use_inv_hess
        end
    end

    @testset "step search, $T" for T in all_reals
        cones = Cone{T}[Cones.EpiNormEucl{T}(3), Cones.Nonnegative{T}(2)]
        c = T[1, 0, 0]
        G = T[-1 0 0; 0 -1 0; 0 0 -1; 0 1 0; 0 0 1]
        h = T[0, 0, 0, -1, -2]
        solver = Solvers.Solver{T}(; verbose = false, iter_limit = 2)
        Solvers.load(solver, Hypatia.Models.Model{T}(c, zeros(T, 0, 3), T[], G, h, cones))
        Solvers.solve(solver)
        @test Solvers.get_status(solver) == Solvers.IterationLimit
        (; point, model, stepper) = solver
        (; dir_cent, dir_pred, dir_predadj, searcher) = stepper
        alphas = searcher.alpha_sched
        logs = log1p.(-alphas)
        @test alphas[1] ≈ T(0.9999)
        @test eps(T) <= alphas[end] < 2 * eps(T)
        @test all(logs[2:(end - 10)] ./ logs[1:(end - 11)] .≈ T(0.75))

        # the step does not depend on where the search starts, and the next longer step is not
        # acceptable
        old_point = copy(point.vec)
        Solvers.step(stepper, solver)
        alpha = stepper.prev_alpha
        accepted = searcher.prev_sched
        @test alphas[accepted] == alpha
        @test 0.1 < alpha < alphas[1]
        point.vec .= old_point
        for sched in (1, 2, accepted, accepted + 1, 20, length(alphas))
            searcher.prev_sched = sched
            @test Solvers.search_alpha(point, model, stepper) == alpha
            @test searcher.prev_sched == accepted
        end
        Solvers.update_stepper_points(alphas[accepted - 1], point, stepper, true)
        @test !Solvers.is_acceptable(model, stepper, alphas[accepted - 1])

        # a failed search does not change where the next one starts
        point.tau[] = -1
        for dir in (dir_cent, dir_pred, dir_predadj)
            dir.vec .= 0
        end
        @test iszero(Solvers.search_alpha(point, model, stepper))
        @test searcher.prev_sched == accepted
    end

    @testset "PredOrCentStepper tests" begin
        verbose = true
        println("\nstarting PredOrCentStepper tests (with printing)")

        # adjustment and curve search
        use_adj_curv = [(false, false), (true, false), (true, true)]
        for inst_name in inst_minimal, (adj, curv) in use_adj_curv, T in diff_reals
            stepper = Solvers.PredOrCentStepper{T}(;
                use_adjustment = adj,
                use_curve_search = curv,
            )
            options = (; default_options..., verbose = verbose, stepper = stepper)
            test_instance_solver(inst_name, T, options, "adj=$adj curv=$curv")
        end

        # other options
        for inst_name in inst_minimal
            T = Float64
            stepper = Solvers.PredOrCentStepper{T}(;
                use_adjustment = false,
                use_curve_search = false,
                max_cent_steps = 8,
                pred_prox_bound = 0.0332,
            )
            options = (; default_options..., verbose = verbose, stepper = stepper)
            test_instance_solver(inst_name, T, options, "other")
        end
    end

    @testset "CombinedStepper tests" begin
        verbose = true
        println("\nstarting CombinedStepper tests (with printing)")
        for inst_name in inst_minimal, T in diff_reals
            stepper = Solvers.CombinedStepper{T}()
            options = (; default_options..., verbose = verbose, stepper = stepper)
            test_instance_solver(inst_name, T, options)
        end
    end

    @testset "model modification tests" begin
        println("\nstarting model modification tests")
        syssolvers = [
            (Solvers.SymIndefDenseSystemSolver, diff_reals),
            (Solvers.SymIndefSparseSystemSolver, [Float64]),
            (Solvers.QRCholDenseSystemSolver, diff_reals),
        ]
        Hypatia.USE_GPL_LIBS || filter!(s -> !(s[2] == [Float64]), syssolvers)
        for inst_name in inst_modify,
            (syssolver, real_types) in syssolvers,
            T in real_types,
            rescale in (false, true),
            preprocess in (false, true)

            if !preprocess
                syssolver == Solvers.QRCholDenseSystemSolver && continue
                # dependent equalities are checked for consistency only if preprocessing
                inst_name in ("modify4", "modify5") && continue
            end
            options = (;
                default_options...,
                syssolver = syssolver{T}(),
                rescale = rescale,
                preprocess = preprocess,
            )
            test_instance_solver(inst_name, T, options)
        end
    end
end;
