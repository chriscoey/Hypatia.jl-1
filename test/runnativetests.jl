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

# a system solver that uses a null space of the equalities, and one that does not
setup_syssolvers = (Solvers.QRCholDenseSystemSolver, Solvers.SymIndefDenseSystemSolver)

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

# stepper with a given function for the step
struct StubStepper{T <: Real} <: Solvers.Stepper{T}
    step::Function
end

Solvers.load(stepper::StubStepper, ::Solvers.Solver) = stepper
Solvers.expect_improvement(::StubStepper) = true
Solvers.step(stepper::StubStepper, solver::Solvers.Solver) = stepper.step(solver)

# real number that cannot be converted to a float, to test an interrupted modification
struct NoFloatReal <: Real end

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
struct FailingSystemSolver{T <: Real} <: Solvers.SystemSolver{T} end

Solvers.load(::FailingSystemSolver, ::Solvers.Solver) = error("load failed")

function get_log(solver::Solvers.Solver)
    return mktemp() do path, io
        redirect_stdout(() -> Solvers.solve(solver), io)
        flush(io)
        return read(path, String)
    end
end

@testset "native tests" begin
    @testset "printing" begin
        cones = Hypatia.Cones.Cone{Float64}[
            Hypatia.Cones.EpiNormEucl{Float64}(3),
            Hypatia.Cones.Nonnegative{Float64}(2),
            Hypatia.Cones.EpiNormEucl{Float64}(3),
            Hypatia.Cones.EpiNormEucl{Float64}(4),
        ]
        c = Float64[1, 0, 0, 1, 1, 1, 0, 0, 1, 0, 0, 0]
        A = Float64[i == 2 for _ in 1:2, i in 1:12] # the same equality twice
        model = Hypatia.Models.Model{Float64}(c, A, ones(2), -1.0I, zeros(12), cones)
        sizes = "12 variables, 2 equality constraints and 4 cones"
        @test repr(model) == "$(typeof(model)) with $sizes"

        solver = Solvers.Solver{Float64}()
        @test repr(solver) == "$(typeof(solver)): NotLoaded"
        Solvers.load(solver, model)
        @test repr(solver) == "$(typeof(solver)): Loaded; $sizes"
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

    @testset "scaling, sparse and dense data, $T" for T in all_reals
        c = T[0, -16, 0, 0]
        b = T[0, -4, 0]
        h = T[0, -1, 0, -4, 0, 0, -256]
        A = sparse(Int32[1, 2, 1, 2], Int32[1, 1, 3, 3], T[-16, -1, -1, 4], 3, 4)
        # Stored zero in the last column, two orthant rows, then two shared scales set by
        # the middle row of G and the last entry of h.
        G = sparse([1, 2, 4, 3, 6], [1, 4, 3, 2, 1], T[-4, -0.0, -64, -4, -1], 7, 4)
        cones = [Cones.Nonnegative{T}(2), Cones.EpiNormEucl{T}(3), Cones.EpiNormEucl{T}(2)]
        minscale = sqrt(sqrt(eps(T)))
        for (Am, Gm) in ((A, G), (Matrix(A), G), (A, Matrix(G)))
            model = Hypatia.Models.Model{T}(c, Am, b, Gm, h, cones)
            scaling = Solvers.Scaling(model)
            @test scaling.x == T[4, 4, 8, minscale]
            @test scaling.y == T[4, 2, minscale]
            @test scaling.z == T[2, 1, 8, 8, 8, 16, 16]
            Solvers.scale_matrices!(model, scaling)
            Solvers.scale_vectors!(model, scaling)
            (X, Y, Z) = Diagonal.((scaling.x, scaling.y, scaling.z))
            @test (model.A, model.G) == (Y \ A / X, Z \ G / X)
            @test (model.c, model.b, model.h) == (X \ c, Y \ b, Z \ h)
            # the powers of 2 other than minscale have no rounding
            point = Solvers.Point(model)
            point.vec .= 1
            point.x .= diag(X)
            point.y .= diag(Y)
            point.z .= diag(Z)
            point.s .= inv.(diag(Z))
            Solvers.unscale!(point, scaling)
            @test point.vec ≈ ones(T, length(point.vec))
        end

        # a cone without rows
        no_rows = Cone{T}[Cones.WSOSInterpNonnegative{T, T}(0, [zeros(T, 0, 0)])]
        model =
            Hypatia.Models.Model{T}(T[1], ones(T, 1, 1), T[2], zeros(T, 0, 1), T[], no_rows)
        solver = Solvers.Solver{T}(verbose = false)
        Solvers.load(solver, model)
        Solvers.solve(solver)
        @test Solvers.get_status(solver) == Solvers.Optimal
        @test Solvers.get_primal_obj(solver) ≈ 2
    end

    @testset "rescaling with wider entries" begin
        # the square root of an entry beyond floatmax(Float32) is representable
        T = Float32
        for G in (sparse(fill(-1e40, 1, 1)), Matrix{Real}(fill(-1e40, 1, 1)), -1e40 * I)
            cones = [Cones.Nonnegative{T}(1)]
            model = Hypatia.Models.Model{T}(T[0], zeros(T, 0, 1), T[], G, T[0], cones)
            Hypatia.Models.convert_operators!(model, true)
            scaling = Solvers.Scaling(model)
            @test scaling.x == scaling.z == T[1e20]
            Solvers.scale_matrices!(model, scaling)
            @test model.G ≈ fill(-one(T), 1, 1)
        end
        # the absolute value of typemin(Int32) is not an Int32
        for G in (sparse(fill(typemin(Int32), 1, 1)), fill(typemin(Int32), 1, 1))
            cones = [Cones.Nonnegative{T}(1)]
            model = Hypatia.Models.Model{T}(T[1], zeros(T, 0, 1), T[], G, T[-1], cones)
            scaling = Solvers.Scaling(model)
            @test scaling.x == scaling.z == T[sqrt(T(2)^31)]
            Solvers.scale_matrices!(model, scaling)
            @test model.G ≈ fill(-one(T), 1, 1)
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

    @testset "independent columns, $T" for T in all_reals
        tol = 1000 * eps(T)
        for type in (Matrix, sparse), scale in (1, 8)
            is_sparse = (type == sparse && T == Float64 && Hypatia.USE_GPL_LIBS)
            # the smallest singular value is about d for small d, if the columns have length 1
            M(d) = type(T[1 scale; 0 scale*d])
            is_independent(M, tol) = !isnothing(Solvers.independent_cholesky((M,), tol))
            qr_rank(M, tol) = length(
                first(Solvers.independent_qr(is_sparse ? sparse(M) : Matrix(M), tol)),
            )
            @test is_independent(M(1), tol)
            @test is_independent(M(eps(T)^T(0.2)), tol)
            @test !is_independent(M(0), tol)
            # nearly parallel columns are left to the QR factorization, which counts both here
            for d in (cbrt(eps(T)), sqrt(eps(T)))
                @test !is_independent(M(d), tol)
                @test qr_rank(M(d), tol) == 2
            end
            @test qr_rank(M(eps(T)^2), tol) == 1

            # the tolerance is for the singular values, which are those of the diagonal here
            D = type(Diagonal(T[scale, 1 / 64]))
            @test is_independent(D, T(1 / 128))
            @test !is_independent(D, T(1 / 32))
            @test qr_rank(D, T(1 / 32)) == 1
        end

        # the rows have length 64 and sum to 0, up to rounding errors that add up in M'M
        v = repeat(T[1, -1], 32)
        w = repeat(T[1, 1, 1, 1, 1, 1, -3, -3], 8)
        B = (I - fill(T(1 / 64), 64, 64)) * T(63 / 1024)
        M = hcat(v, repeat(3 * T(2)^-41 * w, 1, 128), B)'
        @test isnothing(Solvers.independent_cholesky((Matrix(M),), tol))

        # the entries of a structured matrix that are not part of it are not read
        G = Matrix{T}(undef, 3, 3)
        G[1, 1:3] = T[1, 1, 1]
        G[2, 2:3] = T[1, 1]
        G[3, 3] = 1
        @test Solvers.dense_gram(UpperTriangular(G)) == T[1 1 1; 1 2 2; 1 2 3]
        @test Solvers.dense_gram(UpperTriangular(G)') == T[3 2 1; 2 2 1; 1 1 1]
        @test Solvers.dense_gram(Symmetric(G)) == T[3 3 3; 3 3 3; 3 3 3]
    end

    @testset "equalities that are removed, $T" for T in all_reals
        # minimize u₁ + 2 u₂ subject to u₁ + u₂ = 1, twice this equality and u ≥ 0, where
        # u = (x₁ + x₃, x₂ + x₃)
        cones = Cone{T}[Cones.Nonnegative{T}(2)]
        (A, G) = (T[1 1 2; 2 2 4], T[-1 0 -1; 0 -1 -1])
        for type in (Matrix, sparse),
            rescale in (false, true),
            syssolver in
            (Solvers.QRCholDenseSystemSolver{T}(), Solvers.SymIndefDenseSystemSolver{T}()),
            (b2, c3, status) in (
                (2, 3, Solvers.Optimal),
                (3, 3, Solvers.PrimalInconsistent),
                (2, 4, Solvers.DualInconsistent),
                (3, 4, Solvers.PrimalInconsistent), # the primal equalities are checked first
            )

            (c, b) = (T[1, 2, c3], T[1, b2])
            model = Hypatia.Models.Model{T}(c, type(A), b, type(G), zeros(T, 2), cones)
            solver = Solvers.Solver{T}(; verbose = false, rescale, syssolver)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == status
            status == Solvers.Optimal || continue
            @test Solvers.get_primal_obj(solver) ≈ 1 atol = test_tol(T)
            (x, y, z) =
                (Solvers.get_x(solver), Solvers.get_y(solver), Solvers.get_z(solver))
            @test A * x ≈ b atol = 100 * eps(T) # from the start, not only to the tolerance
            @test A' * y + G' * z ≈ -c atol = test_tol(T)
            # one entry of the variables for removed equalities is zero
            @test count(iszero, y) == 1
            @test count(iszero, x) == 1
            @test !solver.reuse_setup
        end

        # without preprocessing, QRChol needs independent equalities, so none without variables
        G = -Matrix{T}(I, 3, 3)
        cones = Cone{T}[Cones.Nonnegative{T}(3)]
        # equal equalities, which give a zero on the diagonal of R
        for use_dual_form in (false, true), n in (0, 3), A in (A, T[1 0 0; 1 0 0])
            (c, A_n, G_n) = (T.(1:n), A[:, 1:n], G[:, 1:n])
            model = Hypatia.Models.Model{T}(c, A_n, T[1, 2], G_n, zeros(T, 3), cones)
            syssolver = Solvers.QRCholDenseSystemSolver{T}(; use_dual_form)
            solver = Solvers.Solver{T}(; verbose = false, preprocess = false, syssolver)
            Solvers.load(solver, model)
            @test_throws "equality constraints are dependent" Solvers.solve(solver)
        end

        # rounding errors hide a dependent equality in the diagonal of an unpivoted QR factorization
        (n, p, q) = (40, 12, 42)
        A_G = T[mod(5i^2 * j + 3i * j^2 + i, 101) - 50 for i in 1:(p + q), j in 1:n]
        for use_dual_form in (false, true), is_dependent in (false, true)
            (A_n, G_n) = (A_G[1:p, :], A_G[(p + 1):end, :])
            is_dependent && (A_n[p, :] = A_n[1, :] - 2 * A_n[2, :] + 3 * A_n[3, :])
            # x = s = z = ones and y = zeros are feasible
            (c_n, b_n, h_n) = (-G_n' * ones(T, q), A_n * ones(T, n), G_n * ones(T, n) .+ 1)
            cones_n = Cone{T}[Cones.Nonnegative{T}(q)]
            model = Hypatia.Models.Model{T}(c_n, A_n, b_n, G_n, h_n, cones_n)
            syssolver = Solvers.QRCholDenseSystemSolver{T}(; use_dual_form)
            solver = Solvers.Solver{T}(; verbose = false, preprocess = false, syssolver)
            Solvers.load(solver, model)
            if is_dependent
                @test_throws "equality constraints are dependent" Solvers.solve(solver)
            else
                Solvers.solve(solver)
                @test Solvers.get_status(solver) == Solvers.Optimal
            end
        end

        # the initial x satisfies the equalities also without preprocessing
        (A_1, b_1) = (ones(T, 1, 3), T[1])
        model = Hypatia.Models.Model{T}(T[1, 2, 3], A_1, b_1, G, zeros(T, 3), cones)
        solver = Solvers.Solver{T}(; verbose = false, preprocess = false, iter_limit = 0)
        Solvers.load(solver, model)
        Solvers.solve(solver)
        @test A_1 * Solvers.get_x(solver) ≈ b_1 atol = test_tol(T)

        # x₁ and x₂ have columns that are zero up to the tolerance, but not so the first row of A, which
        # is checked again without them
        (A, G) = (T[3 3 0; 0 0 16] / 16, T[2 -2 0] / 16)
        cones = Cone{T}[Cones.Nonnegative{T}(1)]
        for S in (Solvers.QRCholDenseSystemSolver, Solvers.SymIndefDenseSystemSolver),
            (b1, status) in ((0, Solvers.Optimal), (1, Solvers.PrimalInconsistent))

            model = Hypatia.Models.Model{T}(T[0, 0, 1], A, T[b1, 1], G, T[1], cones)
            options = (; verbose = false, rescale = false, init_tol_qr = T(1) / 4)
            solver = Solvers.Solver{T}(; options..., syssolver = S{T}())
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == status
            status == Solvers.Optimal || continue
            @test Solvers.get_x(solver) ≈ T[0, 0, 1] atol = test_tol(T)
            @test (solver.x_keep_idxs, solver.y_keep_idxs) == ([3], [2])
        end
    end

    @testset "setup defaults and repeated setup" begin
        T = Float64
        # A and G keep the types that the user gave, also structured ones, except that the
        # adjoint of a vector is copied to a matrix
        G0 = -Matrix{T}(I, 3, 3)
        for (A, G) in (
                (T[1 1 1], G0),
                (sparse(T[1 1 1]), sparse(G0)),
                (T[1, 1, 1]', UpperHessenberg(T[-1 0 0; 0 -1 0; 0 0 -1])),
                (sparse(T[1, 1, 1])', sparse(G0)),
                (T[1 1 1], Diagonal(-ones(T, 3))),
                (sparse(T[1, 1, 1])', Diagonal(-ones(T, 3))),
            ),
            syssolver in
            (Solvers.QRCholDenseSystemSolver{T}(), Solvers.SymIndefDenseSystemSolver{T}())

            # minimize x₁ + 2 x₂ + 3 x₃ subject to sum(x) = 1 and x >= 0
            cones = Cone{T}[Cones.Nonnegative{T}(3)]
            model = Hypatia.Models.Model{T}(T[1, 2, 3], A, T[1], G, zeros(T, 3), cones)
            solver = Solvers.Solver{T}(; verbose = false, rescale = false, syssolver)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.Optimal
            @test Solvers.get_primal_obj(solver) ≈ 1
            @test (A isa Adjoint || solver.model.A === A) && solver.model.G === G
        end

        # a multiple of I without equalities gets a sparse factorization
        if Hypatia.USE_GPL_LIBS
            cones = Cone{T}[Cones.Nonnegative{T}(10)]
            syssolver = Solvers.SymIndefSparseSystemSolver{T}()
            solver = Solvers.Solver{T}(; verbose = false, syssolver)
            G = -one(T) * I
            Solvers.load(
                solver,
                Hypatia.Models.Model{T}(1:10, zeros(T, 0, 10), T[], G, -ones(T, 10), cones),
            )
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.Optimal
            @test Solvers.get_primal_obj(solver) ≈ 55
            @test solver.AG_fact.R.data isa SparseMatrixCSC

            # but not a dense G, although A is sparse, since it is empty
            G = -Matrix{T}(I, 10, 10) - ones(T, 10, 10) / 10
            Solvers.load(
                solver,
                Hypatia.Models.Model{T}(
                    10:19,
                    spzeros(T, 0, 10),
                    T[],
                    G,
                    -2 * ones(T, 10),
                    cones,
                ),
            )
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.Optimal
            @test solver.AG_fact isa Cholesky
        end

        # the system solver can be changed before the model is loaded again
        solver = Solvers.Solver{T}(verbose = false)
        cones = Cone{T}[Cones.Nonnegative{T}(1)]
        model = Hypatia.Models.Model{T}(T[0, 1], T[1 0], T[1], T[0 -1], T[0], cones)
        for syssolver in (
            solver.syssolver,
            Solvers.SymIndefDenseSystemSolver{T}(),
            Solvers.QRCholDenseSystemSolver{T}(),
        )
            solver.syssolver = syssolver
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.Optimal
            @test Solvers.get_x(solver) ≈ T[1, 0] atol = 1e-6
        end

        # a solve that reuses the setup of a model with -b, which has the same scales, takes the same
        # steps as the first solve of the model with b
        cones = Cone{T}[Cones.EpiNormEucl{T}(3)]
        (c, A, b) = (T[4, 2, 1], T[1 1 1], T[4])
        make_model(b) = Hypatia.Models.Model{T}(c, A, b, -one(T) * I, zeros(T, 3), cones)
        for S in (Solvers.QRCholDenseSystemSolver, Solvers.NaiveDenseSystemSolver)
            solver = Solvers.Solver{T}(verbose = false, syssolver = S{T}())
            Solvers.load(solver, make_model(b))
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.Optimal
            (iters, obj) = (Solvers.get_num_iters(solver), Solvers.get_primal_obj(solver))
            Solvers.load(solver, make_model(-b))
            Solvers.solve(solver)
            @test solver.reuse_setup
            Solvers.modify_b(solver, b)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.Optimal
            @test Solvers.get_num_iters(solver) == iters
            @test Solvers.get_primal_obj(solver) == obj
        end
    end

    @testset "least squares initial x and y, $T" for T in all_reals
        cones = Cone{T}[Cones.Nonnegative{T}(4)]
        (A, b) = (T[1 2 0], T[3])
        G = T[-1 0 0; 0 -1 1; 0 0 -2; 1 1 1]
        (c, h) = (T[1, 2, -1], T[1, 0, 2, 9])
        for S in (Solvers.QRCholDenseSystemSolver, Solvers.SymIndefDenseSystemSolver),
            type in (Matrix, sparse, LinearMaps.LinearMap),
            preprocess in (true, false),
            dep in (0, 1), # number of dependent dual equalities
            modified in (false, true)

            dep == 1 && (modified || !preprocess) && continue
            data = map(M -> type(hcat(M, M[:, 1:dep])), (A, G))
            model =
                Hypatia.Models.Model{T}(vcat(c, c[1:dep]), data[1], b, data[2], h, cones)
            options = (; verbose = false, rescale = false, preprocess, syssolver = S{T}())
            solver = Solvers.Solver{T}(; iter_limit = 0, options...)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            if modified
                Solvers.modify_h(solver, 2 * h)
                Solvers.solve(solver)
            end

            (point, model) = (solver.point, solver.model)
            tol = 10 * sqrt(eps(T))
            (Am, Gm) = (Matrix{T}(model.A), Matrix{T}(model.G))
            x = vcat(Am, Gm) \ vcat(model.b, model.h - point.s)
            @test point.x ≈ x + Am \ (model.b - Am * x) rtol = tol
            @test point.y ≈ Am' \ (-model.c - Gm' * point.z) rtol = tol
        end
    end

    @testset "large entries without rescaling, $T" for T in (Float32, Float64)
        # minimize c x subject to a x = 1, where c a overflows, but not y = -c / a
        e = exponent(floatmax(T)) ÷ 2
        (c, a) = (T(2)^(e + 8), T(2)^(e - 2))
        model = Hypatia.Models.Model{T}([c], [a;;], T[1], zeros(T, 0, 1), T[], Cone{T}[])
        solver = Solvers.Solver{T}(verbose = false, rescale = false)
        Solvers.load(solver, model)
        Solvers.solve(solver)
        @test Solvers.get_status(solver) == Solvers.Optimal
        @test Solvers.get_x(solver) ≈ [inv(a)]
        @test Solvers.get_y(solver) ≈ [-c / a]

        # x₁ is not lost although its square and that of a underflow and overflow
        a = T(2)^(e - 12)
        x1 = T(2)^(-e - 88 * (T == Float64))
        (c, A, b) = (T[inv(x1), 0], T[a 0; 0 a], T[a * x1, a])
        model = Hypatia.Models.Model{T}(c, A, b, zeros(T, 0, 2), T[], Cone{T}[])
        Solvers.load(solver, model)
        Solvers.solve(solver)
        @test Solvers.get_status(solver) == Solvers.Optimal
        @test Solvers.get_primal_obj(solver) ≈ 1
        @test Solvers.get_dual_obj(solver) ≈ 1

        # the solutions from a Cholesky factorization are accurate, although c a overflows or a b underflows
        solver = Solvers.Solver{T}(verbose = false, rescale = false, preprocess = false)
        a = T(2)^(e ÷ 2 - 5)
        (small, large) = (floatmin(T), inv(floatmin(T)))
        for (c, a, b) in ((large, a, a / large), (inv(a) / small, inv(a), small))
            model = Hypatia.Models.Model{T}([c], [a;;], [b], zeros(T, 0, 1), T[], Cone{T}[])
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.Optimal
            @test Solvers.get_primal_obj(solver) ≈ 1
            @test Solvers.get_dual_obj(solver) ≈ 1
        end

        # a solution with the smallest norm does not overflow
        M = T[1 T(2)^(e ÷ 4 + 1); 0 T(2)^(e ÷ 4 + 1)]
        fact = Solvers.independent_cholesky((M,), eps(T))
        r = T(2)^(2 * e - 10)
        @test Solvers.least_norm(fact, (M,), [r, 0]) ≈ [r, -r]

        # an infinite value does not prove infeasibility
        point = solver.point
        (point.tau[], point.kap[]) = (0, 1)
        for (v, w) in ((point.x, point.y), (point.y, point.x))
            (v .= -Inf, w .= 0)
            Solvers.calc_measures(solver, (one(T), one(T), one(T)))
            @test isnothing(Solvers.convergence_status(solver))
        end
    end

    @testset "accurate initial point, $T" for T in (Float32, Float64)
        # the second equality fixes the objective at 1. y is accurate, although the condition number of
        # A A' is large
        a = T(T == Float64 ? 1e7 : 1e3)
        (c, A, b) = (T[a, 0], T[a 1; a 0], T[100 * a, 1])
        model = Hypatia.Models.Model{T}(c, A, b, zeros(T, 0, 2), T[], Cone{T}[])
        solver = Solvers.Solver{T}(verbose = false)
        Solvers.load(solver, model)
        Solvers.solve(solver)
        @test Solvers.get_status(solver) == Solvers.Optimal
        @test Solvers.get_primal_obj(solver) ≈ 1 rtol = sqrt(eps(T))
        @test Solvers.get_dual_obj(solver) ≈ 1 rtol = sqrt(eps(T))

        # equalities that are nearly dependent, up to init_tol_qr, count without preprocessing
        d = (T == Float64 ? T(2)^22 : T(2)^7)
        A = T[1 -d 0 0 0; 0 1 -d 0 0; 0 0 1 0 0; 0 0 0 1 0; 0 0 0 0 1]
        (b, c) = (T[0, 0, 4 / d, d ^ 2, 0], T[4 / d, 0, 0, 0, d ^ 2])
        model = Hypatia.Models.Model{T}(c, A, b, zeros(T, 0, 5), T[], Cone{T}[])
        for S in (Solvers.QRCholDenseSystemSolver, Solvers.SymIndefDenseSystemSolver)
            options = (; verbose = false, preprocess = false, syssolver = S{T}())
            solver = Solvers.Solver{T}(; options...)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.Optimal
            @test Solvers.get_primal_obj(solver) ≈ 16 rtol = 1e-3
            @test Solvers.get_dual_obj(solver) ≈ 16 rtol = 1e-3
        end

        # the same for sparse data
        (T == Float64 && Hypatia.USE_GPL_LIBS) || continue
        n = 128
        A = sparse(one(T) * I, n, n)
        A[1:2, 1:2] = [1 -1; 1 (-1 + T(2)^-40)]
        (b, c) = (zeros(T, n), zeros(T, n))
        b[2] = c[2] = T(2)^-20
        b[3] = c[4] = T(2)^14
        model = Hypatia.Models.Model{T}(c, A, b, zeros(T, 0, n), T[], Cone{T}[])
        syssolver = Solvers.SymIndefSparseSystemSolver{T}()
        solver = Solvers.Solver{T}(; verbose = false, preprocess = false, syssolver)
        Solvers.load(solver, model)
        Solvers.solve(solver)
        @test Solvers.get_status(solver) == Solvers.Optimal
        @test Solvers.get_primal_obj(solver) ≈ 1 rtol = 1e-3
        @test Solvers.get_dual_obj(solver) ≈ 1 rtol = 1e-3
    end

    @testset "initial point that is not finite" begin
        # minimize a x subject to a x = b and a x ≥ b - 2⁹⁵⁰, where b / a is too large for T
        T = Float64
        (a, b) = (T(2)^-40, T(2)^1000)
        cones = Cone{T}[Cones.Nonnegative{T}(1)]
        model = Hypatia.Models.Model{T}([a], [a;;], [b], [-a;;], [T(2)^950 - b], cones)
        solver = Solvers.Solver{T}(verbose = false, rescale = false)
        Solvers.load(solver, model)
        Solvers.solve(solver)
        @test Solvers.get_status(solver) == Solvers.NumericalFailure
        @test !Solvers.has_result(solver)
    end

    @testset "initial x from a sparse QR factorization" begin
        T = Float64
        Random.seed!(1)
        (n, p) = (8, 3)
        A1 = sprandn(T, p, n, 0.5) + sparse(one(T) * I, p, n)
        G1 = sparse(-one(T) * I, n, n)
        (A, G) = (hcat(A1, A1[:, 1:2]), hcat(G1, G1[:, 1:2])) # two dependent dual equalities
        (b, c) = (A * T.(1:(n + 2)), A' * ones(T, p) - G' * ones(T, n))
        cones = Cone{T}[Cones.Nonnegative{T}(n)]
        for S in (Solvers.SymIndefSparseSystemSolver, Solvers.QRCholDenseSystemSolver)
            S == Solvers.SymIndefSparseSystemSolver && !Hypatia.USE_GPL_LIBS && continue
            model = Hypatia.Models.Model{T}(c, A, b, G, zeros(T, n), cones)
            options =
                (; verbose = false, rescale = false, iter_limit = 0, syssolver = S{T}())
            solver = Solvers.Solver{T}(; options...)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            (; point, model) = solver
            @test model.n == n
            (Am, Gm) = (Matrix(model.A), Matrix(model.G))
            x = vcat(Am, Gm) \ vcat(model.b, model.h - point.s)
            @test point.x ≈ x + Am \ (model.b - Am * x)
        end

        # without preprocessing nothing is removed, and only the iterative solver starts without
        # factorizations
        for S in (
            Solvers.SymIndefSparseSystemSolver,
            Solvers.SymIndefDenseSystemSolver,
            Solvers.SymIndefIndirectSystemSolver,
        )
            S == Solvers.SymIndefSparseSystemSolver && !Hypatia.USE_GPL_LIBS && continue
            model = Hypatia.Models.Model{T}(c, A, b, G, zeros(T, n), cones)
            options = (; verbose = false, iter_limit = 0, syssolver = S{T}())
            solver = Solvers.Solver{T}(; options..., preprocess = false)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test (solver.model.n, solver.model.p) == (n + 2, p)
            is_indirect = (S == Solvers.SymIndefIndirectSystemSolver)
            @test isnothing(solver.A_fact) == isnothing(solver.AG_fact) == is_indirect
            @test A * Solvers.get_x(solver) ≈ b rtol = (is_indirect ? 1e-5 : 1e-12)
        end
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
        cones3 = Cone{T}[Cones.Nonnegative{T}(3)]
        for syssolver in setup_syssolvers
            solver = Solvers.Solver{T}(; verbose = false, syssolver = syssolver{T}())
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.Optimal
            @test Solvers.get_primal_obj(solver) ≈ 2.0^28

            # three shares that are rounded, and their total
            (c, A, b) =
                (T[1, 2, 3], T[1 0 0; 0 1 0; 0 0 1; 1 1 1], fill(333.33333333333, 4))
            b[4] = 1000
            shares = Hypatia.Models.Model{T}(c, A, b, -one(T) * I, zeros(T, 3), cones3)
            Solvers.load(solver, shares)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.Optimal
        end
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
            ),
            syssolver in setup_syssolvers

            b = T[1, 2, 1, b_last]
            for (c, A, b, status) in (
                (zeros(T, 3), A, b, primal_status),
                (b, Matrix(A'), zeros(T, 3), dual_status),
            )
                G = zeros(T, 1, length(c))
                model = Hypatia.Models.Model{T}(c, A, b, G, T[1], cones)
                solver = Solvers.Solver{T}(; verbose = false, syssolver = syssolver{T}())
                Solvers.load(solver, model)
                Solvers.solve(solver)
                @test Solvers.get_status(solver) == status
            end
        end
    end

    @testset "consistency check, sizes of b, $T" for T in all_reals
        inconsistent = Solvers.PrimalInconsistent
        (big, small) = (inv(eps(T)) / 2^12, T(2)^22 * eps(T))
        (d, huge) = (T == Float32 ? (T(1e-3), T(1e30)) : (T(1e-6), T(1e100)))
        for syssolver in setup_syssolvers,
            (A, b, rescale, status) in (
                # the last equality is 0 = 0, and the solution of the first one has rounding errors
                (T[1 1; 0 0], T[T(2) ^ 100, 0], false, Solvers.IterationLimit),
                # a contradiction in the last two equalities, which share no variables with the others
                (T[10 0 0; 3 7 0; 0 0 1; 0 0 1], T[big, 0, 0, small], true, inconsistent),
                # the last equality contradicts the first one, and the solution of the others is large
                (T[1 1; 1 1+d; 1 1], T[0, huge, huge], false, inconsistent),
            )

            n = size(A, 2)
            cones = Cone{T}[Cones.Nonnegative{T}(1)]
            model = Hypatia.Models.Model{T}(zeros(T, n), A, b, zeros(T, 1, n), T[1], cones)
            options = (; verbose = false, iter_limit = 0, rescale)
            solver = Solvers.Solver{T}(; options..., syssolver = syssolver{T}())
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == status
        end
    end

    @testset "dependent equalities that are hard to detect" begin
        T = Float64
        syssolvers = Any[setup_syssolvers...]
        Hypatia.USE_GPL_LIBS && push!(syssolvers, Solvers.SymIndefSparseSystemSolver)
        function setup_solve(c, A, b, G, h; options...)
            cones = Cone{T}[Cones.Nonnegative{T}(q) for q in length(h) if q > 0]
            solver = Solvers.Solver{T}(; verbose = false, options...)
            Solvers.load(solver, Hypatia.Models.Model{T}(c, A, b, G, h, cones))
            Solvers.solve(solver)
            return solver
        end
        (optimal, inconsistent) = (Solvers.Optimal, Solvers.PrimalInconsistent)

        for S in syssolvers, type in (Matrix, sparse)
            syssolver = S{T}()
            no_G = type(zeros(T, 0, 3))
            # the last equality is the first one times 0.3 plus the second one times 0.7, which are
            # not sparse, so that a solution with few nonzeros differs from the one of least norm
            A = T[1 1 1 2; 1 1.00001 2 1]
            A = [A; T[0.3 0.7] * A]
            G = type(-Matrix{T}(I, 4, 4))
            solver = setup_solve(
                ones(T, 4),
                type(A),
                A * T[1, 2, 3, 4],
                G,
                zeros(T, 4);
                syssolver,
            )
            @test Solvers.get_status(solver) == optimal
            @test solver.model.p == 2

            # the last two equalities have entries just above the tolerance, or next to large ones
            for (A, rescale) in (
                    (
                        T[
                            1 0 zeros(T, 1, 62);
                            zeros(T, 2) fill(2.5e-13, 2) zeros(T, 2, 62)
                        ],
                        true,
                    ),
                    (T[1e10 0 0; 0 1e-6 0; 0 1e-6 0], false),
                ),
                (b3, status) in ((1, optimal), (0, inconsistent))

                b = T[0, 1, b3]
                n = size(A, 2)
                (c, G_0) = (T.((1:n) .== 2), type(zeros(T, 0, n)))
                solver = setup_solve(c, type(A), b, G_0, T[]; syssolver, rescale)
                @test Solvers.get_status(solver) == status
            end

            # the solution is large compared with the right-hand side of the dependent equality
            A = T[1 2 0; 1 2 0; 0 3 0]
            solver = setup_solve(zeros(T, 3), type(A), T[0, 0, 300], no_G, T[]; syssolver)
            @test Solvers.get_status(solver) == optimal

            # the solution of the first equality overflows, so there is no proof of anything
            A = T[1e-10 0 0; 1e-10 0 0]
            (c, b) = (zeros(T, 3), T[1e300, 1e300])
            solver = setup_solve(c, type(A), b, no_G, T[]; syssolver, rescale = false)
            @test Solvers.get_status(solver) == Solvers.NumericalFailure

            # the products of the entries overflow
            if S != Solvers.SymIndefSparseSystemSolver
                A = T(1e160) * T[1 1 1 0; 1 2 0 1]
                (c, b) = (T[1, 2, 3, 4], A * ones(T, 4))
                solver =
                    setup_solve(c, type(A), b, G, zeros(T, 4); syssolver, rescale = false)
                @test Solvers.get_status(solver) == optimal
                @test Solvers.get_primal_obj(solver) ≈ 4 atol = test_tol(T)
            end

            # the initial x satisfies equalities that are nearly dependent
            A = T[1 1 0; 1 1+1e-7 0]
            options = (; syssolver, rescale = false, iter_limit = 0)
            solver = setup_solve(zeros(T, 3), type(A), T[0, 1], no_G, T[]; options...)
            @test A * Solvers.get_x(solver) ≈ T[0, 1] atol = 1e-8
            @test solver.model.p == 2

            # equalities that preprocessing keeps, because their difference is above the tolerance, are
            # not an error, although they are dependent up to rounding errors
            A = T(2)^30 * T[1 1 0; 1 1+8eps(T) 0]
            b = A * ones(T, 3)
            solver =
                setup_solve(zeros(T, 3), type(A), b, no_G, T[]; syssolver, rescale = false)
            @test Solvers.get_status(solver) == optimal
            @test solver.model.p == 2

            # rows of different magnitudes, where the last one is a combination of the others, and only
            # the first half of the variables has bounds
            (n, p) = (20, 6)
            for seed in 1:10
                A = T[
                    mod(5i^2 * j + 3i * j^2 + seed * i * j + i, 101) - 50 for
                    i in 1:p, j in 1:n
                ]
                A[p, :] = sum(A[i, :] for i in 1:(p - 1))
                A .*= T[2.0^mod(7i * seed, -20:0) / 50 for i in 1:p]
                G = [-Matrix{T}(I, 10, 10) zeros(T, 10, 10)]
                # x = s = z = ones and y = ones are feasible
                (c, b) = (-A' * ones(T, p) - G' * ones(T, 10), A * ones(T, n))
                options = (; syssolver, rescale = false)
                solver = setup_solve(c, type(A), b, type(G), zeros(T, 10); options...)
                @test Solvers.get_status(solver) == optimal
                @test solver.model.p == p - 1
                b[p] += 1
                solver = setup_solve(c, type(A), b, type(G), zeros(T, 10); options...)
                @test Solvers.get_status(solver) == inconsistent
            end

            # the rounding errors of a solution of the kept equalities are far larger than the entry of c
            # or b of the removed one, first for the dual equalities
            (c, A, G) = (T[1024, 1 / 256, 1 / 256], T[1024 256 256], T[1022 256 256])
            (b, h) = (A * ones(T, 3), G * ones(T, 3) .+ 1)
            for rescale in (true, false)
                solver = setup_solve(c, type(A), b, type(G), h; syssolver, rescale)
                @test Solvers.get_status(solver) == optimal
                @test Solvers.get_primal_obj(solver) ≈ 512 + 1 / 64 rtol = test_tol(T)
            end

            (n, p) = (60, 20)
            for seed in 1:3
                rng = Random.MersenneTwister(seed)
                A = Matrix{T}(sprandn(rng, T, p, n, 0.2))
                A[diagind(A)] .+= 1
                A = T(2) .^ rand(rng, -15:15, p + 1) .* [A; randn(rng, T, 1, p) * A]
                G = -Matrix{T}(I, n ÷ 2, n)
                # x = s = z = ones and y = zeros are feasible
                (c, b, h) = (-G' * ones(T, n ÷ 2), A * ones(T, n), zeros(T, n ÷ 2))
                solver = setup_solve(c, type(A), b, type(G), h; syssolver, rescale = false)
                @test Solvers.get_status(solver) == optimal
            end
        end
    end

    @testset "queries without a result" begin
        T = Float64
        solver = Solvers.Solver{T}(verbose = false)
        function test_no_result(status)
            @test Solvers.get_status(solver) == status
            @test !Solvers.has_result(solver)
            @test isnan(Solvers.get_primal_obj(solver))
            @test isnan(Solvers.get_dual_obj(solver))
            message = "no result for the current model (status $status)"
            for query in (Solvers.get_x, Solvers.get_y, Solvers.get_z, Solvers.get_s)
                @test_throws message query(solver)
            end
        end
        function test_no_solve(status)
            test_no_result(status)
            @test iszero(Solvers.get_num_iters(solver))
            @test iszero(Solvers.get_solve_time(solver))
        end
        test_no_solve(Solvers.NotLoaded)

        # minimize x subject to x ≥ 0, x = 1 and x = b₂
        cones = Cone{T}[Cones.Nonnegative{T}(1)]
        model = Hypatia.Models.Model{T}(T[1], T[1; 1;;], T[1, 1], T[-1;;], T[0], cones)
        function solve_consistent()
            Solvers.solve(solver)
            @test Solvers.has_result(solver)
            @test Solvers.get_x(solver) ≈ T[1]
        end
        Solvers.load(solver, model)
        test_no_solve(Solvers.Loaded)
        solve_consistent()
        # an old result is not returned for modified data
        for modify in (
            () -> Solvers.modify_c(solver, T[2]),
            () -> Solvers.modify_c(solver, [1], T[2]),
            () -> Solvers.modify_b(solver, T[1, 1]),
            () -> Solvers.modify_b(solver, [2], T[1]),
            () -> Solvers.modify_h(solver, T[1]),
            () -> Solvers.modify_h(solver, [1], T[1]),
            () -> Solvers.modify_obj_offset(solver, T(1)),
        )
            modify()
            test_no_solve(Solvers.Modified)
            solve_consistent()
        end
        # a modification that fails keeps the result
        @test_throws DimensionMismatch Solvers.modify_c(solver, T[])
        @test_throws BoundsError Solvers.modify_h(solver, [2], T[0])
        @test Solvers.get_x(solver) ≈ T[1]

        # an exception in a step, and an iterate that is not a solution
        Solvers.modify_h(solver, T[1])
        solver.stepper = StubStepper{T}(solver -> error("step failed"))
        @test_throws "step failed" Solvers.solve(solver)
        test_no_result(Solvers.SolveCalled)
        Solvers.modify_h(solver, T[1])
        solver.stepper = StubStepper{T}(solver -> (solver.point.tau[] = 0; false))
        Solvers.solve(solver)
        test_no_result(Solvers.NumericalFailure)

        Solvers.modify_b(solver, T[1, 2])
        Solvers.solve(solver)
        test_no_result(Solvers.PrimalInconsistent)
        Solvers.load(solver, model)
        test_no_solve(Solvers.Loaded)
    end

    @testset "invalid options" begin
        T = Float64
        for (options, message) in (
            ((; near_factor = 0.5), "`near_factor` is 0.5"),
            ((; tol_feas = -1), "`tol_feas` is -1.0"),
            ((; init_tol_qr = NaN), "`init_tol_qr` is NaN"),
        )
            @test_throws message Solvers.Solver{T}(; options...)
        end
    end

    @testset "sizes of the data" begin
        T = Float64
        cones = Cone{T}[Cones.Nonnegative{T}(1), Cones.EpiNormEucl{T}(2)]
        (c, A, b, G, h) = (ones(T, 2), ones(T, 1, 2), T[1], ones(T, 3, 2), ones(T, 3))
        for (data, message) in (
            ((c, A', b, G, h), "`A` has size (2, 1) but `b` has length 1 and `c` has"),
            ((c, I, b, G, h), "`A` has size (2, 2) but `b` has length 1 and `c` has"),
            ((c, A, b, sparse(G'), h), "`G` has size (2, 3) but `h` has length 3"),
            ((c, A, b, -I, h), "`G` has size (2, 2) but `h` has length 3"),
            ((c, A, b, ones(T, 4, 2), ones(T, 4)), "cones sum to 3 but `h` has length 4"),
        )
            err = @test_throws DimensionMismatch Hypatia.Models.Model{T}(data..., cones)
            @test occursin(message, err.value.msg)
        end
    end

    @testset "NaN or infinite entries of banded matrices, $T" for T in all_reals
        for x in T[2, NaN, Inf], (i, j) in ((1, 1), (1, 2), (3, 3))
            M = T[1 2 0; 2 3 4; 0 4 5]
            M[i, j] = M[j, i] = x
            for banded in (
                Diagonal(M),
                Bidiagonal(M, :U),
                Bidiagonal(M, :L),
                Tridiagonal(M),
                SymTridiagonal(diag(M), diag(M, 1)),
            )
                @test Hypatia.Models.all_finite(banded) == all(isfinite, Matrix(banded))
            end
        end
    end

    @testset "NaN or infinite data, $T" for T in all_reals
        # minimize x₁ + 2x₂ subject to x₁ + x₂ = 1 and x ≥ 0
        cones = Cone{T}[Cones.Nonnegative{T}(2)]
        data = (; c = T[1, 2], A = T[1 1], b = T[1], G = T[-1 0; 0 -1], h = T[0, 0])
        function load_model(options; obj_offset = zero(T), new_data...)
            (; c, A, b, G, h) = merge(data, new_data)
            model = Hypatia.Models.Model{T}(c, A, b, G, h, cones; obj_offset)
            solver = Solvers.Solver{T}(; verbose = false, options...)
            Solvers.load(solver, model)
            return solver
        end
        # `names` are the data with NaN or infinite entries after the setup
        function test_solve(solver, names)
            Solvers.solve(solver)
            is_good = isempty(names)
            status = (is_good ? Solvers.Optimal : Solvers.NonfiniteData)
            @test Solvers.get_status(solver) == status
            @test Hypatia.Models.nonfinite_data(solver.model) == names
            @test Solvers.has_result(solver) == is_good
            return
        end

        syssolver = Solvers.SymIndefDenseSystemSolver{T}()
        for options in ((;), (; rescale = false), (; syssolver)),
            x in T[NaN, Inf, -Inf],
            new_data in (
                (; c = T[1, x]),
                (; b = T[x]),
                (; h = T[x, 0]),
                (; obj_offset = x),
                (; A = T[1 x]),
                (; A = sparse(T[1 x])),
                (; A = T[1, x]'),
                (; G = T[-1 0; x -1]),
                (; G = sparse(T[-1 0; x -1])'),
                (; G = Diagonal(T[-1, x])),
                (; G = x * I),
                (; c = T[x, 1], G = T[-1 0; x -1]),
            )

            test_solve(load_model(options; new_data...), keys(new_data))
        end

        # linear operators that are converted to matrices
        test_solve(load_model((;); A = LinearMaps.LinearMap(T[NaN 1])), (:A,))
        test_solve(load_model((;); G = LinearMaps.LinearMap(T[-1 0; Inf -1])), (:G,))

        # entries that are too large for T, unless rescaling makes them small enough
        M = 2 * big(floatmax(T)) # infinite if T is BigFloat, which has no wider type
        for new_data in (T == BigFloat ? () : ((; A = [M M]), (; G = -M * I)))
            test_solve(load_model((; rescale = false); new_data...), keys(new_data))
            square_data = map(X -> M * X, new_data)
            test_solve(load_model((;); square_data...), keys(new_data))
        end

        # modified data, which can become too large when they are rescaled
        small = (; c = T[1, 1e-4], A = T[1 1e-4], G = T[-1 0; 0 -1e-4])
        solver = load_model((;); small...)
        test_solve(solver, ())
        for (modify, name, bad, good) in (
            (Solvers.modify_c, :c, T[1, NaN], small.c),
            (Solvers.modify_c, :c, T[1, floatmax(T)], small.c),
            (Solvers.modify_b, :b, T[Inf], T[1]),
            (Solvers.modify_h, :h, T[NaN, 0], T[0, 0]),
            (Solvers.modify_obj_offset, :obj_offset, T(NaN), T(0)),
        )
            @test solver.reuse_setup
            modify(solver, bad)
            test_solve(solver, (name,))
            modify(solver, good)
            test_solve(solver, ())
        end
    end

    @testset "vectors of any real type" begin
        # minimize x₁ + 2x₂ + 3 subject to x₁ + x₂ = 1 and x ≥ 0
        T = Float64
        cones = Cone{T}[Cones.Nonnegative{T}(2)]
        model =
            Hypatia.Models.Model{T}(1:2, [1 1], [1], -I, spzeros(2), cones, obj_offset = 3)
        solver = Solvers.Solver{T}(verbose = false)
        Solvers.load(solver, model)
        Solvers.solve(solver)
        @test Solvers.get_primal_obj(solver) ≈ 4 atol = 1e-6
        # minimize 2x₁ + 3x₂ + 1 subject to x₁ + x₂ = 2 and x ≥ (0, 1)
        Solvers.modify_c(solver, 2:3)
        Solvers.modify_b(solver, [1], [2])
        # indices that do not start at 1
        Solvers.modify_h(solver, view([5, 0, -1], Base.IdentityUnitRange(2:3)))
        Solvers.modify_obj_offset(solver, 1)
        Solvers.solve(solver)
        @test Solvers.get_primal_obj(solver) ≈ 6 atol = 1e-6

        # nothing is modified if there is an error
        @test_throws DimensionMismatch Solvers.modify_b(solver, T[])
        @test_throws DimensionMismatch Solvers.modify_h(solver, [2], [1, 0])
        @test_throws BoundsError Solvers.modify_h(solver, [2, 3], [1, 0])
        @test_throws MethodError Solvers.modify_c(solver, Real[1, NoFloatReal()])
        orig_model = solver.orig_model
        @test orig_model.c == 2:3 && orig_model.b == [2] && orig_model.h == [0, -1]
        @test Solvers.get_status(solver) == Solvers.Optimal
    end

    @testset "equalities without variables" begin
        T = Float64
        cones = Cone{T}[Cones.Nonnegative{T}(1)]
        for A in (zeros(T, 2, 0), spzeros(T, 2, 0)), syssolver in setup_syssolvers
            model =
                Hypatia.Models.Model{T}(T[], A, zeros(T, 2), zeros(T, 1, 0), T[1], cones)
            solver = Solvers.Solver{T}(; verbose = false, syssolver = syssolver{T}())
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

        @testset "failed sparse factorization" begin
            for (cache, d) in (
                # singular after the shift of the diagonal too
                (Hypatia.UMFPACKNonSymCache{Float64}(), -sqrt(eps())),
                (Hypatia.CHOLMODSymCache{Float64}(), -1.0),
            )
                @test !Hypatia.update_fact(cache, sparse([1, 2], [1, 2], [0, d]))
                @test Hypatia.update_fact(cache, sparse([1, 2], [1, 2], [1, d]))
            end
        end
    end

    @testset "UniformScaling and LinearMap data" begin
        T = Float64
        (c, b, h) = (T[2, 1], T[1], zeros(T, 2))
        cones = Cone{T}[Cones.Nonnegative{T}(2)]
        (A_op, G_op) = LinearMaps.LinearMap.((T[1 1], Matrix{T}(-I, 2, 2)))
        syssolver = Solvers.SymIndefIndirectSystemSolver{T}()
        symindef = (; syssolver = Solvers.SymIndefDenseSystemSolver{T}())
        indirect = (; syssolver)
        for (A, b, G, opt_val) in (
                (I, T[1, 2], -I, 4),
                (T[1 1], T[1], -I, 1),
                (T[1 1], T[1], G_op, 1),
                (A_op, T[1], T[-1 0; 0 -1], 1),
                (A_op, T[1], G_op, 1),
                (zeros(T, 0, 2), T[], G_op, 0),
            ),
            rescale in (false, true),
            options in ((;), symindef, indirect)

            model = Hypatia.Models.Model{T}(c, A, b, G, h, cones)
            solver = Solvers.Solver{T}(; verbose = false, rescale, options...)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.Optimal
            @test Solvers.get_primal_obj(solver) ≈ opt_val atol = 1e-6
            # the indirect solver keeps operators, which are not rescaled
            keeps_operator = (options === indirect && (A === A_op || G === G_op))
            @test isnothing(solver.scaling) == (!rescale || keeps_operator)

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
        # minimize the norm of x subject to sum(x) = 6
        T = Float64
        cones = Cone{T}[Cones.EpiNormEucl{T}(4)]
        (c, A, G) = (T[1, 0, 0, 0], T[0 1 1 1], -one(T) * I)
        model = Hypatia.Models.Model{T}(c, A, T[6], G, zeros(T, 4), cones)
        for (near_factor, status) in (
            (1, r"IterationLimit after 1 iteration and [0-9.]+ seconds"),
            (
                1e12,
                r"NearOptimal after 1 iteration and [0-9.]+ seconds \(stopped by IterationLimit\)",
            ),
        )
            solver = Solvers.Solver{T}(; iter_limit = 1, near_factor)
            Solvers.load(solver, model)
            @test occursin("status is " * status * "\n", get_log(solver))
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
            ),
            syssolver in setup_syssolvers

            G = zeros(T, 1, length(c))
            model = Hypatia.Models.Model{T}(c, A, b, G, T[1], cones)
            solver = Solvers.Solver{T}(; verbose = false, syssolver = syssolver{T}())
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == status
        end

        for T in (Float32, Float64)
            # a contradiction in equalities with large terms that cancel, or with huge entries
            A = T[1 1 0; 1 1 0; 0 1/1024 0]
            (b, c) = (T[0, 1 / 8, 1], T[0, 0, 1])
            # a contradiction next to larger entries of b that cancel. 2²⁷ + 1 is rounded to 2²⁷ in Float32,
            # so the contradiction is not found next to such entries
            A5 = sparse(T[2 0 0; 0 2 0; 1 -1 0; 1 -1 0])
            large = (T == Float32 ? T(2)^12 : T(2)^27)
            b5 = T[large, large, 0, 1]
            # the same contradiction next to an unrelated large entry
            A4 = T[1 1 0 0; 1 1 0 0; 0 1/64 0 0; 0 0 1 0]
            b4 = T[0, 1 / 2048, 1 / 16, 4]
            M = floatmax(T)
            for (c, A, b, G, h, status) in (
                    (c, A, b, T[0 0 -1], T[-4096], Solvers.PrimalInconsistent),
                    (T[0, 0, 1], A5, b5, T[0 0 -1], T[0], Solvers.PrimalInconsistent),
                    (T[0, 0, 0, 1], A4, b4, T[0 0 0 -1], T[0], Solvers.PrimalInconsistent),
                    (
                        b,
                        zeros(T, 0, 3),
                        T[],
                        Matrix(A'),
                        ones(T, 3),
                        Solvers.DualInconsistent,
                    ),
                    (
                        T[1],
                        ones(T, 2, 1),
                        T[3 * (M / 4), 5 * (M / 8)],
                        T[0;;],
                        T[1],
                        Solvers.PrimalInconsistent,
                    ),
                    # the bound on the rounding errors overflows if it does not include eps(T) early
                    (
                        T[1],
                        T[1; 3 / 4;;],
                        T[3 * (M / 4), M / 8],
                        T[0;;],
                        T[1],
                        Solvers.PrimalInconsistent,
                    ),
                    # the terms of the combination overflow, so there is no proof of anything
                    (
                        T[1],
                        ones(T, 2, 1),
                        T[M - M / 20, M / 10],
                        T[0;;],
                        T[1],
                        Solvers.NumericalFailure,
                    ),
                ),
                syssolver in setup_syssolvers

                cones = Cone{T}[Cones.Nonnegative{T}(length(h))]
                model = Hypatia.Models.Model{T}(c, A, b, G, h, cones)
                syssolver = syssolver{T}()
                solver = Solvers.Solver{T}(; verbose = false, rescale = false, syssolver)
                Solvers.load(solver, model)
                Solvers.solve(solver)
                @test Solvers.get_status(solver) == status
            end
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

    if Hypatia.USE_GPL_LIBS
        @testset "cone equations, dual barrier $use_dual" for use_dual in (false, true)
            # near the boundary, the Hessians are about 1e7
            T = Float64
            del = 1e-7
            cones = Cone{T}[
                Cones.Nonnegative{T}(2),
                Cones.EpiNormInf{T, T}(3, use_dual = use_dual),
            ]
            A = sparse(T[1 1 1 0])
            G = sparse(T[-1 0 0 0; 0 -1 0 0; 0 0 -1 0; 0 0 0 -1; 0 1 0 0])
            model = Hypatia.Models.Model{T}(T[1, 2, 3, 1], A, T[2], G, zeros(T, 5), cones)
            syssolver = Solvers.SymIndefSparseSystemSolver{T}()
            solver = Solvers.Solver{T}(;
                verbose = false,
                iter_limit = 0,
                rescale = false,
                syssolver,
            )
            Solvers.load(solver, model)
            Solvers.solve(solver)
            (; point, stepper) = solver
            point.s .= [1, del, 1, 1 - del, 0]
            point.z .= [del, 1, 1, del - 1, 0]
            solver.mu = del
            for (cone, s_k, z_k) in zip(solver.model.cones, point.s_views, point.z_views)
                primal_k = (Cones.use_dual_barrier(cone) ? z_k : s_k)
                Cones.load_point(cone, primal_k, inv(sqrt(del)))
                Cones.reset_data(cone)
                @test Cones.is_feas(cone)
                Cones.grad(cone)
            end
            @test Solvers.update_lhs(syssolver, solver)
            (; dir, rhs, temp) = stepper
            rhs.vec .= [cospi(T(i^2) / 7 + T(i) / 5) for i in eachindex(rhs.vec)]
            Solvers.solve_system(syssolver, solver, dir, rhs)
            Solvers.apply_lhs(stepper, solver)
            # the shifts leave a residual in the equations of the data only
            shift = 4 * sqrt(eps(T))
            for (lhs_i, rhs_i, dir_i) in
                ((temp.x, rhs.x, dir.x), (temp.y, rhs.y, dir.y), (temp.z, rhs.z, dir.z))
                @test lhs_i ≈ rhs_i - shift * dir_i atol = 1e-6
            end
            @test temp.tau ≈ rhs.tau atol = 1e-6
            @test temp.s ≈ rhs.s atol = 1e-6
            @test temp.kap ≈ rhs.kap
        end

        @testset "cone equation with a Hessian that is not accurate" begin
            # the Hessian at (1, 1 - 2⁻³⁰) is K'K for K = [2³⁰ -2³⁰; 1 0], which loses the entry 1
            T = Float64
            mats = [Matrix{T}(I, 2, 2), T[-1 0; 0 0]]
            cone = Cones.LinMatrixIneq{T, T}(mats; use_dual = true)
            Cones.setup_data!(cone)
            Cones.load_point(cone, T[1, 1 - 2.0 ^ -30])
            Cones.reset_data(cone)
            @test Cones.is_feas(cone)
            Cones.grad(cone)
            u = zeros(T, 2)
            Solvers.solve_cone(u, ones(T, 2), zeros(T, 2), zeros(T, 2), cone, true)
            @test u ≈ T[-1, 0]
        end

        @testset "equal rows with many entries" begin
            # two or three active constraints that are equal, and bounds that are inactive
            T = Float64
            n = 10000
            for j in 1:4
                k = 2 + j % 2
                v = [1.5 + cospi(T(i^2) / 7 + T(i * j) / 5) / 2 for i in 1:(2n)]
                G = [sparse(ones(T, k, n)); sparse(T(1) * I, n, n); sparse(T(-1) * I, n, n)]
                (s, z) = (vcat(zeros(T, k), v), vcat(v[1:k], zeros(T, 2n)))
                (c, h) = (-G' * z, G * (v[2:(n + 1)] .- 1.5) + s)
                cones = Cone{T}[Cones.Nonnegative{T}(k), Cones.Nonnegative{T}(2n)]
                model = Hypatia.Models.Model{T}(c, spzeros(T, 0, n), T[], G, h, cones)
                syssolver = Solvers.SymIndefSparseSystemSolver{T}()
                options =
                    (; verbose = false, preprocess = false, rescale = false, syssolver)
                solver = Solvers.Solver{T}(; options...)
                Solvers.load(solver, model)
                Solvers.solve(solver)
                @test Solvers.get_status(solver) == Solvers.Optimal
            end
        end

        @testset "equal columns with many entries" begin
            # two equal columns with entries of both signs, and every second constraint is active
            T = Float64
            (n, k) = (3000, 2)
            for j in 1:4
                v = [1.5 + cospi(T(i^2) / 7 + T(i * j) / 5) / 2 for i in 1:n]
                B = sparse([T((-1)^(i ÷ 2)) for i in 1:n, _ in 1:k])
                G = [B sparse(T(-1) * I, n, n); spzeros(T, n, k) sparse(T(-1) * I, n, n)]
                is_active = isodd.((1:(2n)) .+ j)
                (s, z) = (.!is_active .* [v; v], is_active .* [v; v])
                (c, h) = (-G' * z, G * ones(T, k + n) + s)
                cones = Cone{T}[Cones.Nonnegative{T}(2n)]
                A = spzeros(T, 0, k + n)
                model = Hypatia.Models.Model{T}(c, A, T[], G, h, cones)
                syssolver = Solvers.SymIndefSparseSystemSolver{T}()
                # the equal columns are kept
                options =
                    (; verbose = false, preprocess = false, rescale = false, syssolver)
                solver = Solvers.Solver{T}(; options...)
                Solvers.load(solver, model)
                Solvers.solve(solver)
                @test Solvers.get_status(solver) == Solvers.Optimal
            end
        end

        @testset "nearly singular matrices" begin
            T = Float64
            for (G, cones, points) in (
                # inverse Hessians that are singular after rounding, and whose columns are eliminated
                # before the one of the variable, which has more nonzeros
                (
                    sparse(repeat(T[-1; 0;;], 3)),
                    [Cones.EpiNormEucl{T}(2) for _ in 1:3],
                    fill(T[2 ^ 18, 2 ^ 18 - 2.0 ^ -16], 3),
                ),
                # two equal rows with tiny inverse Hessians, which are eliminated after the variables
                (
                    sparse([ones(T, 2, 1000); -I]),
                    [Cones.Nonnegative{T}(2), Cones.Nonnegative{T}(1000)],
                    [fill(2.0 ^ -14, 2), fill(2.0 ^ 14, 1000)],
                ),
            )
                (q, n) = size(G)
                model = Hypatia.Models.Model{T}(
                    ones(T, n),
                    spzeros(T, 0, n),
                    T[],
                    G,
                    zeros(T, q),
                    Cone{T}[cones...],
                )
                syssolver = Solvers.SymIndefSparseSystemSolver{T}()
                solver = Solvers.Solver{T}(;
                    verbose = false,
                    iter_limit = 0,
                    rescale = false,
                    syssolver,
                )
                Solvers.load(solver, model)
                Solvers.solve(solver)
                for (cone, point) in zip(solver.model.cones, points)
                    Cones.load_point(cone, point)
                    Cones.reset_data(cone)
                    @test Cones.is_feas(cone)
                    Cones.grad(cone)
                end
                @test Solvers.update_lhs(syssolver, solver)
            end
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
            @test Solvers.get_num_iters(solver) <= 20
        end

        # the solve stops at the current point if the residual of a direction is NaN, which
        # can happen for a finite direction: -c'x - κ and -b'y overflow with opposite signs
        steppers = (Solvers.CombinedStepper{T}, Solvers.PredOrCentStepper{T})
        for (stepper, num_dirs) in zip(steppers, (4, 2)), failed_dir in 1:num_dirs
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
            solver = Solvers.Solver{T}(; verbose = false, stepper = stepper(), syssolver)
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
        for stepper in (Solvers.CombinedStepper{T}, Solvers.PredOrCentStepper{T}),
            inner in
            (Solvers.QRCholDenseSystemSolver{T}, Solvers.SymIndefDenseSystemSolver{T})

            syssolver = FailingLHSSystemSolver{T}(inner())
            stepper = stepper()
            solver =
                Solvers.Solver{T}(; verbose = false, near_factor = 1, stepper, syssolver)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.NumericalFailure
            @test Solvers.get_num_iters(solver) == 1
            @test all(isfinite, Solvers.get_x(solver))
        end
    end

    @testset "factorization of a nearly singular matrix, $T" for T in all_reals
        # a small shift of the diagonal suffices only if the matrix is singular up to rounding
        for (last_diag, is_near) in ((1 - eps(T), true), (T(1) / 2, false))
            M = Symmetric(T[1 1; 1 last_diag])
            @test !issuccess(cholesky(M; check = false))
            fact = Hypatia.posdef_fact_copy!(zero(M), M)
            @test (fact isa Cholesky) == is_near
            x = fact \ T[1, 2]
            @test norm(M * x - T[1, 2]) <= 10 * eps(T) * norm(x)
        end
    end

    @testset "few iterations with a large right-hand side" begin
        # minimize c x subject to A x = b, x >= 0, where b is large, so the initial point is far from
        # x >= 0; this x is feasible and y = -1, z = 1 - x certifies that it is optimal
        T = Float64
        (m, n) = (10, 30)
        A = T[1 + cos(i * j) for i in 1:m, j in 1:n]
        x = T.(1:n .<= m)
        c = (1 .- x) + vec(sum(A; dims = 1))
        cones = Cone{T}[Cones.Nonnegative{T}(n)]
        for f in (1e4, 1e6),
            syssolver in
            (Solvers.QRCholDenseSystemSolver{T}(), Solvers.SymIndefDenseSystemSolver{T}())

            model =
                Hypatia.Models.Model{T}(c, A, f * A * x, -one(T) * I, zeros(T, n), cones)
            solver = Solvers.Solver{T}(; verbose = false, iter_limit = 19, syssolver)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.Optimal
            @test Solvers.get_primal_obj(solver) ≈ f * dot(c, x) rtol = 1e-7
        end
    end

    @testset "Optimal only if the objective values agree, $T" for T in all_reals
        # minimize c x subject to x >= 1 / c, for a small c: since x is large, the dual objective
        # value z / c is inaccurate even if the residual c - z is small
        c = eps(T)^T(0.4)
        cones = Cone{T}[Cones.Nonnegative{T}(1)]
        model = Hypatia.Models.Model{T}([c], zeros(T, 0, 1), T[], T[-1;;], [-inv(c)], cones)
        for syssolver in (
            Solvers.QRCholDenseSystemSolver{T}(),
            Solvers.SymIndefDenseSystemSolver{T}(),
            Solvers.NaiveElimDenseSystemSolver{T}(),
            Solvers.NaiveDenseSystemSolver{T}(),
        )
            solver = Solvers.Solver{T}(; verbose = false, syssolver)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.Optimal
            @test Solvers.get_primal_obj(solver) ≈ 1 rtol = 2 * solver.tol_rel_opt
            @test Solvers.get_dual_obj(solver) ≈ 1 rtol = 2 * solver.tol_rel_opt
        end
    end

    @testset "objective values wrong by the same amount, $T" for T in all_reals
        # minimize c x subject to x >= h: with rescaling, the initial point is x = h + 1 / delta
        # and z = delta, so s'z = 1, but the objective values c x and h z are both too large by
        # about 1 and agree up to delta, because the small residual z - c is multiplied by x
        delta = eps(T)^T(0.3)
        c = delta * (1 - delta)
        h = inv(delta)^2
        cones = Cone{T}[Cones.Nonnegative{T}(1)]
        model = Hypatia.Models.Model{T}([c], zeros(T, 0, 1), T[], T[-1;;], [-h], cones)
        for syssolver in (
            Solvers.QRCholDenseSystemSolver{T}(),
            Solvers.SymIndefDenseSystemSolver{T}(),
            Solvers.NaiveElimDenseSystemSolver{T}(),
            Solvers.NaiveDenseSystemSolver{T}(),
        )
            solver = Solvers.Solver{T}(; verbose = false, rescale = true, syssolver)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_num_iters(solver) > 0 # not the initial point
            @test Solvers.get_status(solver) == Solvers.Optimal
            @test Solvers.get_primal_obj(solver) ≈ c * h rtol = 2 * solver.tol_rel_opt
            @test Solvers.get_dual_obj(solver) ≈ c * h rtol = 2 * solver.tol_rel_opt
        end
    end

    @testset "Optimal at a given point, $T" for T in all_reals
        # one variable, one equality and one inequality, with the data and the point set below
        cones = Cone{T}[Cones.Nonnegative{T}(1)]
        model = Hypatia.Models.Model{T}(T[1], T[1;;], T[1], T[-1;;], T[0], cones)
        syssolver = Solvers.SymIndefDenseSystemSolver{T}()
        options = (; preprocess = false, rescale = false, iter_limit = 0, syssolver)
        solver = Solvers.Solver{T}(; verbose = false, options...)
        Solvers.load(solver, model)
        Solvers.solve(solver)
        function is_optimal(c, A, b, G, h, point)
            m = solver.model
            (m.c[1], m.A[1], m.b[1], m.G[1], m.h[1]) = (c, A, b, G, h)
            solver.point.vec .= point
            Solvers.calc_measures(solver, map(v -> inv.(1 .+ abs.(v)), (c, b, [h])))
            return Solvers.convergence_status(solver) == Solvers.Optimal
        end
        tol = solver.tol_rel_opt

        # at x = y = z = 1, both objective values are 1 and s'z is 0.3 tolerances; for the nearby
        # model, the primal value is larger by dx, and the dual value by dy + dz
        for (dx, dy, dz, optimal) in (
            (1.2, 0.4, 0.5, false),
            (-0.9, -0.6, -0.6, false),
            (0.9, 0.5, 0.1, true),
            (0.9, 0.1, 0.5, true),
        )
            (dx, dy, dz) = tol .* T.((dx, dy, dz))
            half = T(0.5)
            point = half * [1, 1, 1, 1, dx - dy - dz, 1] # x, y, z, tau, s, kappa
            (A, G) = (-half - dy, -half - dx + dy)
            @test is_optimal(one(T), A, -half, G, -half, point) == optimal
        end

        # the objective values c x / tau and -b y / tau overflow, and are opposite or equal
        (x, c, tau) = (floatmax(T) / 4, tol / 4, tol / 32)
        for y in (c, -c)
            @test !is_optimal(c, tau, x, zero(T), zero(T), [x, y, 0, tau, 0, 1])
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
            ),
            syssolver in setup_syssolvers

            q = size(G, 1)
            cones = Cone{T}[Cones.Nonnegative{T}(q)]
            model = Hypatia.Models.Model{T}(c, T[1 0], b, G, zeros(T, q), cones)
            solver = Solvers.Solver{T}(; verbose = false, syssolver = syssolver{T}())
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == status
        end
    end

    # with large data, tau and so the dual point are close to zero before the residuals are small
    @testset "large right-hand side, $T" for T in all_reals
        # minimize x₁ + 2x₂ + 3x₃ + x₄ subject to x₁ + x₂ + x₃ = β, x₁ + 2x₂ + x₄ = 2β, x ≥ 0
        β = inv(sqrt(eps(T)))
        (c, A, G) = (T[1, 2, 3, 1], T[1 1 1 0; 1 2 0 1], -one(T) * I)
        cones = Cone{T}[Cones.Nonnegative{T}(4)]
        model = Hypatia.Models.Model{T}(c, A, T[β, 2β], G, zeros(T, 4), cones)
        solver = Solvers.Solver{T}(verbose = false)
        Solvers.load(solver, model)
        Solvers.solve(solver)
        @test Solvers.get_status(solver) == Solvers.Optimal
        @test Solvers.get_primal_obj(solver) ≈ 2β rtol = 2 * solver.tol_rel_opt
    end

    @testset "least squares with data near 110" begin
        # minimize t subject to t ≥ Σᵢ (x - aᵢ)², where the solution x is the mean of a
        T = Float64
        a = 110 .+ T[0.3, -0.2, 0.1, 0.4, -0.5, 0.2, -0.1, 0.6, -0.3, 0.05]
        G = T[0 0; -2sum(a) -1; -sqrt(20) 0]
        h = T[1, -sum(abs2, a), 0]
        cones = Cone{T}[Cones.EpiPerSquare{T}(3)]
        model = Hypatia.Models.Model{T}(T[0, 1], zeros(T, 0, 2), T[], G, h, cones)
        solver = Solvers.Solver{T}(verbose = false)
        Solvers.load(solver, model)
        Solvers.solve(solver)
        @test Solvers.get_status(solver) == Solvers.Optimal
        @test Solvers.get_primal_obj(solver) ≈ 1.02225 atol = 1e-6
        @test Solvers.get_x(solver)[1] ≈ 110.055 atol = 1e-5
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
        As = [T[1 0], T[1, 0]', sparse(T[1 0]), sparse(T[1, 0])']
        push!(As, sparse(Int32[1], Int32[1], T[1], 1, 2))
        Gs = [T[0 -1], sparse(T[0 -1]), T[0, -1]', -one(T) * I]
        for A in vcat(As, [zeros(T, 0, 2)]), G in Gs, preprocess in (true, false)
            q = (G isa UniformScaling ? 2 : 1)
            iszero(size(A, 1)) && q == 1 && continue
            b = ones(T, size(A, 1))
            cones = Cone{T}[Cones.Nonnegative{T}(q)]
            solver = Solvers.Solver{T}(; verbose = false, rescale = false, preprocess)
            model = Hypatia.Models.Model{T}(T[0, 1], A, b, G, zeros(T, q), cones)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.Optimal
            @test Solvers.get_primal_obj(solver) ≈ 0 atol = 1e-6
        end

        # the index type suffices for each matrix, but not for both together
        n = 181
        (A, G) = map(M -> SparseMatrixCSC{T, Int16}(M), (ones(T, 1, n), -ones(T, n, n) - I))
        cones = Cone{T}[Cones.Nonnegative{T}(n)]
        for (A, G) in ((A, G), (copy(A')', copy(G')'))
            solver = Solvers.Solver{T}(; verbose = false, rescale = false)
            model = Hypatia.Models.Model{T}(ones(T, n), A, T[1], G, zeros(T, n), cones)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.Optimal
            @test Solvers.get_primal_obj(solver) ≈ 1
            @test solver.model.G isa SparseMatrixCSC{T, Int}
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
            @test_logs (:warn, r"primal equalities appear to be dependent") begin
                Solvers.solve(solver)
            end
            @test Solvers.get_status(solver) == Solvers.Optimal
            @test Solvers.get_primal_obj(solver) ≈ n atol = 1e-5
        end
    end

    @testset "indirect solvers tests" begin
        println("\nstarting indirect solvers tests")
        for inst_name in inst_indirect, T in diff_reals
            options = (;
                default_options...,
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
            name = Solvers.solver_name(options.syssolver)
            test_instance_solver(inst_name, T, options, name)
        end

        # minimize x subject to x ≥ 1, where the transpose of G is a vector
        for (syssolver, _) in syssolvers
            T = Float64
            cones = Cone{T}[Cones.Nonnegative{T}(1)]
            model = Hypatia.Models.Model{T}(T[1], zeros(T, 0, 1), T[], T[-1]', T[-1], cones)
            solver = Solvers.Solver{T}(verbose = false, syssolver = syssolver{T}())
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.Optimal
            @test Solvers.get_primal_obj(solver) ≈ 1
        end

        @testset "matrices and directions" begin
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
            solver = Solvers.Solver{T}(;
                verbose = false,
                iter_limit = 3,
                syssolver = Solvers.SymIndefDenseSystemSolver{T}(),
            )
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.IterationLimit

            function get_lhs(syssolver)
                Solvers.load(syssolver, solver)
                @test Solvers.update_lhs(syssolver, solver)
                return syssolver.block_solver.lhs
            end
            for elim in (Solvers.Naive, Solvers.NaiveElim, Solvers.SymIndef)
                is_symmetric = (elim == Solvers.SymIndef)
                dense = get_lhs(Solvers.BlockSystemSolver{T, elim, Solvers.Dense{T}}())
                if Hypatia.USE_GPL_LIBS
                    sparse = Matrix(
                        get_lhs(Solvers.BlockSystemSolver{T, elim, Solvers.Sparse{T}}()),
                    )
                    expected = (is_symmetric ? tril(dense) : copy(dense))
                    if is_symmetric # the diagonal is shifted
                        num_xy = solver.model.n + solver.model.p
                        # the rows and columns of A and G, without the cone blocks
                        data = Matrix(Symmetric(dense, :L))
                        data[(num_xy + 1):end, (num_xy + 1):end] .= 0
                        sizes = max.(1, vec(sum(abs2, data, dims = 1)))
                        # an entry of a column of the data counts relative to its row
                        x_idxs = 1:(solver.model.n)
                        rel_data = (data ./ sqrt.(sizes))[(solver.model.n + 1):end, x_idxs]
                        sizes[x_idxs] = max.(1, vec(sum(abs2, rel_data, dims = 1)))
                        shifts = 4 * sqrt(eps(T)) * sizes
                        shifts[(solver.model.n + 1):end] .*= -1
                        for idxs in solver.model.cone_idxs
                            block = dense[num_xy .+ idxs, num_xy .+ idxs]
                            rel_shift = count(!iszero, block[:, 1]) * eps(T)
                            shifts[num_xy .+ idxs] += rel_shift * diag(block)
                        end
                        expected[diagind(expected)] .+= shifts
                    end
                    @test sparse ≈ expected rtol = 10 * eps(T)
                end
                if is_symmetric # the direct solvers store only the lower triangle
                    indirect = get_lhs(Solvers.SymIndefIndirectSystemSolver{T}())
                    @test Matrix(indirect) ≈ Symmetric(dense, :L)
                end
            end

            # directions solve the 6x6 system, whose products do not use the blocks
            rhs = Solvers.Point(solver.model)
            rhs.vec .= rand(T, length(rhs.vec))
            direct_solvers = Solvers.SystemSolver{T}[S{T}() for (S, _) in syssolvers]
            push!(
                direct_solvers,
                Solvers.NaiveElimDenseSystemSolver{T}(use_inv_hess = false),
            )
            for syssolver in direct_solvers
                Solvers.load(syssolver, solver)
                @test Solvers.update_lhs(syssolver, solver)
                fill!(solver.stepper.dir.vec, NaN) # not the direction of the solver before
                Solvers.solve_system(syssolver, solver, solver.stepper.dir, rhs)
                @test Solvers.apply_lhs(solver.stepper, solver).vec ≈ rhs.vec rtol = 1e-5
            end
        end
    end

    @testset "projections of QRChol, $T" for T in all_reals
        # the direction for a right-hand side solves the full system, for either projection
        function test_direction(A, G, cones, use_dual_form; rescale = true)
            (p, (q, n)) = (size(A, 1), size(G))
            test_rand(k) = T[cospi(T(i^2) / 7 + T(i) / 5) for i in 1:k]
            model = Hypatia.Models.Model{T}(
                test_rand(n),
                A,
                test_rand(p),
                G,
                test_rand(q),
                cones,
            )
            syssolver = Solvers.QRCholDenseSystemSolver{T}(; use_dual_form)
            options = (; default_options..., syssolver, rescale, iter_limit = 2)
            solver = Solvers.Solver{T}(; options...)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            (dim_primal, dim_dual) = (n - p, p + q - n)
            use_dual = something(use_dual_form, dim_dual < dim_primal)
            lhs = syssolver.lhs
            @test size(lhs, 1) == (use_dual ? dim_dual : dim_primal)
            rhs = Solvers.Point(solver.model)
            dir = solver.stepper.dir
            @test Solvers.update_lhs(syssolver, solver)
            for only_cones in (false, true)
                rhs.vec .= test_rand(length(rhs.vec))
                only_cones && foreach(v -> fill!(v, 0), (rhs.x, rhs.y, rhs.z))
                fill!(dir.vec, NaN)
                Solvers.solve_system(syssolver, solver, dir, rhs)
                # the entries of the direction are large for a small mu
                res = Solvers.apply_lhs(solver.stepper, solver).vec - rhs.vec
                @test norm(res) <= 1000 * eps(T) * norm(dir.vec)
            end
        end

        cones = Cone{T}[
            Cones.Nonnegative{T}(3),
            Cones.EpiNormInf{T, T}(4, use_dual = true),
            Cones.EpiRelEntropy{T}(5),
            Cones.EpiRelEntropy{T}(5, use_dual = true),
            Cones.PosSemidefTri{T, T}(6),
            Cones.HypoPerLog{T}(4, use_dual = true),
            # a cone with an explicit Hessian
            Cones.LinMatrixIneq{T, T}([Matrix{T}(I, 2, 2), T[1 0; 0 -1], T[0 1; 1 0]]),
        ]
        q = sum(Cones.dimension, cones)
        for (n, p) in (
            (0, 0),
            (5, 0),
            (5, 2),
            (5, 5),
            (div(q, 2), 0),
            (div(q, 2) + 1, 0),
            (div(q, 2) + 1, 3),
            (q - 1, 0),
            (q, 0),
            (q, 4),
            (q + 2, 4),
            (q + 4, 4),
        )
            M = T[
                3 * (i == j) + cospi(T(i * j) / 7 + T(i) / 5) for i in 1:(p + q), j in 1:n
            ]
            for use_dual_form in (nothing, false, true)
                (A, G) = (M[1:p, :], M[(p + 1):end, :])
                test_direction(A, G, cones, use_dual_form)
            end
        end
        # a single nonzero that is small in its column is not a pivot
        C = T[eps(T) 0; 1 1; 1 2; 3 1]
        N = Solvers.NullSpace(C).N
        @test norm(C' * N) <= 100 * eps(T)
        @test N' * N ≈ I

        # no cones
        for n in (0, 2), use_dual_form in (false, true)
            A = T[3 1; 1 2][1:n, 1:n]
            test_direction(A, zeros(T, 0, n), Cone{T}[], use_dual_form)
        end

        # z is rounded to 1, for which the equation of the cone gives s = 0 instead of -1
        point = T(2)^(div(precision(T), 2) + 1)
        model = Hypatia.Models.Model{T}(
            [1 / abs2(point)],
            zeros(T, 0, 1),
            T[],
            T[-1;;],
            T[0],
            Cone{T}[Cones.Nonnegative{T}(1)],
        )
        syssolver = Solvers.QRCholDenseSystemSolver{T}(; use_dual_form = true)
        options = (; default_options..., syssolver, rescale = false, iter_limit = 0)
        solver = Solvers.Solver{T}(; options...)
        Solvers.load(solver, model)
        Solvers.solve(solver)
        cone = only(solver.model.cones)
        Cones.load_point(cone, [point])
        Cones.reset_data(cone)
        @test Cones.is_feas(cone)
        Cones.grad(cone)
        (solver.mu, solver.point.tau[]) = (1, 1)
        @test Solvers.update_lhs(syssolver, solver)
        rhs = Solvers.Point(solver.model)
        rhs.vec .= T[-1, 0, 1, 1, 0]
        dir = solver.stepper.dir
        Solvers.solve_system(syssolver, solver, dir, rhs)
        @test dir.s ≈ [-1]
        @test Solvers.apply_lhs(solver.stepper, solver).vec ≈ rhs.vec

        # well-conditioned, but the factors from an LU factorization with row pivoting are not
        n = 60
        G = T[i == j ? 1 : (i > j ? -T(1) / 2 : 0) for i in 1:(n + 1), j in 1:n]
        A = zeros(T, 0, n)
        test_direction(A, G, Cone{T}[Cones.Nonnegative{T}(n + 1)], nothing)
        # one row that is the adjoint of a vector
        cones = Cone{T}[Cones.Nonnegative{T}(5)]
        for use_dual in (false, true)
            test_direction(
                ones(T, 5)',
                Matrix{T}(I, 5, 5),
                cones,
                use_dual;
                rescale = false,
            )
        end
    end

    @testset "multipliers with a residual in chosen rows, $T" for T in all_reals
        # rows 1 and 2 have no residual, and row 5 has only one nonzero
        C = T[1 2 0; 0 1 3; 2 1 1; 1 1 2; 0 4 0; 1 0 1; 3 1 0]
        g = T[1, -2, 3, 1, 2, -1, 4]
        (C1, C2) = (C[1:2, :], C[3:7, :])
        space = Solvers.NullSpace(C, 3:7)
        l = Solvers.multiplier!(zeros(T, 3), space, g)
        @test C1 * l ≈ g[1:2]
        # the optimality conditions of least squares in the other rows
        kkt = [C2'*C2 C1'; C1 zeros(T, 2, 2)] \ [C2' * g[3:7]; g[1:2]]
        @test l ≈ kkt[1:3]
        w = Solvers.particular!(zeros(T, 7), space, T[1, 2, 3])
        @test C' * w ≈ T[1, 2, 3]
        @test norm(C' * space.N) < 100 * eps(T)

        # orthonormal in these rows even if the others are so close to dependent that rounding the
        # products N[3:7, :]' * N[3:7, :] loses their independence
        C1 = T[1 1 1 1 0; 1 1 1 1 sqrt(eps(T))/8]
        N2 = Solvers.NullSpace([C1; Matrix{T}(I, 5, 5)], 3:7).N[3:7, :]
        @test N2' * N2 ≈ I atol = 1000 * sqrt(eps(T))
    end

    @testset "choice of the system solver, $T" for T in all_reals
        # minimize the sum of x subject to x ≥ 1, and with one constraint on the sum
        n = 100
        G = sparse(-one(T) * I, n, n)
        cones = Cone{T}[Cones.Nonnegative{T}(n)]
        function used_syssolver(A, G; options...)
            model = Hypatia.Models.Model{T}(
                ones(T, n),
                A,
                sum(A, dims = 2)[:],
                G,
                -ones(T, n),
                cones,
            )
            solver = Solvers.Solver{T}(; default_options..., options...)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.Optimal
            @test Solvers.get_primal_obj(solver) ≈ n rtol = sqrt(sqrt(eps(T)))
            return solver.used_syssolver
        end
        has_sparse = (T == Float64 && Hypatia.USE_GPL_LIBS)
        S = (
            if has_sparse
                Solvers.SymIndefSparseSystemSolver
            else
                Solvers.QRCholDenseSystemSolver
            end
        )
        for A in (spzeros(T, 0, n), sparse(ones(T, 1, n)))
            @test used_syssolver(A, G) isa S{T}
            # the type of the data does not matter
            G16 = SparseMatrixCSC{T, Int16}(G)
            for G2 in (Matrix(G), G16, Symmetric(G), G'), A2 in (Matrix(A), A)
                @test used_syssolver(A2, G2) isa S{T}
                @test used_syssolver(A2, G2; rescale = false) isa S{T}
            end
            syssolver = Solvers.QRCholDenseSystemSolver{T}()
            @test used_syssolver(A, G; syssolver) === syssolver
        end
        # the inverse Hessian is dense only in the first column and row
        cones = Cone{T}[Cones.EpiRelEntropy{T}(n + 1)]
        G = sparse(2:(n + 1), 1:n, -one(T), n + 1, n)
        model = Hypatia.Models.Model{T}(
            ones(T, n),
            zeros(T, 0, n),
            T[],
            G,
            ones(T, n + 1),
            cones,
        )
        @test Solvers.choose_syssolver(model) isa S{T}
        # a dense constraint matrix
        cones = Cone{T}[Cones.Nonnegative{T}(n)]
        G = T[-(i == j) - cos(i * j) / 2n for i in 1:n, j in 1:n]
        @test Solvers.choose_syssolver(
            Hypatia.Models.Model{T}(ones(T, n), zeros(T, 0, n), T[], G, -ones(T, n), cones),
        ) isa Solvers.QRCholDenseSystemSolver{T}
    end

    if Hypatia.USE_GPL_LIBS
        @testset "operations of a sparse factorization" begin
            cache = Hypatia.SparseSymCache{Float64}()
            (n, k) = (20, 5)
            @test Hypatia.fact_ops(cache, sparse(tril(ones(n, n)))) == sum(abs2, 1:n)
            # no fill if the dense column is eliminated last
            arrow = sparse([1:n; fill(k, n)], [1:n; 1:n], 1.0)
            @test Hypatia.fact_ops(cache, sparse(tril(arrow + arrow'))) == 4 * (n - 1) + 1
        end

        @testset "lower bound of the operations of a sparse factorization" begin
            T = Float64
            # G = [-I; 0] with n columns, for a cone with a dense inverse Hessian and an orthant.
            # Either bound can be larger, and the last bound does not decide
            for (n, d, q, sparse_is_faster) in ((100, 2, 500, true), (100, 22, 100, false))
                G = sparse(1:n, 1:n, -one(T), q, n)
                cones = Cone{T}[Cones.EpiNormEucl{T}(d), Cones.Nonnegative{T}(q - d)]
                A = spzeros(T, 0, n)
                model = Hypatia.Models.Model{T}(ones(T, n), A, T[], G, ones(T, q), cones)
                cone_nz = d * (d + 1) / 2
                num_nz = 2n + cone_nz + (q - d)
                bounds = (num_nz^2 / (n + q), cone_nz^2 / d + (q - d))
                @test (bounds[1] > bounds[2]) == sparse_is_faster
                @test Solvers.min_factor_ops(model) ≈ maximum(bounds)
                block_solver = Solvers.SymIndefSparseSystemSolver{T}().block_solver
                Solvers.load(block_solver, Solvers.block_system(Solvers.SymIndef(), model))
                ops = Hypatia.fact_ops(block_solver.fact_cache, block_solver.lhs)
                @test ops >= maximum(bounds)
                syssolver = Solvers.choose_syssolver(model)
                @test (syssolver isa Solvers.SymIndefSparseSystemSolver{T}) ==
                      sparse_is_faster
            end
        end

        @testset "copy of a solver with a sparse factorization, $elim" for elim in (
            :Naive,
            :SymIndef,
        )
            # the factorization of a copy is not freed with the original
            T = Float64
            G = sparse(-one(T) * I, 3, 3)
            cones = Cone{T}[Cones.Nonnegative{T}(3)]
            model = Hypatia.Models.Model{T}(
                ones(T, 3),
                ones(T, 1, 3),
                T[6],
                G,
                zeros(T, 3),
                cones,
            )
            S = Solvers.BlockSystemSolver{T, getfield(Solvers, elim), Solvers.Sparse{T}}
            solver = Solvers.Solver{T}(; verbose = false, syssolver = S())
            Solvers.load(solver, model)
            Solvers.solve(solver)
            solver2 = deepcopy(solver)
            (cache, cache2) =
                map(s -> s.syssolver.block_solver.fact_cache, (solver, solver2))
            @test cache.analyzed && !cache2.analyzed
            @test Solvers.get_x(solver2) == Solvers.get_x(solver)
            Solvers.modify_c(solver2, T[1, 2, 3])
            Solvers.solve(solver2)
            @test Solvers.get_status(solver2) == Solvers.Optimal
            @test Solvers.get_primal_obj(solver2) ≈ 6 atol = 1e-6
        end
    end

    @testset "elimination with use_inv_hess = false" begin
        T = Float64
        dense(use_inv_hess) = Solvers.NaiveElimDenseSystemSolver{T}(; use_inv_hess)
        options = default_options
        syssolver = dense(false)
        @test !syssolver.elim.use_inv_hess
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
            @test fallback.elim.use_inv_hess
            @test_logs (:warn, r"NaiveElimSparseSystemSolver") begin
                Solvers.NaiveElimSparseSystemSolver{T}(Solvers.NaiveElim(false))
            end
        end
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
                # stepper options
                use_adjustment = false,
                use_curve_search = false,
                max_cent_steps = 8,
                pred_prox_bound = 0.0332,
                # searcher options
                min_prox = 0.0,
                prox_bound = 0.2844,
                use_max_prox = false,
                alpha_sched = [0.9999 * 0.7^i for i in 0:22],
            )
            options = (; default_options..., verbose = verbose, stepper = stepper)
            test_instance_solver(inst_name, T, options, "other")
        end
    end

    @testset "CombinedStepper tests" begin
        verbose = true
        println("\nstarting CombinedStepper tests (with printing)")
        shifts = [0, 2]
        for inst_name in inst_minimal, shift in shifts, T in diff_reals
            options = (;
                default_options...,
                verbose = verbose,
                stepper = Solvers.CombinedStepper{T}(shift_sched = shift),
            )
            test_instance_solver(inst_name, T, options, "shift=$shift")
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
