#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

"""
Interior point algorithms for conic models.
"""
module Solvers

using DocStringExtensions
using Printf
using LinearAlgebra
using SparseArrays
import LinearMaps
import IterativeSolvers
import Base.convert
import Hypatia.Cones
import Hypatia.Models
import Hypatia.SparseNonSymCache
import Hypatia.USE_GPL_LIBS
import Hypatia.SparseSymCache
import Hypatia.diag_min
import Hypatia.update_fact
import Hypatia.inv_prod
import Hypatia.free_memory
import Hypatia.int_type
import Hypatia.nonsymm_fact_copy!
import Hypatia.symm_fact_copy!
import Hypatia.posdef_fact_copy!
import Hypatia.outer_prod!
import Hypatia.HYPATIA_VERSION

const RealOrNothing = Union{Real, Nothing}

include("point.jl")

# solver termination status codes
@enum Status begin
    NotLoaded
    Loaded
    Modified
    SolveCalled
    PrimalInconsistent
    DualInconsistent
    Optimal
    PrimalInfeasible
    DualInfeasible
    PrimalIllPosed
    DualIllPosed
    NearOptimal
    NearPrimalInfeasible
    NearDualInfeasible
    NearPrimalIllPosed
    NearDualIllPosed
    SlowProgress
    IterationLimit
    TimeLimit
    NumericalFailure
    UnknownStatus
end

const inconsistent_statuses = (PrimalInconsistent, DualInconsistent)

# statuses for which the result is a certificate instead of a solution
const certificate_statuses = (
    inconsistent_statuses...,
    PrimalInfeasible,
    DualInfeasible,
    PrimalIllPosed,
    DualIllPosed,
    NearPrimalInfeasible,
    NearDualInfeasible,
    NearPrimalIllPosed,
    NearDualIllPosed,
)

convert(::Type{String}, status::Status) = string(status)

abstract type Stepper{T <: Real} end

abstract type SystemSolver{T <: Real} end

# scalars of an iterate, for the convergence tests and the log
@kwdef struct Measures{T <: Real}
    # of the point of the homogeneous embedding
    mu::T
    primal_obj_t::T # objectives without the offset
    dual_obj_t::T
    x_norm_res_t::T # residuals as a certificate, without c, b and h
    y_norm_res_t::T
    z_norm_res_t::T
    norm_res_t::T # largest entry of the residual of the embedding

    # of the solution, which is the point divided by tau
    primal_obj::T
    dual_obj::T
    gap::T
    x_feas::T # residuals relative to the magnitudes of c, b and h
    y_feas::T
    z_feas::T
end

"""
$(TYPEDEF)

Hypatia's interior point solver type.

# Options

The options are keyword arguments of the constructor `Solver{T}(; options...)`.
Except for `default_tol_power` and `default_tol_relax`, each option is also a
field of the solver that can be changed after construction; load the model again
after changing an option that affects the setup, such as `syssolver`. With JuMP
or MathOptInterface, options are passed to `Hypatia.Optimizer` as keyword
arguments or, except for these two, set as raw optimizer attributes, and no reload is
needed.

  - `verbose::Bool = true`: print the iteration log and status messages.
  - `iter_limit::Int = 1000`: maximum number of iterations.
  - `time_limit::Real = Inf`: time limit in seconds.
  - `tol_rel_opt`: relative optimality gap tolerance; default `eps(T)^p`.
  - `tol_abs_opt`: absolute optimality gap tolerance; default `eps(T)^(1.5 p)`.
  - `tol_feas`: primal and dual feasibility tolerance; default `eps(T)^p`.
  - `tol_infeas`: tolerance for detecting primal or dual infeasibility, on the residual
    of the certificate relative to its objective value; default `eps(T)^p`. The
    residual relative to the largest entry of the certificate must also be at most
    `tol_feas`.
  - `tol_illposed`: tolerance for detecting that the primal or dual problem has no interior
    point, on the residual and the objective value of the certificate, both relative to its
    largest entry; default `eps(T)^(1.5 p)`. The solve stops with this status only if
    `tau` and `kappa` are as small relative to the iterate.
  - `default_tol_power`: the power `p` in the default tolerances above; default
    `0.5` if `T` is `Float32` or `Float64`, and `0.4` otherwise.
  - `default_tol_relax`: if given, a factor multiplying the default tolerances
    that depend on `p`.
  - `tol_slow::Real = 1e-3`: a step is slow if it reduces the residual of the homogeneous embedding
    by less than this fraction, which is the length of the step. Three consecutive slow
    steps stop the solve.
  - `near_factor`: factor, at least 1, by which the tolerances for optimality,
    infeasibility and ill-posedness are multiplied to check for near convergence (statuses
    such as `NearOptimal`) when the solve stops early because of slow progress, a limit, or
    a numerical failure; default `eps(T)^(-p / 2)`, for which the default `tol_feas` is
    relaxed to its square root.
  - `preprocess::Bool = true`: remove dependent primal and dual equality
    constraints and detect inconsistent ones before solving, if `A` and `G` are
    matrices.
  - `rescale::Bool = true`: rescale the rows and columns of the model data. A solve
    after modifying `c`, `b` or `h` can keep the scaling of the loaded model, so to
    change them by many orders of magnitude, load the changed model instead.
  - `init_tol_qr::Real = 1000 * eps(T)`: tolerance for estimating the ranks of
    the QR factorizations used in preprocessing.
  - `tol_inconsistent::Real = init_tol_qr`: tolerance for detecting inconsistent
    equality constraints, on the residual of each dependent one relative to the
    magnitude of its entry of `b` or `c` if that exceeds 1.
  - `stepper::Stepper{T} = CombinedStepper{T}()`: stepping procedure, either
    `CombinedStepper` or `PredOrCentStepper`.
  - `syssolver::SystemSolver{T} = QRCholDenseSystemSolver{T}()`: linear system
    solver for the search directions; the `QRChol` system solvers require
    `preprocess`.
"""
mutable struct Solver{T <: Real}
    # options (all fields before `status`), set by the constructor keyword arguments
    verbose::Bool
    iter_limit::Int
    time_limit::Float64
    tol_rel_opt::T
    tol_abs_opt::T
    tol_feas::T
    tol_infeas::T
    tol_illposed::T
    tol_slow::T
    near_factor::T
    preprocess::Bool
    rescale::Bool
    init_tol_qr::T
    tol_inconsistent::T
    stepper::Stepper{T}
    syssolver::SystemSolver{T}

    # current status of the solver object and info
    status::Status
    solve_time::Float64
    num_iters::Int

    # helpful performance metrics for major subprocedures
    time_rescale::Float64 # rescale affine data
    time_initx::Float64 # preprocess dual equalities
    time_inity::Float64 # preprocess primal equalities
    time_loadsys::Float64 # initialize/load system solver
    time_upsys::Float64 # update LHS and factorization etc for directions solving
    time_upfact::Float64 # update inner factorization for directions solving only
    time_uprhs::Float64 # update RHSs for directions
    time_getdir::Float64 # solve for directions
    time_search::Float64 # searches for alpha parameters

    # loaded model, read during setup, which shares its cones with `model`
    orig_model::Models.Model{T}

    # model to solve, after rescaling and preprocessing, and its preprocessing data
    model::Models.Model{T}
    reuse_setup::Bool # setup is still valid after modifying b, c, or h
    x_keep_idxs::AbstractVector{Int} # independent dual equalities
    y_keep_idxs::AbstractVector{Int} # independent primal equalities
    Ap_fact::Union{Nothing, Factorization{T}} # QR of A', if needed
    AG_fact::Union{Nothing, Factorization{T}} # QR of [A; G], if needed
    GQ::Union{Nothing, Matrix{T}} # G times the Q factor of A', if needed

    # current iterate
    point::Point{T}
    mu::T
    measures::Union{Nothing, Measures{T}} # nothing if the solve stopped in the setup

    # result (solution) point of the model before rescaling and preprocessing
    result::Point{T}
    has_result::Bool # last solve finished with a solution or certificate in result
    primal_obj::T
    dual_obj::T

    # residuals of the linear equations of the homogeneous embedding
    x_residual::Vector{T}
    y_residual::Vector{T}
    z_residual::Vector{T}
    tau_residual::T

    # direction solving helpers
    res_norm_cutoff::T # desired worst-case residual norm (inf) on direction
    max_ref_steps::Int # maximum number of steps in each cycle of iterative refinement
    worst_dir_res::T # largest residual norm (inf) on the directions of the last step

    # data scaling
    used_rescaling::Bool
    b_scale::Vector{T}
    c_scale::Vector{T}
    h_scale::Vector{T}
    tau_scale::T

    function Solver{T}(;
        verbose::Bool = true,
        iter_limit::Int = 1000,
        time_limit::Real = Inf,
        tol_rel_opt::RealOrNothing = nothing,
        tol_abs_opt::RealOrNothing = nothing,
        tol_feas::RealOrNothing = nothing,
        tol_infeas::RealOrNothing = nothing,
        tol_illposed::RealOrNothing = nothing,
        default_tol_power::RealOrNothing = nothing,
        default_tol_relax::RealOrNothing = nothing,
        tol_slow::Real = 1e-3,
        near_factor::RealOrNothing = nothing,
        preprocess::Bool = true,
        rescale::Bool = true,
        init_tol_qr::Real = 1000 * eps(T),
        tol_inconsistent::Real = init_tol_qr,
        stepper::Stepper{T} = CombinedStepper{T}(),
        syssolver::SystemSolver{T} = QRCholDenseSystemSolver{T}(),
    ) where {T <: Real}
        if isnothing(default_tol_power)
            default_tol_power = (T <: LinearAlgebra.BlasReal ? 0.5 : 0.4)
        end
        default_tol_power = T(default_tol_power)
        default_tol_loose = eps(T)^default_tol_power
        default_tol_tight = eps(T)^(T(1.5) * default_tol_power)
        if !isnothing(default_tol_relax)
            default_tol_loose *= T(default_tol_relax)
            default_tol_tight *= T(default_tol_relax)
        end
        if isnothing(tol_rel_opt)
            tol_rel_opt = default_tol_loose
        end
        if isnothing(tol_abs_opt)
            tol_abs_opt = default_tol_tight
        end
        if isnothing(tol_feas)
            tol_feas = default_tol_loose
        end
        if isnothing(tol_infeas)
            tol_infeas = default_tol_loose
        end
        if isnothing(tol_illposed)
            tol_illposed = default_tol_tight
        end
        if isnothing(near_factor)
            near_factor = eps(T)^(-default_tol_power / 2)
        end
        solver = new{T}()

        solver.verbose = verbose
        solver.iter_limit = iter_limit
        solver.time_limit = time_limit
        solver.tol_rel_opt = tol_rel_opt
        solver.tol_abs_opt = tol_abs_opt
        solver.tol_feas = tol_feas
        solver.tol_infeas = tol_infeas
        solver.tol_illposed = tol_illposed
        solver.tol_slow = tol_slow
        solver.near_factor = near_factor
        solver.preprocess = preprocess
        solver.rescale = rescale
        solver.init_tol_qr = init_tol_qr
        solver.tol_inconsistent = tol_inconsistent
        solver.stepper = stepper
        solver.syssolver = syssolver
        solver.status = NotLoaded
        solver.has_result = false
        check_options(solver)

        return solver
    end
end

# check that the options are consistent; they can be changed after construction
function check_options(solver::Solver{T}) where {T <: Real}
    if solver.syssolver isa QRCholSystemSolver{T} && !solver.preprocess
        throw(
            ArgumentError(
                "the default `syssolver` and the other `QRChol` system solvers require " *
                "`preprocess = true`; otherwise use another `syssolver`, such as " *
                "`Hypatia.Solvers.SymIndefDenseSystemSolver{$T}()`",
            ),
        )
    end
    if !(solver.near_factor >= 1)
        throw(
            ArgumentError("`near_factor` is $(solver.near_factor) but must be at least 1"),
        )
    end
    for name in (
        :tol_rel_opt,
        :tol_abs_opt,
        :tol_feas,
        :tol_infeas,
        :tol_illposed,
        :tol_slow,
        :init_tol_qr,
        :tol_inconsistent,
    )
        tol = getfield(solver, name)
        tol >= 0 || throw(ArgumentError("`$name` is $tol but must be nonnegative"))
    end
    return
end

# names of the options of `Solver`, which are its fields before `status`
const option_names = fieldnames(Solver)[1:(findfirst(==(:status), fieldnames(Solver)) - 1)]

function load(solver::Solver{T}, model::Models.Model{T}) where {T <: Real}
    # copy the data that can be modified, so that modifying it only changes the solver
    solver.orig_model = Models.Model{T}(
        copy(model.c),
        model.A,
        copy(model.b),
        model.G,
        copy(model.h),
        model.cones,
        obj_offset = model.obj_offset,
    )
    solver.reuse_setup = false
    solver.status = Loaded
    return
end

function modify_obj_offset(solver::Solver{T}, offset_new::T) where {T <: Real}
    solver.orig_model.obj_offset = offset_new
    solver.status = Modified
    return
end

function modify_c(solver::Solver{T}, c_new::AbstractVector{T}) where {T <: Real}
    @assert length(c_new) == solver.orig_model.n
    copyto!(solver.orig_model.c, c_new)
    solver.status = Modified
    return
end

function modify_c(
    solver::Solver{T},
    idxs::AbstractVector{Int},
    c_new::Vector{T},
) where {T <: Real}
    @assert length(c_new) == length(idxs) <= solver.orig_model.n
    solver.orig_model.c[idxs] .= c_new
    solver.status = Modified
    return
end

function modify_b(solver::Solver{T}, b_new::AbstractVector{T}) where {T <: Real}
    @assert length(b_new) == solver.orig_model.p
    copyto!(solver.orig_model.b, b_new)
    solver.status = Modified
    return
end

function modify_b(
    solver::Solver{T},
    idxs::AbstractVector{Int},
    b_new::Vector{T},
) where {T <: Real}
    @assert length(b_new) == length(idxs) <= solver.orig_model.p
    solver.orig_model.b[idxs] .= b_new
    solver.status = Modified
    return
end

function modify_h(solver::Solver{T}, h_new::AbstractVector{T}) where {T <: Real}
    @assert length(h_new) == solver.orig_model.q
    copyto!(solver.orig_model.h, h_new)
    solver.status = Modified
    return
end

function modify_h(
    solver::Solver{T},
    idxs::AbstractVector{Int},
    h_new::Vector{T},
) where {T <: Real}
    @assert length(h_new) == length(idxs) <= solver.orig_model.q
    solver.orig_model.h[idxs] .= h_new
    solver.status = Modified
    return
end

function solve(solver::Solver{T}) where {T <: Real}
    init_status = solver.status
    if !in(init_status, (Loaded, Modified))
        @warn("solve called when solver status is $init_status")
        return
    end
    check_options(solver)
    reuse_setup = (init_status == Modified && solver.reuse_setup)

    setup_solver(solver)
    if reuse_setup
        setup_modified(solver)
    else
        setup_loaded(solver)
    end

    if solver.status in inconsistent_statuses
        # the equalities seem inconsistent, and the point is the certificate, with tau = 0
        calc_mu(solver)
        calc_measures(solver, feas_scales(solver))
        isnothing(convergence_status(solver)) && (solver.status = NumericalFailure)
    else
        initialize_point(solver)
        setup_stepping(solver)
        solver.verbose && print_header(solver.stepper, solver)
        solver.status = run_iterations(solver)
    end

    stop_status = solver.status
    if stop_status in (SlowProgress, IterationLimit, TimeLimit, NumericalFailure)
        solver.status = @something(
            convergence_status(solver, near = true),
            illposed_status(solver),
            illposed_status(solver, near = true),
            stop_status,
        )
    end
    postprocess(solver)

    solver.solve_time = time() - solver.solve_time
    if solver.verbose
        reason = (stop_status == solver.status ? "" : " (stopped by $stop_status)")
        println(
            "\nstatus is $(solver.status) after $(solver.num_iters) iterations and " *
            "$(trunc(solver.solve_time, digits=3)) seconds$reason\n",
        )
    end

    free_memory(solver.syssolver)
    flush(stdout)
    return
end

function setup_loaded(solver::Solver{T}) where {T <: Real}
    solver.reuse_setup = false # until the setup finishes

    # copy original model to solver.model, which may be modified
    orig_model = solver.orig_model
    model =
        solver.model = Models.Model{T}(
            orig_model.c,
            orig_model.A,
            orig_model.b,
            orig_model.G,
            orig_model.h,
            orig_model.cones,
            obj_offset = orig_model.obj_offset,
        )
    solver.result = Point(model)
    # only this system solver can use linear operators, which are not rescaled or preprocessed
    use_operators = solver.syssolver isa SymIndefIndirectSystemSolver{T}
    Models.convert_operators!(model, !use_operators)
    solver.tau_scale = one(T)
    solver.time_rescale = @elapsed solver.used_rescaling = rescale_data(solver)
    Models.convert_matrices!(model)

    # do not keep data from an earlier setup
    solver.Ap_fact = solver.AG_fact = solver.GQ = nothing
    solver.x_keep_idxs = 1:model.n
    solver.y_keep_idxs = 1:model.p
    solver.preprocess && preprocess_equalities(solver)
    solver.status == SolveCalled || return
    setup_point(solver)

    solver.time_loadsys = @elapsed load(solver.syssolver, solver)

    # setup_modified only updates these system solvers, which just need set_point_sub_rhs
    # TODO support the others
    can_update = solver.syssolver isa Union{QRCholSystemSolver{T}, SymIndefSystemSolver{T}}
    # nor does it check removed equalities again, whose consistency depends on b or c
    (n, p) = (length(solver.result.x), length(solver.result.y))
    kept_all = (length(solver.x_keep_idxs) == n && length(solver.y_keep_idxs) == p)
    solver.reuse_setup = can_update && kept_all
    return
end

function setup_modified(solver::Solver{T}) where {T <: Real}
    orig_model = solver.orig_model
    model = solver.model

    model.obj_offset = orig_model.obj_offset
    model.c = copy(orig_model.c)
    model.b = copy(orig_model.b)
    model.h = copy(orig_model.h)
    if solver.used_rescaling
        # rescale using scalings computed during first load
        @. model.c *= solver.tau_scale / solver.c_scale
        @. model.b *= solver.tau_scale / solver.b_scale
        @. model.h *= solver.tau_scale / solver.h_scale
    end

    model.c = model.c[solver.x_keep_idxs]
    model.b = model.b[solver.y_keep_idxs]
    setup_point(solver)

    set_point_sub_rhs(solver.syssolver, solver.model)
    return
end

# start from zero x and y and the central points of the cones
function setup_point(solver::Solver{T}) where {T <: Real}
    (init_z, init_s) = initialize_cone_point(solver.model)
    point = new_point(solver)
    point.z .= init_z
    point.s .= init_s
    return
end

# zero point of the preprocessed model, with vectors for its residuals
function new_point(solver::Solver)
    model = solver.model
    solver.x_residual = zero(model.c)
    solver.y_residual = zero(model.b)
    solver.z_residual = zero(model.h)
    return solver.point = Point(model)
end

function initialize_point(solver::Solver{T}) where {T <: Real}
    point = solver.point
    point.tau[] = 1
    point.kap[] = 1

    calc_mu(solver)
    if isnan(solver.mu) || abs(one(T) - solver.mu) > sqrt(eps(T))
        @warn(
            "initial mu is $(solver.mu) but should be 1 (this could " *
            "indicate a problem with cone barrier oracles)"
        )
    end

    model = solver.model
    Cones.load_point.(model.cones, point.primal_views)
    Cones.load_dual_point.(model.cones, point.dual_views)
    return
end

function setup_stepping(solver::Solver{T}) where {T <: Real}
    solver.worst_dir_res = 0
    solver.max_ref_steps = 5
    load(solver.stepper, solver)
    return
end

function setup_solver(solver::Solver{T}) where {T <: Real}
    solver.status = SolveCalled
    solver.has_result = false
    solver.num_iters = 0
    solver.solve_time = time()

    solver.time_rescale = 0
    solver.time_initx = 0
    solver.time_inity = 0
    solver.time_loadsys = 0
    solver.time_upsys = 0
    solver.time_upfact = 0
    solver.time_uprhs = 0
    solver.time_getdir = 0
    solver.time_search = 0

    solver.res_norm_cutoff = 0

    solver.measures = nothing
    solver.primal_obj = NaN
    solver.dual_obj = NaN
    return
end

# step until the iterate converges, a limit is reached, progress is slow or a step fails, and
# return the status
function run_iterations(solver::Solver{T}) where {T <: Real}
    (; model, stepper, point) = solver
    scales = feas_scales(solver)
    num_slow = 0 # consecutive slow iterations

    while true
        curr = calc_measures(solver, scales)
        solver.verbose && print_iteration(stepper, solver)

        status = convergence_status(solver)
        # if tau and kappa vanish, the iterates tend neither to a solution nor to a certificate of
        # infeasibility, but to a certificate that one of the problems is ill-posed
        if isnothing(status) &&
           max(point.tau[], point.kap[]) <= solver.tol_illposed * norm(point.vec, Inf)
            status = illposed_status(solver)
        end
        isnothing(status) || return status
        solver.num_iters == solver.iter_limit && return IterationLimit
        time() - solver.solve_time >= solver.time_limit && return TimeLimit

        if expect_improvement(stepper)
            # a step of length alpha reduces the residual and the target by the factor 1 - alpha
            num_slow = (stepper.prev_alpha < solver.tol_slow ? num_slow + 1 : 0)
            num_slow == 3 && return SlowProgress
        end

        # the direction is added to the point, so undo the division of the residuals by tau
        solver.res_norm_cutoff = T(1e-4) * curr.norm_res_t
        solver.worst_dir_res = 0

        step(stepper, solver) || return NumericalFailure
        solver.stepper isa CombinedStepper || calc_mu(solver)

        if min(point.tau[], point.kap[], solver.mu) <= 0
            solver.verbose && println("tau, kappa, or mu is nonpositive")
            return NumericalFailure
        end

        flush(stdout)
        solver.num_iters += 1
    end
end

function calc_mu(solver::Solver{T}) where {T <: Real}
    point = solver.point
    solver.mu = (dot(point.z, point.s) + point.tau[] * point.kap[]) / (solver.model.nu + 1)
    return solver.mu
end

# the residuals of a solution are relative to 1 plus the magnitudes of c, b and h, where 1 is in
# the units of the data before or after scaling by `tau_scale`, whichever is stricter
function feas_scales(solver::Solver)
    (; c, b, h) = solver.model
    unit = min(1, solver.tau_scale)
    return map(v -> inv(unit + norm(v, Inf)), (c, b, h))
end

# update the residuals and measures of the current iterate
function calc_measures(solver::Solver{T}, scales::NTuple{3, T}) where {T <: Real}
    (; model, point, x_residual, y_residual, z_residual) = solver
    (x_scale, y_scale, z_scale) = scales
    tau = point.tau[]

    # x_residual = -A'*y - G'*z - c*tau
    mul!(x_residual, model.G', point.z)
    mul!(x_residual, model.A', point.y, true, true)
    x_norm_res_t = norm(x_residual, Inf)
    @. x_residual += model.c * tau
    x_norm_res = norm(x_residual, Inf) / tau
    @. x_residual *= -1

    # y_residual = A*x - b*tau
    mul!(y_residual, model.A, point.x)
    y_norm_res_t = norm(y_residual, Inf)
    @. y_residual -= model.b * tau
    y_norm_res = norm(y_residual, Inf) / tau

    # z_residual = s + G*x - h*tau
    mul!(z_residual, model.G, point.x)
    @. z_residual += point.s
    z_norm_res_t = norm(z_residual, Inf)
    @. z_residual -= model.h * tau
    z_norm_res = norm(z_residual, Inf) / tau

    # tau_residual = c'*x + b'*y + h'*z + kap
    primal_obj_t = dot(model.c, point.x)
    dual_obj_t = -dot(model.b, point.y) - dot(model.h, point.z)
    solver.tau_residual = primal_obj_t - dual_obj_t + point.kap[]

    # the measures are for the scaled data, but the objective values are for the user's
    obj_scale = abs2(solver.tau_scale)
    measures = Measures{T}(;
        solver.mu,
        primal_obj_t,
        dual_obj_t,
        x_norm_res_t,
        y_norm_res_t,
        z_norm_res_t,
        primal_obj = primal_obj_t / tau / obj_scale + model.obj_offset,
        dual_obj = dual_obj_t / tau / obj_scale + model.obj_offset,
        gap = dot(point.z, point.s) / tau / tau,
        norm_res_t = max(tau * max(x_norm_res, y_norm_res, z_norm_res), abs(solver.tau_residual)),
        x_feas = x_norm_res * x_scale,
        y_feas = y_norm_res * y_scale,
        z_feas = z_norm_res * z_scale,
    )
    solver.measures = measures
    return measures
end

# status if the current iterate is an optimal solution or a certificate of infeasibility,
# with relaxed tolerances if near, or nothing if it is neither
function convergence_status(solver::Solver{T}; near::Bool = false) where {T <: Real}
    near_factor = (near ? solver.near_factor : one(T))
    (; point, measures) = solver
    m = measures
    (; primal_obj_t, dual_obj_t) = m
    isfinite(primal_obj_t - dual_obj_t) || return nothing
    tau = point.tau[]

    # check optimality
    if max(m.x_feas, m.y_feas, m.z_feas) <= near_factor * solver.tol_feas
        unit = min(1, abs2(solver.tau_scale)) # see feas_scales
        is_abs_opt = (m.gap <= near_factor * solver.tol_abs_opt * unit)
        worst_gap = min(m.gap * tau, abs(primal_obj_t - dual_obj_t))
        max_tau_obj = max(unit * tau, min(abs(primal_obj_t), abs(dual_obj_t)))
        is_rel_opt = (worst_gap <= near_factor * solver.tol_rel_opt * max_tau_obj)
        if is_abs_opt || is_rel_opt
            return (near ? NearOptimal : Optimal)
        end
    end

    # check primal infeasibility: A'y + G'z = 0 and b'y + h'z < 0, where the residual is also
    # small relative to y and z, since the objective can be large only because b or h is
    tol = near_factor * solver.tol_infeas
    tol_res = near_factor * solver.tol_feas
    max_res = min(tol * dual_obj_t, tol_res * max(norm(point.y, Inf), norm(point.z, Inf)))
    (; b, c, h) = solver.model
    is_positive = dual_obj_t > dot_error((b, point.y), (h, point.z))
    if is_positive && m.x_norm_res_t <= max_res
        return (near ? NearPrimalInfeasible : PrimalInfeasible)
    end

    # check dual infeasibility: A x = 0, G x + s = 0 and c'x < 0
    max_res =
        min(tol * -primal_obj_t, tol_res * norm(point.x, Inf))
    is_negative = -primal_obj_t > dot_error((c, point.x))
    if is_negative && max(m.y_norm_res_t, m.z_norm_res_t) <= max_res
        return (near ? NearDualInfeasible : DualInfeasible)
    end

    return nothing
end

# bound on the rounding error of a sum of dot products
function dot_error(pairs::Tuple{AbstractVector{T}, AbstractVector{T}}...) where {T <: Real}
    num = sum(length(v) for (v, _) in pairs)
    return num * eps(T) * sum(sum(abs(v * w) for (v, w) in zip(vs...); init = zero(T)) for vs in pairs)
end

# status if the current iterate is a certificate that the primal or dual problem is ill-posed,
# with a relaxed tolerance if near, or nothing if it is not. If A'y + G'z = 0, b'y + h'z = 0 and
# z is nonzero, then s'z = 0 for all feasible s, so none is in the interior of the cone; if z = 0,
# the primal equalities are dependent. In both cases, a tiny change of b and h can make the model
# infeasible. The same holds for x and s and the dual. The comparisons are strict to exclude zero
# vectors
function illposed_status(solver::Solver{T}; near::Bool = false) where {T <: Real}
    tol = (near ? solver.near_factor : one(T)) * solver.tol_illposed
    (; point, measures) = solver
    m = measures

    yz_norm = max(norm(point.y, Inf), norm(point.z, Inf))
    if max(m.x_norm_res_t, abs(m.dual_obj_t)) < tol * yz_norm
        return (near ? NearPrimalIllPosed : PrimalIllPosed)
    end

    # relative to x only, since s has no data
    if max(m.y_norm_res_t, m.z_norm_res_t, abs(m.primal_obj_t)) < tol * norm(point.x, Inf)
        return (near ? NearDualIllPosed : DualIllPosed)
    end

    return nothing
end

function initialize_cone_point(model::Models.Model{T}) where {T <: Real}
    init_z = zeros(T, model.q)
    init_s = zeros(T, model.q)

    for (k, (cone, idxs)) in enumerate(zip(model.cones, model.cone_idxs))
        Cones.setup_data!(cone)
        primal_k = view(Cones.use_dual_barrier(cone) ? init_z : init_s, idxs)
        dual_k = view(Cones.use_dual_barrier(cone) ? init_s : init_z, idxs)
        Cones.set_initial_point!(primal_k, cone)
        Cones.load_point(cone, primal_k)
        if !Cones.is_feas(cone)
            error(
                "initial point is not feasible for cone $k ($(nameof(typeof(cone)))); " *
                "its data may be ill-conditioned",
            )
        end
        g = Cones.grad(cone)
        @. dual_k = -g
        Cones.load_dual_point(cone, dual_k)
        @assert Cones.is_dual_feas(cone)
    end

    return (init_z, init_s)
end

get_model(solver::Solver) = solver.orig_model

get_status(solver::Solver) = solver.status
get_solve_time(solver::Solver) = solver.solve_time
get_num_iters(solver::Solver) = solver.num_iters

get_primal_obj(solver::Solver) = solver.primal_obj
get_dual_obj(solver::Solver) = solver.dual_obj

get_s(solver::Solver) = copy(solver.result.s)
get_z(solver::Solver) = copy(solver.result.z)
get_x(solver::Solver) = copy(solver.result.x)
get_y(solver::Solver) = copy(solver.result.y)

get_tau(solver::Solver) = solver.point.tau[]
get_kappa(solver::Solver) = solver.point.kap[]
get_mu(solver::Solver) = solver.mu

include("process.jl")

include("search.jl")

include("refinement.jl")

include("steppers/common.jl")

include("systemsolvers/common.jl")

# release memory used by sparse system solvers
free_memory(::SystemSolver) = nothing
function free_memory(
    syssolver::Union{
        NaiveSparseSystemSolver,
        NaiveElimSparseSystemSolver,
        SymIndefSparseSystemSolver,
    },
)
    return free_memory(syssolver.fact_cache)
end

function Base.show(io::IO, solver::Solver)
    print(io, typeof(solver), ": ", solver.status)
    if solver.status != NotLoaded
        print(io, "; ", Models.describe_size(solver.orig_model))
    end
    return
end

# verbose helpers
function print_header(stepper::Stepper, solver::Solver{T}) where {T}
    println()
    println("Hypatia v" * HYPATIA_VERSION)
    println()
    model = solver.model
    @printf "Floating-point type: %s." string(T)
    println()
    @printf "System solver: %s." nameof(typeof(solver.syssolver))
    println()
    orig_model = solver.orig_model
    println("Problem with ", Models.describe_size(orig_model), ":")
    lines = [
        "$(length(idxs))-dimensional $(Cones.pretty_name(cone)) cone" for
        (cone, idxs) in zip(orig_model.cones, orig_model.cone_idxs)
    ]
    counts = Dict{String, Int}()
    for line in lines
        counts[line] = get(counts, line, 0) + 1
    end
    for line in unique(lines)
        println(line, counts[line] == 1 ? "." : " ($(counts[line]) times).")
    end
    if (model.n, model.p) != (orig_model.n, orig_model.p)
        println(
            "Solving with $(Models.counted(model.n, "variable")) and " *
            "$(Models.counted(model.p, "equality constraint")) after preprocessing.",
        )
    end
    println()
    @printf("%5s %12s %12s |%9s ", "iter", "p_obj", "d_obj", "abs_gap")
    if iszero(solver.model.p)
        @printf("%9s %9s ", "x_feas", "z_feas")
    else
        @printf("%9s %9s %9s ", "x_feas", "y_feas", "z_feas")
    end
    @printf("|%9s %9s %9s |%8s %8s ", "tau", "kap", "mu", "dir_res", "prox")

    print_header_more(stepper, solver)
    println()
    flush(stdout)
    return
end
print_header_more(stepper::Stepper, solver::Solver) = nothing

function print_iteration(stepper::Stepper, solver::Solver)
    (point, m) = (solver.point, solver.measures)
    @printf("%5d %12.4e %12.4e |%9.2e ", solver.num_iters, m.primal_obj, m.dual_obj, m.gap)
    if iszero(solver.model.p)
        @printf("%9.2e %9.2e ", m.x_feas, m.z_feas)
    else
        @printf("%9.2e %9.2e %9.2e ", m.x_feas, m.y_feas, m.z_feas)
    end
    @printf("|%9.2e %9.2e %9.2e |", point.tau[], point.kap[], solver.mu)

    if !iszero(solver.num_iters)
        @printf("%8.1e %8.1e ", solver.worst_dir_res, stepper.searcher.prox)
        print_iteration_more(stepper, solver)
    end
    println()
    flush(stdout)
    return
end
print_iteration_more(stepper::Stepper, solver::Solver) = nothing

end
