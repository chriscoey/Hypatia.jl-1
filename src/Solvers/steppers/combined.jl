#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
combined predict and center stepper
=#

mutable struct CombinedStepper{T <: Real} <: Stepper{T}
    prev_alpha::T
    rhs::Point{T}
    dir::Point{T}
    temp::Point{T}
    dir_cent::Point{T}
    dir_centadj::Point{T}
    dir_pred::Point{T}
    dir_predadj::Point{T}
    refinement::Refinement{T}

    searcher::StepSearcher{T}
    # the target of the path, which the residuals are proportional to
    path_mu::T

    CombinedStepper{T}() where {T <: Real} = new{T}()
end

function load(stepper::CombinedStepper{T}, solver::Solver{T}) where {T <: Real}
    model = solver.model

    stepper.prev_alpha = one(T)
    stepper.rhs = Point(model)
    stepper.dir = Point(model)
    stepper.temp = Point(model)
    stepper.dir_cent = Point(model, ztsk_only = true)
    stepper.dir_pred = Point(model, ztsk_only = true)
    stepper.dir_centadj = Point(model, ztsk_only = true)
    stepper.dir_predadj = Point(model, ztsk_only = true)
    stepper.refinement = Refinement{T}(length(stepper.rhs.vec), solver.max_ref_steps)

    stepper.searcher = StepSearcher{T}(model)
    return stepper
end

function step(stepper::CombinedStepper{T}, solver::Solver{T}) where {T <: Real}
    point = solver.point
    model = solver.model
    rhs = stepper.rhs
    dir = stepper.dir
    dir_cent = stepper.dir_cent
    dir_centadj = stepper.dir_centadj
    dir_pred = stepper.dir_pred
    dir_predadj = stepper.dir_predadj

    # update linear system solver factorization
    solver.time_upsys += @elapsed is_factorized = update_lhs(solver.syssolver, solver)
    if !is_factorized
        solver.verbose && println("linear system factorization failed")
        return false
    end

    # calculate centering direction and adjustment
    solver.time_uprhs += @elapsed update_rhs_cent(solver, rhs, stepper.searcher)
    solver.time_getdir += @elapsed has_dir = get_directions(stepper, solver)
    has_dir || return false
    copyto!(dir_cent.vec, dir.vec)
    solver.time_uprhs += @elapsed update_rhs_centadj(solver, rhs, dir)
    solver.time_getdir += @elapsed has_dir = get_directions(stepper, solver)
    has_dir || return false
    copyto!(dir_centadj.vec, dir.vec)

    # calculate affine/prediction direction and adjustment
    solver.time_uprhs += @elapsed update_rhs_pred(solver, rhs)
    solver.time_getdir += @elapsed has_dir = get_directions(stepper, solver)
    has_dir || return false
    copyto!(dir_pred.vec, dir.vec)
    solver.time_uprhs += @elapsed update_rhs_predadj(solver, rhs, dir)
    solver.time_getdir += @elapsed has_dir = get_directions(stepper, solver)
    has_dir || return false
    copyto!(dir_predadj.vec, dir.vec)

    # search along one curve, which tends to a centering step as the step length goes to zero
    stepper.path_mu = solver.mu
    solver.time_search += @elapsed alpha = search_alpha(point, model, stepper)
    if iszero(alpha)
        solver.verbose && println("no step length is acceptable")
        stepper.prev_alpha = alpha
        return false
    end

    # step
    update_stepper_points(alpha, point, stepper, false)
    stepper.prev_alpha = alpha
    solver.mu = (1 - alpha) * stepper.path_mu

    return true
end

expect_improvement(stepper::CombinedStepper) = true

function update_stepper_points(
    alpha::T,
    point::Point{T},
    stepper::CombinedStepper{T},
    ztsk_only::Bool,
) where {T <: Real}
    # part of the centering direction, 1 - alpha unless the step is shorter than one over the
    # number of cones; then it goes to zero, but more slowly than alpha, so that a short enough
    # step is acceptable
    cent = (1 - alpha) * min(one(T), sqrt(stepper.searcher.num_factors * alpha))
    if ztsk_only
        cand = stepper.temp.ztsk
        copyto!(cand, point.ztsk)
        (dir_cent, dir_centadj) = (stepper.dir_cent.ztsk, stepper.dir_centadj.ztsk)
        (dir_pred, dir_predadj) = (stepper.dir_pred.ztsk, stepper.dir_predadj.ztsk)
    else
        # views of the whole vectors have the same type as the ztsk views
        @views begin
            cand = point.vec[1:end]
            (dir_cent, dir_centadj) = (stepper.dir_cent.vec[1:end], stepper.dir_centadj.vec[1:end])
            (dir_pred, dir_predadj) = (stepper.dir_pred.vec[1:end], stepper.dir_predadj.vec[1:end])
        end
    end
    @. cand +=
        alpha * dir_pred + alpha^2 * dir_predadj + cent * dir_cent + cent^2 * dir_centadj
    return
end

# start with a slightly longer step than the last one
start_sched(stepper::CombinedStepper) = max(1, stepper.searcher.prev_sched - 2)

# point and target of the path to check
is_acceptable(model::Models.Model{T}, stepper::CombinedStepper{T}, alpha::T) where {T <: Real} =
    is_near_path(model, stepper, (1 - alpha) * stepper.path_mu)

function print_header_more(stepper::CombinedStepper, solver::Solver)
    @printf("%5s %9s", "step", "alpha")
end

function print_iteration_more(stepper::CombinedStepper, solver::Solver)
    step = "comb"
    @printf("%5s %9.2e", step, stepper.prev_alpha)
    return
end
