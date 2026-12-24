#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
combined predict and center stepper
=#

mutable struct CombinedStepper{T <: Real} <: Stepper{T}
    shift_sched::Int
    searcher_options::Any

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
    cent_only::Bool
    unadj_only::Bool

    function CombinedStepper{T}(;
        shift_sched::Int = 0,
        searcher_options...,
    ) where {T <: Real}
        stepper = new{T}()
        stepper.shift_sched = shift_sched
        stepper.searcher_options = searcher_options
        return stepper
    end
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

    stepper.searcher = StepSearcher{T}(model; stepper.searcher_options...)
    stepper.unadj_only = stepper.cent_only = false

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
    solver.time_upsys += @elapsed update_lhs(solver.syssolver, solver)

    # calculate centering direction and adjustment
    solver.time_uprhs += @elapsed update_rhs_cent(solver, rhs)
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

    # search with combined directions and adjustments
    stepper.unadj_only = stepper.cent_only = false
    stepper.searcher.fallback = false
    searcher = stepper.searcher
    searcher.steps += 1
    searcher.mu_now = solver.mu
    is_safe = (searcher.d_now <= T(1) / 2)
    # the initial iterate is on the central path unless the study changes it
    (searcher.steps == 1 && bad_start[]) && (is_safe = false)
    if searcher.wide && is_safe
        searcher.safe = [copy(point.vec), copy(dir_pred.vec), copy(dir_cent.vec)]
    end
    solver.time_search += @elapsed alpha = search_alpha(point, model, stepper)
    if searcher.inject > 0 && searcher.steps % searcher.inject == 0
        alpha = zero(T)
    end

    if iszero(alpha) && searcher.guar
        # the short step from the current iterate, then from the stored one, where it is known to
        # be good; it says nothing about the length of the next step, so search from the top again
        stepper.unadj_only = true
        searcher.fallback = true
        searcher.log_alpha = zero(T)
        short_alpha = inv(10 * sqrt(searcher.nup1))
        if try_alpha(short_alpha, point, model, stepper)
            alpha = short_alpha
        elseif searcher.wide && !is_safe && !isempty(searcher.safe)
            searcher.restores += 1
            if searcher.once
                searcher.rule = :sum
                searcher.use_max_prox = false
                searcher.prox_bound = T(1) / 2
            end
            copyto!(point.vec, searcher.safe[1])
            copyto!(dir_pred.vec, searcher.safe[2])
            copyto!(dir_cent.vec, searcher.safe[3])
            try_alpha(short_alpha, point, model, stepper) && (alpha = short_alpha)
        end
        if iszero(alpha)
            stepper.prev_alpha = alpha
            return false
        end
    elseif iszero(alpha)
        # recover
        solver.verbose && println("trying combined without adjustment")
        stepper.unadj_only = true
        solver.time_search += @elapsed alpha = search_alpha(point, model, stepper)

        if iszero(alpha)
            solver.verbose && println("trying centering with adjustment")
            stepper.cent_only = true
            stepper.unadj_only = false
            solver.time_search += @elapsed alpha = search_alpha(point, model, stepper)

            if iszero(alpha)
                solver.verbose && println("trying centering without adjustment")
                stepper.unadj_only = true
                solver.time_search += @elapsed alpha = search_alpha(point, model, stepper)

                if iszero(alpha)
                    @warn("cannot step in centering direction")
                    stepper.prev_alpha = alpha
                    return false
                end
            end
        end
    end

    # step
    searcher = stepper.searcher
    res = max(norm(solver.x_residual, Inf), norm(solver.y_residual, Inf), norm(solver.z_residual, Inf))
    size_sz = maximum(norm(p) * norm(d) for (p, d) in zip(point.primal_views, point.dual_views))
    push!(
        searcher.log,
        (;
            alpha,
            mode = (stepper.cent_only ? "cent" : "comb") * (stepper.unadj_only ? "" : "-adj"),
            d_sum = searcher.d_sum,
            d_max = searcher.d_max,
            mu = solver.mu,
            mu_cand = searcher.mu_cand,
            tau = point.tau[],
            kap = point.kap[],
            res,
            floor = eps(T) * size_sz / solver.mu,
            trials = searcher.trials,
            exact_checks = searcher.exact_checks,
        ),
    )
    update_stepper_points(alpha, point, stepper, false)
    searcher.d_now = searcher.d_sum # only now, since the update uses the old distance
    stepper.prev_alpha = alpha
    isnothing(step_hook[]) || step_hook[](solver, stepper)

    return true
end

function cent_part(stepper::CombinedStepper{T}, alpha::T) where {T <: Real}
    searcher = stepper.searcher
    searcher.fallback && return T(2) / 5
    return (1 - alpha) / (1 + searcher.damp * searcher.d_now)
end

# hooks of the study: change the starting point, and look at each new point
const start_hook = Ref{Any}(nothing)
const step_hook = Ref{Any}(nothing)
const bad_start = Ref(false)

expect_improvement(stepper::CombinedStepper) = true

function update_stepper_points(
    alpha::T,
    point::Point{T},
    stepper::CombinedStepper{T},
    ztsk_only::Bool,
) where {T <: Real}
    if ztsk_only
        cand = stepper.temp.ztsk
        copyto!(cand, point.ztsk)
        dir_cent = stepper.dir_cent.ztsk
        dir_pred = stepper.dir_pred.ztsk
    else
        # views of the whole vectors have the same type as the ztsk views
        @views begin
            cand = point.vec[1:end]
            dir_cent = stepper.dir_cent.vec[1:end]
            dir_pred = stepper.dir_pred.vec[1:end]
        end
    end

    if stepper.unadj_only
        # no adjustment
        if stepper.cent_only
            # centering
            @. cand += alpha * dir_cent
        else
            # combined
            alpha_m1 = cent_part(stepper, alpha)
            @. cand += alpha * dir_pred + alpha_m1 * dir_cent
        end
    else
        # adjustment
        @views dir_centadj =
            (ztsk_only ? stepper.dir_centadj.ztsk : stepper.dir_centadj.vec[1:end])
        alpha_sqr = abs2(alpha)
        if stepper.cent_only
            # centering
            @. cand += alpha * dir_cent + alpha_sqr * dir_centadj
        else
            # combined
            @views dir_predadj =
                (ztsk_only ? stepper.dir_predadj.ztsk : stepper.dir_predadj.vec[1:end])
            alpha_m1 = cent_part(stepper, alpha)
            alpha_m1sqr = abs2(alpha_m1)
            @. cand +=
                alpha * dir_pred +
                alpha_sqr * dir_predadj +
                alpha_m1 * dir_cent +
                alpha_m1sqr * dir_centadj
        end
    end

    return
end

function start_sched(stepper::CombinedStepper, searcher::StepSearcher)
    (stepper.shift_sched <= 0) && return 1
    return max(1, searcher.prev_sched - stepper.shift_sched)
end

function print_header_more(stepper::CombinedStepper, solver::Solver)
    @printf("%5s %9s", "step", "alpha")
end

function print_iteration_more(stepper::CombinedStepper, solver::Solver)
    if stepper.cent_only
        step = (stepper.unadj_only ? "cent" : "ce-a")
    else
        step = (stepper.unadj_only ? "comb" : "co-a")
    end
    @printf("%5s %9.2e", step, stepper.prev_alpha)
    return
end
