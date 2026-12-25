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
    rhs_cent::Point{T}
    primals::Vector{Vector{T}}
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
    stepper.rhs_cent = Point(model)
    stepper.primals = [zeros(T, Cones.dimension(cone)) for cone in model.cones]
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

    # the centering direction uses the gradients at the primal point, so it comes before the
    # cones are moved to the scaling points
    update_rhs_cent(solver, stepper.rhs_cent, stepper.searcher)
    if !scale_cones!(stepper, solver)
        solver.verbose && println("no scaling point")
        return false
    end

    # update linear system solver factorization
    solver.time_upsys += @elapsed is_factorized = update_lhs(solver.syssolver, solver)
    if !is_factorized
        solver.verbose && println("linear system factorization failed")
        return false
    end

    # calculate centering direction and adjustment
    copyto!(rhs.vec, stepper.rhs_cent.vec)
    solver.time_getdir += @elapsed has_dir = get_directions(stepper, solver)
    has_dir || return false
    copyto!(dir_cent.vec, dir.vec)
    solver.time_uprhs += @elapsed update_rhs_scaled(solver, stepper, rhs, dir, true)
    solver.time_getdir += @elapsed has_dir = get_directions(stepper, solver)
    has_dir || return false
    copyto!(dir_centadj.vec, dir.vec)

    # calculate affine/prediction direction and adjustment
    solver.time_uprhs += @elapsed update_rhs_pred(solver, rhs)
    solver.time_getdir += @elapsed has_dir = get_directions(stepper, solver)
    has_dir || return false
    copyto!(dir_pred.vec, dir.vec)
    solver.time_uprhs += @elapsed update_rhs_scaled(solver, stepper, rhs, dir, false)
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

# the Hessian at a point w between the primal and the dual point of each cone, for which
# H(w) p is close to q, where p and q are the primal and dual points over the square root of the
# target; the second-order term below is that of the products of p and q, at w

# the symmetric bilinear form of the third-order oracle
function dder3_mixed(cone::Cones.Cone{T}, a::AbstractVector{T}, b::AbstractVector{T}) where {T}
    (na, nb) = (norm(a, Inf), norm(b, Inf))
    (iszero(na) || iszero(nb)) && return zero(a)
    plus = copy(Cones.dder3(cone, a / na + b / nb))
    return (plus - Cones.dder3(cone, a / na - b / nb)) * (na * nb / 4)
end

function load_scaling_point!(cone::Cones.Cone{T}, w::AbstractVector{T}) where {T}
    all(isfinite, w) || return false
    Cones.reset_data(cone)
    Cones.load_point(cone, w)
    Cones.is_feas(cone) || return false
    Cones.grad(cone)
    return true
end

# part of the step that stays well inside the cone, for each row of a nonnegative cone
function cap_scaling_step!(cone::Cones.Cone{T}, h::AbstractVector{T}, p::AbstractVector{T}) where {T}
    sqr = dot(h, Cones.hess_prod_slow!(similar(h), h, cone))
    (isfinite(sqr) && sqr >= 0) || return false
    (sqr > T(0.16)) && (h .*= T(0.4) / sqrt(sqr))
    return true
end
cap_scaling_step!(::Cones.Nonnegative{T}, h::AbstractVector{T}, p::AbstractVector{T}) where {T} =
    (@. h = clamp(h, -T(0.4) * p, T(0.4) * p); all(isfinite, h))

function scale_cones!(stepper::CombinedStepper{T}, solver::Solver{T}) where {T <: Real}
    irtmu = inv(sqrt(solver.mu))
    for (k, cone) in enumerate(solver.model.cones)
        p = stepper.primals[k]
        @. p = irtmu * solver.point.primal_views[k]
        h = -irtmu * solver.point.dual_views[k] - Cones.grad(cone)
        h = Cones.inv_hess_prod!(similar(h), h, cone)
        step = h / 2
        d = copy(Cones.dder3(cone, h))
        step += T(0.375) * Cones.inv_hess_prod!(similar(d), d, cone)
        cap_scaling_step!(cone, step, p) || return false
        load_scaling_point!(cone, p + step) || return false
    end
    return true
end

# second-order terms of the complementarity of s and z along a direction
function update_rhs_scaled(
    solver::Solver{T},
    stepper::CombinedStepper{T},
    rhs::Point{T},
    dir::Point{T},
    is_cent::Bool,
) where {T <: Real}
    rhs.vec .= 0
    irtmu = inv(sqrt(solver.mu))
    for (k, cone) in enumerate(solver.model.cones)
        p = stepper.primals[k]
        q = irtmu * solver.point.dual_views[k]
        (ds, dz) = (dir.primal_views[k], dir.dual_views[k])
        in_primal(y) = Cones.inv_hess_prod!(similar(y), y, cone)
        delta = p - cone.point
        # the term is a product at p rather than at w, so divide by the change to second order
        change(y) = dder3_mixed(cone, delta, in_primal(y))
        raw = dder3_mixed(cone, ds, in_primal(Vector(dz)))
        e = change(raw)
        raw += change(e) - e
        # keep the products of s and z exact
        raw += (dot(ds, dz) - dot(p, raw)) / dot(p, q) * q
        all(isfinite, raw) || (raw .= 0)
        @. rhs.s_views[k] = -irtmu * raw
    end
    tau = solver.point.tau[]
    t = dir.tau[] / tau
    rhs.kap[] = t * solver.mu / tau * (is_cent ? t : 1 + t)
    return rhs
end
