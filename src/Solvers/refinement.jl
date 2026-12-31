#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
iterative refinement of the solutions of the 6x6 linear systems for the directions
=#

# workspace for iterative refinement of the directions
struct Refinement{T <: Real}
    best::Vector{T} # most accurate direction so far
    sol::Vector{T} # refined direction
    res::Vector{T} # residual for the refined direction, divided by the largest sizes allowed
    Z::Matrix{T} # corrections to the direction
    W::Matrix{T} # products of the LHS and the corrections, divided like the residual; orthonormal

    function Refinement{T}(dim::Int, max_steps::Int) where {T <: Real}
        return new{T}(
            zeros(T, dim),
            zeros(T, dim),
            zeros(T, dim),
            zeros(T, dim, max_steps),
            zeros(T, dim, max_steps),
        )
    end
end

# calculate direction given rhs, and apply iterative refinement until the residual is small
# enough or decreases slowly; return whether the direction can be used
function get_directions(stepper::Stepper{T}, solver::Solver{T}) where {T <: Real}
    dir = stepper.dir
    best = stepper.refinement.best

    solve_system(solver.syssolver, solver, dir, stepper.rhs)
    iszero(solver.max_ref_steps) && return true
    copyto!(best, dir.vec)
    res_norm = update_residual(stepper, solver)
    if isnan(res_norm)
        solver.verbose && println("residual of the search direction is NaN")
        return false
    end

    is_slow = false
    while res_norm > 1 && !is_slow
        refine_direction(stepper, solver)
        res_norm_new = update_residual(stepper, solver)
        if !(res_norm_new < res_norm)
            copyto!(dir.vec, best)
            break
        end
        copyto!(best, dir.vec)
        is_slow = (res_norm_new > res_norm / 10)
        res_norm = res_norm_new
    end

    solver.worst_dir_res = max(solver.worst_dir_res, res_norm)

    return true
end

# a direction needs no refinement if its residuals are at most this fraction of
# - the larger of the infeasibility or gap of the iterate and its tolerance, for the linear
#   equations, whose residuals are added to those of the iterate
# - a change of the proximity to the central path by 1, for the equations of each cone and kap
max_res_factor(::Type{T}) where {T <: Real} = T(1e-4)

# update the largest sizes of the residuals for the current iterate, except those for the cones
function update_max_res(solver::Solver{T}, feas_scales::NTuple{3, T}) where {T <: Real}
    (; max_res, point) = solver
    m = solver.measures
    tau = point.tau[]
    (x_scale, y_scale, z_scale) = feas_scales
    factor = max_res_factor(T)

    # the residuals of the iterate are divided by tau for the feasibility, and their products
    # with x, y and z are divided by tau for the gap
    max_feas = factor * tau * max(m.x_feas, m.y_feas, m.z_feas, solver.tol_feas)
    max_gap = factor * tau * max(m.gap_t, max_gap_t(solver))
    @. max_res.x = min(max_feas / x_scale, max_gap / abs(point.x))
    @. max_res.y = min(max_feas / y_scale, max_gap / abs(point.y))
    @. max_res.z = min(max_feas / z_scale, max_gap / abs(point.z))
    max_res.tau[] = factor * max(m.tau_feas, max_gap_t(solver))
    max_res.kap[] = factor * solver.mu / tau
    return
end

# update the largest size of the residuals of a cone so that the largest one relative to it is
# the change of the proximity divided by max_res_factor
function update_max_res_k(
    cone_k::Cones.Cone{T},
    k::Int,
    max_res::Point{T},
    res::Point{T},
    mu::T,
) where {T <: Real}
    (max_res_k, res_k) = (max_res.s_views[k], res.s_views[k])
    Cones.inv_hess_prod!(max_res_k, res_k, cone_k)
    prox_change = sqrt(abs(dot(max_res_k, res_k)) / mu)
    fill!(max_res_k, max_res_factor(T) * norm(res_k, Inf) / max(prox_change, floatmin(T)))
    return
end

# calculate the residual for the direction relative to max_res, and return its norm
function update_residual(stepper::Stepper{T}, solver::Solver{T}) where {T <: Real}
    (; rhs, temp) = stepper
    (; res) = stepper.refinement
    (; max_res) = solver
    apply_lhs(stepper, solver)
    @. temp.vec = rhs.vec - temp.vec
    for (k, cone_k) in enumerate(solver.model.cones)
        update_max_res_k(cone_k, k, max_res, temp, solver.mu)
    end
    # the tolerances can be zero, and so can all residuals of a cone
    @. max_res.vec = max(max_res.vec, floatmin(T))
    @. res = temp.vec / max_res.vec
    return norm(res, Inf)
end

# cycle of the generalized conjugate residual method, preconditioned by the system solver:
# add to the best direction the combination of the corrections that minimizes the Euclidean
# norm of the residual. Unlike fixed point refinement, this can converge when the solves
# are inaccurate.
function refine_direction(stepper::Stepper{T}, solver::Solver{T}) where {T <: Real}
    dir = stepper.dir
    temp = stepper.temp
    max_res = solver.max_res
    (; best, sol, res, Z, W) = stepper.refinement
    copyto!(sol, best)

    @views for j in axes(Z, 2)
        (z, w) = (Z[:, j], W[:, j])
        @. temp.vec = res * max_res.vec
        solve_system(solver.syssolver, solver, dir, temp)
        apply_lhs(stepper, solver)
        copyto!(z, dir.vec)
        @. w = temp.vec / max_res.vec

        # orthogonalize twice for accuracy
        for _ in 1:2, i in 1:(j - 1)
            coeff = dot(W[:, i], w)
            axpy!(-coeff, W[:, i], w)
            axpy!(-coeff, Z[:, i], z)
        end
        w_norm = norm(w)
        (isfinite(w_norm) && w_norm > 0) || break
        z ./= w_norm
        w ./= w_norm

        coeff = dot(w, res)
        axpy!(coeff, z, sol)
        axpy!(-coeff, w, res)
        norm(res, Inf) < 1 && break
    end

    copyto!(dir.vec, sol)
    return dir
end
