#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
interior point stepping routines for algorithms based on the
homogeneous self dual embedding
=#

# update the RHS for prediction direction
function update_rhs_pred(solver::Solver{T}, rhs::Point{T}) where {T <: Real}
    rhs.x .= solver.x_residual
    rhs.y .= solver.y_residual
    rhs.z .= solver.z_residual
    rhs.tau[] = solver.tau_residual

    for (s_k, d_k) in zip(rhs.s_views, solver.point.dual_views)
        @. s_k = -d_k
    end

    rhs.kap[] = -solver.point.kap[]

    return rhs
end

# update the prediction RHS with adjustment
function update_rhs_predadj(
    solver::Solver{T},
    rhs::Point{T},
    dir::Point{T},
) where {T <: Real}
    rhs.vec .= 0

    rteps = sqrt(eps(T))
    irtrtmu = inv(sqrt(sqrt(solver.mu)))
    for (k, cone_k) in enumerate(solver.model.cones)
        Cones.use_dder3(cone_k) || continue
        H_prim_dir_k = cone_k.vec1
        prim_k_scal = cone_k.vec2
        prim_dir_k = dir.primal_views[k]

        @. prim_k_scal = irtrtmu * prim_dir_k
        Cones.hess_prod_slow!(H_prim_dir_k, prim_dir_k, cone_k)
        dder3_k = Cones.dder3(cone_k, prim_k_scal)

        # only use third order deriv if it nearly satisfies an identity
        dot1 = dot(dder3_k, cone_k.point)
        dot2 = irtrtmu * dot(prim_k_scal, H_prim_dir_k)
        dder3_viol = abs(dot1 - dot2) / (rteps + abs(dot2))
        if dder3_viol < T(1e-4) # TODO tune
            @. rhs.s_views[k] = H_prim_dir_k + dder3_k
        end
    end

    taubar = solver.point.tau[]
    tau_dir_tau = dir.tau[] / taubar
    rhs.kap[] = tau_dir_tau * solver.mu / taubar * (1 + tau_dir_tau)

    return rhs
end

# update the RHS for centering direction
function update_rhs_cent(solver::Solver{T}, rhs::Point{T}) where {T <: Real}
    rhs.x .= 0
    rhs.y .= 0
    rhs.z .= 0
    rhs.tau[] = 0

    rtmu = sqrt(solver.mu)
    for (k, cone_k) in enumerate(solver.model.cones)
        duals_k = solver.point.dual_views[k]
        grad_k = Cones.grad(cone_k)
        @. rhs.s_views[k] = -duals_k - rtmu * grad_k
    end

    # kap
    rhs.kap[] = -solver.point.kap[] + solver.mu / solver.point.tau[]

    return rhs
end

# update the centering RHS with adjustment
function update_rhs_centadj(
    solver::Solver{T},
    rhs::Point{T},
    dir::Point{T},
) where {T <: Real}
    rhs.vec .= 0

    rteps = sqrt(eps(T))
    irtrtmu = inv(sqrt(sqrt(solver.mu)))
    for (k, cone_k) in enumerate(solver.model.cones)
        Cones.use_dder3(cone_k) || continue
        H_prim_dir_k_scal = cone_k.vec1
        prim_k_scal = cone_k.vec2
        prim_dir_k = dir.primal_views[k]

        @. prim_k_scal = irtrtmu * prim_dir_k
        Cones.hess_prod_slow!(H_prim_dir_k_scal, prim_k_scal, cone_k)
        dder3_k = Cones.dder3(cone_k, prim_k_scal)

        # only use third order deriv if it nearly satisfies an identity
        dot1 = dot(dder3_k, cone_k.point)
        dot2 = dot(prim_k_scal, H_prim_dir_k_scal)
        dder3_viol = abs(dot1 - dot2) / (rteps + abs(dot2))
        if dder3_viol < T(1e-4) # TODO tune
            rhs.s_views[k] .= dder3_k
        end
    end

    taubar = solver.point.tau[]
    tau_dir_tau = dir.tau[] / taubar
    rhs.kap[] = tau_dir_tau * solver.mu / taubar * tau_dir_tau

    return rhs
end

# SPIKE (master-r3): third-order Taylor terms of master's predictor and centering arcs.
# MR3_PRED / MR3_CENT switch the a^3 and (1-a)^3 terms on; MR3_HOOK[](cone, a, b) returns
# (F3[a, b], F4[a, a, a]) at the cone's loaded (scaled) point, or nothing.
const MR3_PRED = Ref(false)
const MR3_CENT = Ref(false)
const MR3_HOOK = Ref{Any}(nothing)
const MR3_TRIALS = Ref(0)
const MR3_SKIPS = Ref(0) # cone blocks whose third-order RHS was zeroed (gate or hook)

# s-row RHS of the third-order Taylor coefficient R = (d/dt)^3 x / 6 along
# z + mu(t) g(s) = (1 - t) r0, mu(t) = (1 - t) mu (predictor) or mu (centering), given
# P = x' and D = x''/2 (F3, F4: third and fourth derivatives of the barrier at s):
# pred: mu H D + mu/2 F3[P, P] - mu F3[P, D] - mu/6 F4[P, P, P]
# cent:                        - mu F3[P, D] - mu/6 F4[P, P, P]
# In the cone's scaled terms (point s / sqrt(mu), Ph = mu^(-1/4) P, Dh = mu^(-1/4) D):
# mu H D = Htil D, mu/2 F3[P, P] = -dder3(Ph), mu F3[P, D] = F3til[Ph, Dh],
# mu F4[P, P, P] = mu^(-1/4) F4til[Ph, Ph, Ph].
function update_rhs_third(
    solver::Solver{T},
    rhs::Point{T},
    dir1::Point{T},
    dir2::Point{T},
    is_pred::Bool,
) where {T <: Real}
    rhs.vec .= 0
    hook = MR3_HOOK[]
    rteps = sqrt(eps(T))
    irtrtmu = inv(sqrt(sqrt(solver.mu)))
    for (k, cone_k) in enumerate(solver.model.cones)
        Cones.use_dder3(cone_k) || continue
        Ph = irtrtmu * dir1.primal_views[k]
        Dh = irtrtmu * dir2.primal_views[k]
        dder3_k = copy(Cones.dder3(cone_k, Ph))
        HPh = similar(Ph)
        Cones.hess_prod_slow!(HPh, Ph, cone_k)
        # same identity gate as the second-order term
        dot1 = dot(dder3_k, cone_k.point)
        dot2 = dot(Ph, HPh)
        viol = abs(dot1 - dot2) / (rteps + abs(dot2))
        t34 = (hook === nothing || !(viol < T(1e-4))) ? nothing : hook(cone_k, Ph, Dh)
        if t34 === nothing
            MR3_SKIPS[] += 1
            continue
        end
        (t3, t4) = t34
        r_k = rhs.s_views[k]
        @. r_k = -t3 - irtrtmu * t4 / 6
        if is_pred
            HD = similar(Ph)
            Cones.hess_prod_slow!(HD, dir2.primal_views[k], cone_k)
            @. r_k += HD - dder3_k
        end
    end

    taubar = solver.point.tau[]
    p = dir1.tau[] / taubar
    d = dir2.tau[] / taubar
    rhs.kap[] =
        solver.mu / taubar * (is_pred ? (d - abs2(p) + 2 * p * d - p^3) : (2 * p * d - p^3))

    return rhs
end

include("predorcent.jl")
include("combined.jl")
