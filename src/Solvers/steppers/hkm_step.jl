#=
Intrinsic HKM stepper: predictor P, centering C and mixed corrector D from one
factorization, searched along omega + alpha P + theta(alpha) C + alpha^2 D.
=#

# B_x[p, H^-1 q] for one cone, in physical units: the structured root form, else the dense
# block's mode
function hkm_corr!(out::AbstractVector{T}, blk, cone_k::Cones.Cone{T}, p, q) where {T <: Real}
    blk isa RootMetric && return root_corr!(out, p, q, blk, cone_k)
    w = similar(blk.t3)
    Cones.inv_hess_prod!(w, q, cone_k)
    mode = HKM_BIG[] ? :big : hkm_dense_mode()
    if mode === :dual
        out .= HKM_EXT_CORR[](cone_k, p, w)
    elseif mode === :struct && hkm_has_struct(cone_k)
        out .= hkm_M(cone_k, Vector(q)) * p
    elseif blk.twin !== nothing && mode in (:big, :bigcorr)
        setprecision(BigFloat, 256) do
            tw = blk.twin
            d = length(w)
            wb = zeros(BigFloat, d)
            Cones.inv_hess_prod!(wb, big.(q), tw)
            ob = zeros(BigFloat, d)
            hkm_bilin!(ob, tw, big.(p), wb, blk.Hbig, zeros(BigFloat, d), zeros(BigFloat, d))
            out .= Float64.(ob)
        end
    else
        o = similar(w)
        hkm_bilin!(o, cone_k, Vector(p), w, blk.H, blk.t1, blk.t2)
        out .= o
    end
    return out
end

# mixed corrector RHS: -B_x[P_s, H^-1 P_z] / sqrt(mu) per cone (physical units),
# -P_tau P_kap / tau for the (tau, kappa) row
function update_rhs_hkmcorr(solver::Solver{T}, rhs::Point{T}, dir::Point{T}) where {T <: Real}
    rhs.vec .= 0
    irtmu = inv(sqrt(solver.mu))
    for (k, cone_k) in enumerate(solver.model.cones)
        Cones.use_dder3(cone_k) || continue
        s_k = rhs.s_views[k]
        hkm_corr!(s_k, HKM_BLOCKS[cone_k], cone_k, dir.primal_views[k], dir.dual_views[k])
        s_k .*= -irtmu
    end
    rhs.kap[] = -dir.tau[] * dir.kap[] / solver.point.tau[]
    return rhs
end

# third-order curve term (spike arm): with CURVE_R3, the search curve adds alpha^3 R, where R
# solves the system with zero homogeneous RHS and complementarity RHS
# -(B_x[P_s, H^-1 D_z] + B_x[D_s, H^-1 P_z]) / sqrt(mu), P the predictor and D the corrector
const CURVE_R3 = Ref(false)

function update_rhs_hkmR(solver::Solver{T}, rhs::Point{T}, P::Point{T}, D::Point{T}) where {T <: Real}
    rhs.vec .= 0
    irtmu = inv(sqrt(solver.mu))
    for (k, cone_k) in enumerate(solver.model.cones)
        Cones.use_dder3(cone_k) || continue
        blk = HKM_BLOCKS[cone_k]
        s_k = rhs.s_views[k]
        t_k = similar(s_k)
        hkm_corr!(s_k, blk, cone_k, P.primal_views[k], D.dual_views[k])
        hkm_corr!(t_k, blk, cone_k, D.primal_views[k], P.dual_views[k])
        @. s_k = -irtmu * (s_k + t_k)
    end
    rhs.kap[] = -(P.tau[] * D.kap[] + D.tau[] * P.kap[]) / solver.point.tau[]
    return rhs
end

function step_hkm(stepper::CombinedStepper{T}, solver::Solver{T}) where {T <: Real}
    point = solver.point
    model = solver.model
    rhs = stepper.rhs
    dir = stepper.dir

    rtmu = sqrt(solver.mu)
    HKM_STATS[:it_secant] = 0.0
    HKM_STATS[:it_secbwd] = 0.0
    HKM_STATS[:it_cholfail] = 0
    HKM_STATS[:it_floor] = 0.0
    HKM_STATS[:metric_time] += @elapsed for cone_k in model.cones
        hkm_metric!(cone_k, rtmu)
    end
    solver.time_upsys += @elapsed update_lhs(solver.syssolver, solver)

    # predictor
    solver.time_uprhs += @elapsed update_rhs_pred(solver, rhs)
    solver.time_getdir += @elapsed get_directions(stepper, solver)
    copyto!(stepper.dir_pred.vec, dir.vec)
    # mixed corrector from the predictor
    solver.time_uprhs += @elapsed update_rhs_hkmcorr(solver, rhs, dir)
    solver.time_getdir += @elapsed get_directions(stepper, solver)
    copyto!(stepper.dir_predadj.vec, dir.vec)
    # centering
    solver.time_uprhs += @elapsed update_rhs_cent(solver, rhs)
    solver.time_getdir += @elapsed get_directions(stepper, solver)
    copyto!(stepper.dir_cent.vec, dir.vec)
    if CURVE_R3[]
        solver.time_uprhs += @elapsed update_rhs_hkmR(solver, rhs, stepper.dir_pred, stepper.dir_predadj)
        solver.time_getdir += @elapsed get_directions(stepper, solver)
        copyto!(stepper.dir_centadj.vec, dir.vec)
    end

    STEP_TRIALS[] = 0
    mode = "full"
    stepper.unadj_only = stepper.cent_only = false
    solver.time_search += @elapsed alpha = search_alpha(point, model, stepper)
    if iszero(alpha)
        mode = "noD"
        stepper.unadj_only = true
        solver.time_search += @elapsed alpha = search_alpha(point, model, stepper)
        if iszero(alpha)
            mode = "cent"
            stepper.cent_only = true
            solver.time_search += @elapsed alpha = search_alpha(point, model, stepper)
            if iszero(alpha)
                @warn("cannot step in centering direction")
                solver.status = NumericalFailure
                stepper.prev_alpha = alpha
                return false
            end
        end
    end

    STEP_LOG_ON[] && push_step_log!(solver, mode, alpha)
    if !HKM_DIAG[]
        update_stepper_points(alpha, point, stepper, false)
        stepper.prev_alpha = alpha
        STEP_LOG_ON[] && log_post_step!(solver, alpha, solver.mu)
        return true
    end
    # corrector share and gap identity at the accepted step
    N = T(model.nu + 1)
    theta = (1 - alpha) * min(one(T), 20 * alpha * sqrt(N))
    if mode == "full"
        tot = alpha * stepper.dir_pred.ztsk + theta * stepper.dir_cent.ztsk +
              abs2(alpha) * stepper.dir_predadj.ztsk
        CURVE_R3[] && (tot += alpha^3 * stepper.dir_centadj.ztsk)
        push!(HKM_STATS[:corr_share], abs2(alpha) * norm(stepper.dir_predadj.ztsk) / norm(tot))
    end
    mu_old = solver.mu
    update_stepper_points(alpha, point, stepper, false)
    stepper.prev_alpha = alpha
    mu_new = (dot(point.z, point.s) + point.tau[] * point.kap[]) / N
    fac = (mode == "cent" ? one(T) : 1 - alpha)
    gap_err = abs(mu_new / mu_old - fac) / fac
    HKM_STATS[:gap_id] = max(HKM_STATS[:gap_id], gap_err)
    push!(HKM_STATS[:trace], (mu_old, alpha, mode, stepper.searcher.prox, HKM_STATS[:it_secant],
        HKM_STATS[:it_secbwd], HKM_STATS[:it_cholfail], gap_err, solver.worst_dir_res, HKM_STATS[:it_floor]))
    push!(HKM_STATS[:alphas], alpha)
    push!(HKM_STATS[:prox], stepper.searcher.prox)
    push!(HKM_STATS[:modes], mode)
    return true
end

function hkm_update_points(
    alpha::T,
    point::Point{T},
    stepper::CombinedStepper{T},
    ztsk_only::Bool,
) where {T <: Real}
    if ztsk_only
        cand = stepper.temp.ztsk
        copyto!(cand, point.ztsk)
        P = stepper.dir_pred.ztsk
        C = stepper.dir_cent.ztsk
        D = stepper.dir_predadj.ztsk
    else
        cand = point.vec
        P = stepper.dir_pred.vec
        C = stepper.dir_cent.vec
        D = stepper.dir_predadj.vec
    end
    N = stepper.searcher.nup1
    if stepper.cent_only
        @. cand += alpha * C
    else
        theta = (1 - alpha) * min(one(T), 20 * alpha * sqrt(N))
        if stepper.unadj_only
            @. cand += alpha * P + theta * C
        else
            alpha_sqr = abs2(alpha)
            if CURVE_R3[]
                R = (ztsk_only ? stepper.dir_centadj.ztsk : stepper.dir_centadj.vec)
                @. cand += alpha * P + theta * C + alpha_sqr * D + alpha * alpha_sqr * R
            else
                @. cand += alpha * P + theta * C + alpha_sqr * D
            end
        end
    end
    return
end
