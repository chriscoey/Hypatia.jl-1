#=
Intrinsic HKM stepper: predictor P, centering C and mixed corrector D from one
factorization, searched along omega + alpha P + theta(alpha) C + alpha^2 D.
=#

# mixed corrector RHS: -B_x[P_s, H^-1 P_z] / sqrt(mu) per cone (physical units),
# -P_tau P_kap / tau for the (tau, kappa) row
function update_rhs_hkmcorr(solver::Solver{T}, rhs::Point{T}, dir::Point{T}) where {T <: Real}
    rhs.vec .= 0
    irtmu = inv(sqrt(solver.mu))
    for (k, cone_k) in enumerate(solver.model.cones)
        Cones.use_dder3(cone_k) || continue
        Ps = dir.primal_views[k]
        if lr_mode()
            w = similar(Ps, length(Ps))
            Cones.inv_hess_prod!(w, dir.dual_views[k], cone_k)
            LR_DIAG[] && lr_energy!(cone_k, Vector(Ps), dir.dual_views[k])
            if HKM_CORR[] === :dual && HKM_EXT_CORR2[] !== nothing
                out = HKM_EXT_CORR2[](cone_k, Vector(Ps), w)
            else
                out = similar(w)
                lr_bilin!(out, cone_k, Vector(Ps), w)
            end
            @. rhs.s_views[k] = -irtmu * out
            continue
        end
        blk = HKM_BLOCKS[cone_k]
        w = similar(blk.t3)
        Cones.inv_hess_prod!(w, dir.dual_views[k], cone_k)
        out = similar(w)
        mode = HKM_BIG[] ? :big : HKM_MODE[]
        if mode === :dual
            out .= HKM_EXT_CORR[](cone_k, Ps, w)
        elseif mode === :struct && hkm_has_struct(cone_k)
            out .= hkm_M(cone_k, Vector(dir.dual_views[k])) * Ps
        elseif blk.twin !== nothing && mode in (:big, :bigcorr)
            setprecision(BigFloat, 256) do
                tw = blk.twin
                d = length(w)
                wb = zeros(BigFloat, d)
                Cones.inv_hess_prod!(wb, big.(dir.dual_views[k]), tw)
                ob = zeros(BigFloat, d)
                hkm_bilin!(ob, tw, big.(Ps), wb, blk.Hbig, zeros(BigFloat, d), zeros(BigFloat, d))
                out .= Float64.(ob)
            end
        else
            hkm_bilin!(out, cone_k, Vector(Ps), w, blk.H, blk.t1, blk.t2)
        end
        @. rhs.s_views[k] = -irtmu * out
    end
    rhs.kap[] = -dir.tau[] * dir.kap[] / solver.point.tau[]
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
    LR_ENERGY[] = (0.0, 0.0, 0.0)
    HKM_STATS[:metric_time] += @elapsed for cone_k in model.cones
        lr_mode() ? lr_metric!(cone_k, rtmu) : hkm_metric!(cone_k, rtmu)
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

    if STEP_LOG_ON[]
        STEP_TRIALS[] = 0
        STEP_ALPHA_GRID[] = NaN
        STEP_FAILINFO[] = ntuple(_ -> "", 10)
        log_prox0 = stepper.searcher.prox
        log_norms = (step_log_norm(solver, stepper.dir_pred), step_log_norm(solver, stepper.dir_cent),
            step_log_norm(solver, stepper.dir_predadj), NaN)
    end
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

    STEP_LOG_ON[] && push!(STEP_LOG, (solver.num_iters + 1, mode, alpha, STEP_TRIALS[], log_prox0,
        stepper.searcher.prox, solver.mu, log_norms..., STEP_ALPHA_GRID[], STEP_FAILINFO[]...))
    if !HKM_DIAG[]
        update_stepper_points(alpha, point, stepper, false)
        stepper.prev_alpha = alpha
        return true
    end
    # corrector share and gap identity at the accepted step
    N = T(model.nu + 1)
    theta = (1 - alpha) * min(one(T), 20 * alpha * sqrt(N))
    if mode == "full"
        tot = alpha * stepper.dir_pred.ztsk + theta * stepper.dir_cent.ztsk +
              abs2(alpha) * stepper.dir_predadj.ztsk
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
    if LR_DIAG[]
        (a2, b2, c2) = LR_ENERGY[]
        push!(LR_ROWS, (length(HKM_STATS[:trace]), "ENERGY", 0, 0, false,
            sqrt(a2) / (sqrt(b2) + sqrt(c2)), alpha, mu_old, mode))
    end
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
            @. cand += alpha * P + theta * C + alpha_sqr * D
        end
    end
    return
end
