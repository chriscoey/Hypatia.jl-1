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
        blk = HKM_BLOCKS[cone_k]
        Ps = dir.primal_views[k]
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
    # curve probe: fourth direction R before the search moves the cones off the current point
    if UB_PROBE[] || curve_needs_R()
        Pf = Point(model)
        copyto!(Pf.vec, stepper.dir_pred.vec)
        Df = Point(model)
        copyto!(Df.vec, stepper.dir_predadj.vec)
        update_rhs_hkmR(solver, rhs, Pf, Df)
        get_directions(stepper, solver)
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
    if UB_PROBE[]
        mode == "full" && ub_probe!(solver, stepper, alpha)
        # reload the cones at the accepted point (the probe's checks moved them)
        stepper.unadj_only = (mode == "noD")
        stepper.cent_only = (mode == "cent")
        hkm_update_points(alpha, point, stepper, true)
        fill!(stepper.searcher.screen_cones, false)
        check_cone_points(model, stepper) || error("curve probe: accepted alpha failed on recheck")
    end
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
        elseif curve_default()
            alpha_sqr = abs2(alpha)
            @. cand += alpha * P + theta * C + alpha_sqr * D
        else
            (th, ga, xi) = curve_coefs(alpha, theta)
            if iszero(xi)
                @. cand += alpha * P + th * C + ga * D
            else
                R = (ztsk_only ? stepper.dir_centadj.ztsk : stepper.dir_centadj.vec)
                @. cand += alpha * P + th * C + ga * D + xi * R
            end
        end
    end
    return
end

# curve upper-bound probe (spike, Stage A): at each full step, the largest alpha passing
# check_cone_points along omega + alpha P + theta C + gamma D (+ xi R) over a small grid of
# (theta, gamma, xi), by bisection on log(1 - alpha); does not change the trajectory
const UB_PROBE = Ref(false)
const UB_LOG = Any[]
const UB_CHECKS = Ref(0)
const UB_TR = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0] # theta / (1 - alpha)
const UB_GR = [1.0, 0.0, 0.5, 1.5, 2.0, 3.0] # gamma / alpha^2
const UB_XR = [1.0, -1.0, 2.0, -2.0, 4.0, 8.0] # xi / alpha^3
const UB_LEVELS = Ref(8)
const UB_CAP = Ref(1e-3) # largest alpha tried: 1 - UB_CAP (1 - alpha_grid)

# R: zero homogeneous RHS, complementarity RHS -(B[P_s, H^-1 D_z] + B[D_s, H^-1 P_z]) / sqrt(mu)
function update_rhs_hkmR(solver::Solver{T}, rhs::Point{T}, P::Point{T}, D::Point{T}) where {T <: Real}
    rhs.vec .= 0
    irtmu = inv(sqrt(solver.mu))
    for (k, cone_k) in enumerate(solver.model.cones)
        Cones.use_dder3(cone_k) || continue
        blk = HKM_BLOCKS[cone_k]
        wP = zeros(T, length(blk.t3))
        Cones.inv_hess_prod!(wP, P.dual_views[k], cone_k)
        wD = zeros(T, length(blk.t3))
        Cones.inv_hess_prod!(wD, D.dual_views[k], cone_k)
        Ps = Vector(P.primal_views[k])
        Ds = Vector(D.primal_views[k])
        if HKM_MODE[] === :dual
            out = HKM_EXT_CORR[](cone_k, Ps, wD) .+ HKM_EXT_CORR[](cone_k, Ds, wP)
        else
            o1 = similar(wP)
            o2 = similar(wP)
            hkm_bilin!(o1, cone_k, Ps, wD, blk.H, blk.t1, blk.t2)
            hkm_bilin!(o2, cone_k, Ds, wP, blk.H, blk.t1, blk.t2)
            out = o1 .+ o2
        end
        @. rhs.s_views[k] = -irtmu * out
    end
    rhs.kap[] = -(P.tau[] * D.kap[] + D.tau[] * P.kap[]) / solver.point.tau[]
    return rhs
end

function ub_try(stepper, point, model, alpha::T, th::T, ga::T, xi::T) where {T <: Real}
    cand = stepper.temp.ztsk
    copyto!(cand, point.ztsk)
    P = stepper.dir_pred.ztsk
    C = stepper.dir_cent.ztsk
    D = stepper.dir_predadj.ztsk
    R = stepper.dir_centadj.ztsk
    if iszero(xi)
        @. cand += alpha * P + th * C + ga * D
    else
        @. cand += alpha * P + th * C + ga * D + xi * R
    end
    fill!(stepper.searcher.screen_cones, false)
    UB_CHECKS[] += 1
    return check_cone_points(model, stepper)
end

# first passing coefficients at alpha in the set (:def, :pcd, :pcdr), else nothing
function ub_any(stepper, point, model, alpha::T, set::Symbol) where {T <: Real}
    N = stepper.searcher.nup1
    b = 1 - alpha
    a2 = abs2(alpha)
    a3 = alpha * a2
    thd = b * min(one(T), 20 * alpha * sqrt(N))
    ub_try(stepper, point, model, alpha, thd, a2, zero(T)) && return (NaN, 1.0, 0.0)
    set === :def && return nothing
    for gr in UB_GR, tr in UB_TR
        ub_try(stepper, point, model, alpha, T(tr) * b, T(gr) * a2, zero(T)) && return (tr, gr, 0.0)
    end
    set === :pcd && return nothing
    for xr in UB_XR, gr in UB_GR, tr in UB_TR
        ub_try(stepper, point, model, alpha, T(tr) * b, T(gr) * a2, T(xr) * a3) && return (tr, gr, xr)
    end
    return nothing
end

# largest alpha in [alpha_lo, 1 - UB_CAP (1 - alpha_lo)] with passing coefficients, by
# bisection on v = log(1 - alpha); alpha_lo is known to pass with coef_lo
function ub_bisect(stepper, point, model, alpha_lo::T, coef_lo, set::Symbol) where {T <: Real}
    vlo = log1p(-alpha_lo)
    vhi = vlo + log(T(UB_CAP[]))
    c = ub_any(stepper, point, model, -expm1(vhi), set)
    c === nothing || return (-expm1(vhi), c, true)
    coef = coef_lo
    for _ in 1:UB_LEVELS[]
        vm = (vlo + vhi) / 2
        c = ub_any(stepper, point, model, -expm1(vm), set)
        if c === nothing
            vhi = vm
        else
            vlo = vm
            coef = c
        end
    end
    return (-expm1(vlo), coef, false)
end

function ub_probe!(solver::Solver{T}, stepper, alpha::T) where {T <: Real}
    point = solver.point
    model = solver.model
    UB_CHECKS[] = 0
    stepper.unadj_only = stepper.cent_only = false
    (a_def, _, sat_def) = ub_bisect(stepper, point, model, alpha, (NaN, 1.0, 0.0), :def)
    n_def = UB_CHECKS[]
    (a_pcd, c_pcd, sat_pcd) = ub_bisect(stepper, point, model, a_def, (NaN, 1.0, 0.0), :pcd)
    n_pcd = UB_CHECKS[]
    (a_r, c_r, sat_r) = ub_bisect(stepper, point, model, a_pcd, c_pcd, :pcdr)
    push!(UB_LOG, (solver.num_iters + 1, Float64(solver.mu), Float64(alpha), Float64(a_def),
        Float64(a_pcd), c_pcd[1], c_pcd[2], Float64(a_r), c_r[1], c_r[2], c_r[3],
        sat_def, sat_pcd, sat_r, n_def, n_pcd, UB_CHECKS[]))
    return
end

# online curve arms (spike, Stage B): candidate coefficients tried at each grid alpha after the
# default curve; (tr, gr, xr) = (theta / (1 - alpha), gamma / alpha^2, xi / alpha^3), NaN = default
const CURVE_CANDS = NTuple{3, Float64}[]
const CURVE_SEL = Ref(0) # 0: default curve
const CURVE_LAMBDA = Ref(2.0) # default gamma = gamma_lambda(alpha); 2 = alpha^2 (master's)
const CURVE_R3 = Ref(0.0) # default xi = CURVE_R3 alpha gamma (1 = third-order Taylor weight)
const CURVE_SCORE = Ref(NaN) # NaN: first passing; else lambda of the reserve-weighted score
const CURVE_ALPHA = Ref(NaN)
curve_needs_R() = !iszero(CURVE_R3[]) || any(c -> !iszero(c[3]), CURVE_CANDS)
curve_default() = (CURVE_SEL[] == 0 && CURVE_LAMBDA[] == 2 && iszero(CURVE_R3[]))

function gamma_lambda(a::T, lam::Float64) where {T <: Real}
    lam == 2 && return abs2(a)
    b = 1 - a
    lam == 1 && return 2 * (b * log(b) + a)
    return 2 * (b^T(lam) - 1 + T(lam) * a) / T(lam * (lam - 1))
end

function curve_coefs(alpha::T, theta_def::T) where {T <: Real}
    gd = gamma_lambda(alpha, CURVE_LAMBDA[])
    sel = CURVE_SEL[]
    sel == 0 && return (theta_def, gd, T(CURVE_R3[]) * alpha * gd)
    (tr, gr, xr) = CURVE_CANDS[sel]
    th = isnan(tr) ? theta_def : T(tr) * (1 - alpha)
    ga = isnan(gr) ? gd : T(gr) * abs2(alpha)
    xi = isnan(xr) ? T(CURVE_R3[]) * alpha * ga : T(xr) * alpha^3
    return (th, ga, xi)
end

# acceptance at a grid alpha with candidate curves; sets CURVE_SEL to the chosen curve and
# CURVE_ALPHA to the chosen alpha (the score may take a lower grid alpha on the default curve)
function curve_check(point, model, stepper, alpha::T, sched::Int) where {T <: Real}
    CURVE_ALPHA[] = alpha
    if CURVE_SEL[] != 0
        # the caller built the candidate with the previous selection
        CURVE_SEL[] = 0
        update_stepper_points(alpha, point, stepper, true)
    end
    active = HKM_ON[] && !stepper.unadj_only && !stepper.cent_only && !isempty(CURVE_CANDS)
    if !active || isnan(CURVE_SCORE[])
        check_cone_points(model, stepper) && return true
        active || return false
        for i in eachindex(CURVE_CANDS)
            CURVE_SEL[] = i
            STEP_TRIALS[] += 1
            update_stepper_points(alpha, point, stepper, true)
            check_cone_points(model, stepper) && return true
        end
        CURVE_SEL[] = 0
        return false
    end
    # reserve-weighted score -log(1 - alpha) + lambda log s_+ over every passing candidate at
    # this alpha and the default curve at the next two grid alphas
    lam = CURVE_SCORE[]
    best = (-Inf, 0, alpha)
    for i in 0:length(CURVE_CANDS)
        CURVE_SEL[] = i
        i > 0 && (STEP_TRIALS[] += 1; update_stepper_points(alpha, point, stepper, true))
        if check_cone_points(model, stepper)
            g = -log1p(-Float64(alpha)) + lam * log(max(STEP_RESERVE[], 1e-300))
            g > best[1] && (best = (g, i, alpha))
        end
    end
    best[2] == 0 && best[1] == -Inf && (CURVE_SEL[] = 0; return false)
    sched_vals = stepper.searcher.alpha_sched
    for j in (sched + 1):min(sched + 2, length(sched_vals))
        a2 = sched_vals[j]
        CURVE_SEL[] = 0
        STEP_TRIALS[] += 1
        update_stepper_points(a2, point, stepper, true)
        if check_cone_points(model, stepper)
            g = -log1p(-Float64(a2)) + lam * log(max(STEP_RESERVE[], 1e-300))
            g > best[1] && (best = (g, 0, a2))
        end
    end
    # reload the chosen point
    CURVE_SEL[] = best[2]
    CURVE_ALPHA[] = best[3]
    STEP_TRIALS[] += 1
    update_stepper_points(best[3], point, stepper, true)
    fill!(stepper.searcher.screen_cones, false)
    check_cone_points(model, stepper) || error("curve score: chosen candidate failed on recheck")
    return true
end
