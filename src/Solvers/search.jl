#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
step distance search helpers for s,z
=#

# one-sided neighborhood (spike): NaN keeps the two-sided proximity bound; a value beta
# accepts a block iff c - sqrt((nu - 1) / nu) * ||w|| >= beta * max(1, c), where c is the
# block's relative gap s'z / (nu mu) and ||w||^2 = prox^2 - nu (c - 1)^2 is the part of the
# proximity residual orthogonal to the gradient; Nonnegative and tau-kappa per coordinate
const ONESIDED_BETA = Ref(NaN)

# per-iteration step log (spike): first failing test at the grid value above the accepted
# alpha, tightest blocks at the accepted point, KKT health
const STEP_LOG_ON = Ref(false)
const STEP_LOG = Any[]
const STEP_TRIALS = Ref(0)
const STEP_FAIL = Ref{Any}(("none", "", 0.0, NaN, NaN))
const STEP_NEXT = Ref{Any}(("none", "", 0.0, NaN, NaN))
const STEP_ACC = Ref{Any}(ntuple(_ -> NaN, 7))
const KKT_REF = Ref(0)
const KKT_RES0 = Ref(0.0)
const KKT_FALLBACK = Ref(0)
const KKT_DIAGRATIO = Ref(NaN)
fail_at!(test, cone = nothing, c = NaN, l = NaN) = (STEP_LOG_ON[] && (STEP_FAIL[] = (test,
    cone === nothing ? "taukap" : string(nameof(typeof(cone))),
    cone === nothing ? 1.0 : Float64(Cones.get_nu(cone)), Float64(c), Float64(l))); false)
cone_tag(cone) = string(nameof(typeof(cone)))
# PERFECT_STEP: refine the grid's accepted alpha by bisection to the largest alpha passing
# check_cone_points (stand-in for an analytic step oracle; its CPU is not the method's)
const PERFECT_STEP = Ref(false)
const STEP_ALPHA_GRID = Ref(NaN)
const STEP_HI = Ref{Any}(("none", "", 0.0, NaN, NaN))
const PERFECT_FALLBACK = Ref(0)
# kept for hkm_step.jl's old log fields
const STEP_FAILINFO = Ref{Any}(ntuple(_ -> "", 10))

# sqrt(sum_k v_k' W_k v_k / mu): local norm of a direction's barrier-side part in the metric W
function step_log_norm(solver::Solver{T}, dir) where {T <: Real}
    acc = zero(T)
    model = solver.model
    q = model.q
    for (k, cone_k) in enumerate(model.cones)
        idxs = model.cone_idxs[k]
        v = Cones.use_dual_barrier(cone_k) ? dir.ztsk[idxs] : dir.ztsk[q + 1 .+ idxs]
        tmp = similar(v)
        kkt_hess_prod!(tmp, v, cone_k)
        acc += dot(v, tmp)
    end
    return sqrt(abs(acc) / solver.mu)
end

function push_step_log!(solver, mode, alpha)
    push!(STEP_LOG, (solver.num_iters + 1, mode, alpha, STEP_TRIALS[], solver.mu,
        STEP_NEXT[]..., STEP_ACC[]..., KKT_REF[], KKT_RES0[], solver.worst_dir_res,
        solver.res_norm_cutoff, KKT_FALLBACK[], KKT_DIAGRATIO[], STEP_ALPHA_GRID[], STEP_HI[]...))
    KKT_REF[] = 0
    KKT_RES0[] = 0.0
    KKT_FALLBACK[] = 0
    KKT_DIAGRATIO[] = NaN
    return
end

# lower bound on the block's smallest normalized eigenvalue, given its squared proximity
function onesided_lower(c::T, nu::T, proxsqr::T) where {T <: Real}
    w2 = max(proxsqr - nu * abs2(c - 1), zero(T))
    return c - sqrt((nu - 1) / nu * w2)
end

mutable struct StepSearcher{T <: Real}
    min_prox::T
    prox_bound::T
    use_max_prox::Bool
    alpha_sched::Vector{T}

    szk::Vector{T}
    nup1::T
    cone_times::Vector{Float64}
    cone_order::Vector{Int}
    screen_cones::Vector{Bool}
    prev_sched::Int
    prox::T

    function StepSearcher{T}(
        model::Models.Model{T};
        min_prox::T = T(0.01),
        prox_bound::T = T(0.99),
        use_max_prox::Bool = true,
        alpha_sched::Vector{T} = default_alpha_sched(T),
    ) where {T <: Real}
        cones = model.cones
        searcher = new{T}()
        searcher.min_prox = min_prox
        searcher.prox_bound = prox_bound
        searcher.use_max_prox = use_max_prox
        searcher.alpha_sched = alpha_sched
        searcher.szk = zeros(T, length(cones))
        searcher.nup1 = T(model.nu + 1)
        searcher.cone_times = zeros(length(cones))
        searcher.cone_order = collect(1:length(cones))
        searcher.screen_cones = fill(false, length(cones))
        searcher.prev_sched = 0
        searcher.prox = zero(T)
        return searcher
    end
end

function default_alpha_sched(T::Type{<:Real})
    return T[
        0.9999,
        0.999,
        0.99,
        0.97,
        0.95,
        0.9,
        0.85,
        0.8,
        0.7,
        0.6,
        0.5,
        0.3,
        0.1,
        0.05,
        0.01,
        0.005,
        0.001,
        0.0005,
    ]
end

# backwards search on alphas in alpha schedule
function search_alpha(
    point::Point{T},
    model::Models.Model{T},
    stepper::Stepper{T};
    sched::Int = start_sched(stepper, stepper.searcher),
) where {T <: Real}
    searcher = stepper.searcher

    last_fail = ("top", "", 0.0, NaN, NaN)
    sched0 = sched
    while sched <= length(searcher.alpha_sched)
        alpha = searcher.alpha_sched[sched]
        STEP_TRIALS[] += 1
        # update ztsk only in stepper.temp
        update_stepper_points(alpha, point, stepper, true)

        # NOTE updates cone points and grad
        if check_cone_points(model, stepper)
            searcher.prev_sched = sched
            STEP_NEXT[] = last_fail
            STEP_ALPHA_GRID[] = alpha
            STEP_HI[] = last_fail
            PERFECT_STEP[] || return alpha
            # exact checks only (the screen makes check_cone_points depend on earlier trials)
            lo = alpha
            hi = (sched > sched0 ? searcher.alpha_sched[sched - 1] : one(T))
            for _ in 1:60
                (hi - lo) <= T(1e-3) * (1 - lo) && break
                mid = (lo + hi) / 2
                update_stepper_points(mid, point, stepper, true)
                fill!(searcher.screen_cones, false)
                if check_cone_points(model, stepper)
                    lo = mid
                else
                    hi = mid
                    STEP_HI[] = STEP_FAIL[]
                end
            end
            # reload the cones at the accepted alpha
            update_stepper_points(lo, point, stepper, true)
            fill!(searcher.screen_cones, false)
            if !check_cone_points(model, stepper)
                PERFECT_FALLBACK[] += 1
                lo = alpha
                update_stepper_points(lo, point, stepper, true)
                fill!(searcher.screen_cones, false)
                check_cone_points(model, stepper) || error("perfect step: grid alpha failed on recheck")
            end
            return lo
        end
        last_fail = STEP_FAIL[]
        sched += 1
    end

    searcher.prev_sched = sched
    return zero(T)
end

# fallback starts at first alpha in schedule
start_sched(stepper::Stepper, searcher::StepSearcher) = 1

function check_cone_points(model::Models.Model{T}, stepper::Stepper{T};) where {T <: Real}
    searcher = stepper.searcher
    cand = stepper.temp
    szk = searcher.szk
    cones = model.cones
    min_prox = searcher.min_prox
    use_max_prox = searcher.use_max_prox
    proxsqr_bound = abs2(searcher.prox_bound)

    taukap = cand.tau[] * cand.kap[]
    (min(cand.tau[], cand.kap[], taukap) < eps(T)) && return fail_at!("gap_taukap")

    for k in eachindex(cones)
        szk[k] = dot(cand.primal_views[k], cand.dual_views[k])
        (szk[k] < eps(T)) && return fail_at!("gap_sz", cones[k])
    end
    mu = (sum(szk) + taukap) / searcher.nup1
    (mu < eps(T)) && return fail_at!("gap_mu")

    beta = T(ONESIDED_BETA[])
    onesided = !isnan(beta)
    c_min = (onesided ? max(min_prox, beta) : min_prox)

    taukap_rel = taukap / mu
    (taukap_rel < c_min) && return fail_at!("c_lo", nothing, taukap_rel, taukap_rel)
    taukap_proxsqr = abs2(taukap_rel - 1)
    (!onesided && taukap_proxsqr > proxsqr_bound) &&
        return fail_at!("prox_pre", nothing, taukap_rel, taukap_rel)

    for k in eachindex(cones)
        nu_k = Cones.get_nu(cones[k])
        sz_rel_k = szk[k] / (mu * nu_k)
        (sz_rel_k < c_min) && return fail_at!("c_lo", cones[k], sz_rel_k)
        (!onesided && nu_k * abs2(sz_rel_k - 1) > proxsqr_bound) &&
            return fail_at!("prox_pre", cones[k], sz_rel_k)
    end

    # order the cones by how long it takes to check proximity condition and
    # iterate in that order, to improve efficiency
    cone_order = searcher.cone_order
    sortperm!(cone_order, searcher.cone_times, initialized = true) # stochastic

    irtmu = inv(sqrt(mu))
    agg_proxsqr = taukap_proxsqr
    aggfun = (use_max_prox ? max : +)
    # log: (l_min, its cone, its c, c_max, its cone, its l, prox max)
    acc = Any[taukap_rel, "taukap", taukap_rel, taukap_rel, "taukap", taukap_rel, NaN]

    for k in cone_order
        cone_k = cones[k]
        start_time = time()
        Cones.load_point(cone_k, cand.primal_views[k], irtmu)
        Cones.load_dual_point(cone_k, cand.dual_views[k])
        Cones.reset_data(cone_k)

        in_prox_k = false
        c_k = szk[k] / (mu * Cones.get_nu(cone_k))
        if !Cones.is_feas(cone_k)
            fail_at!("primal_feas", cone_k, c_k)
        elseif !Cones.is_dual_feas(cone_k)
            fail_at!("dual_feas", cone_k, c_k)
        elseif searcher.screen_cones[k] && screen_fails(cone_k, k, agg_proxsqr, irtmu, mu, searcher)
            fail_at!("screen", cone_k, c_k)
        elseif !Cones.check_numerics(cone_k)
            fail_at!("numerics", cone_k, c_k)
        else
            proxsqr_k = Cones.get_proxsqr(cone_k, irtmu, use_max_prox)
            agg_proxsqr = aggfun(agg_proxsqr, proxsqr_k)
            in_prox_k = if onesided
                in_onesided(cone_k, c_k, proxsqr_k, irtmu, beta)
            else
                (agg_proxsqr < proxsqr_bound)
            end
            if STEP_LOG_ON[]
                (lk, ck, cmk, lcmk) = log_block(cone_k, c_k, proxsqr_k, irtmu)
                in_prox_k || fail_at!(onesided ? "nbhd" : "prox", cone_k, ck, lk)
                if lk < acc[1]
                    acc[1:3] .= (lk, cone_tag(cone_k), ck)
                end
                if cmk > acc[4]
                    acc[4:6] .= (cmk, cone_tag(cone_k), lcmk)
                end
            end
            # if the exact check factorized the Hessian, try the cheaper lower bound first
            # at later trials
            searcher.screen_cones[k] =
                hasproperty(cone_k, :hess_fact_updated) && cone_k.hess_fact_updated
        end
        searcher.cone_times[k] = time() - start_time
        in_prox_k || return false
    end

    searcher.prox = sqrt(agg_proxsqr)
    STEP_LOG_ON[] && (acc[7] = searcher.prox; STEP_ACC[] = Tuple(acc))
    return true
end

# whether the proximity lower bound already rules the cone out
function screen_fails(cone::Cones.Cone{T}, k::Int, agg_proxsqr::T, irtmu::T, mu::T, searcher) where {T <: Real}
    lb = Cones.proxsqr_lower_bound(cone, irtmu)
    beta = T(ONESIDED_BETA[])
    if isnan(beta)
        aggfun = (searcher.use_max_prox ? max : +)
        return aggfun(agg_proxsqr, lb) >= abs2(searcher.prox_bound)
    end
    nu = T(Cones.get_nu(cone))
    c = searcher.szk[k] / (mu * nu)
    return onesided_lower(c, nu, lb) < beta * max(1, c)
end

function in_onesided(cone::Cones.Cone{T}, c::T, proxsqr::T, ::T, beta::T) where {T <: Real}
    nu = T(Cones.get_nu(cone))
    return onesided_lower(c, nu, proxsqr) >= beta * max(1, c)
end

# per coordinate: s_j z_j >= beta mu (the point is loaded scaled by irtmu)
function in_onesided(cone::Cones.Nonnegative{T}, ::T, ::T, irtmu::T, beta::T) where {T <: Real}
    return all(si * zi * irtmu >= beta for (si, zi) in zip(cone.point, cone.dual_point))
end

# (l, c at the tightest coordinate, largest c, l there) for the step log
function log_block(cone::Cones.Cone{T}, c::T, proxsqr::T, ::T) where {T <: Real}
    l = onesided_lower(c, T(Cones.get_nu(cone)), proxsqr)
    return (l, c, c, l)
end

function log_block(cone::Cones.Nonnegative{T}, ::T, ::T, irtmu::T) where {T <: Real}
    (lo, hi) = extrema(si * zi * irtmu for (si, zi) in zip(cone.point, cone.dual_point))
    return (lo, lo, hi, hi)
end

# ceiling probe (spike): PSD supplies its exact smallest normalized eigenvalue
# lambda_min(X Z) / mu in place of the norm bound
const ONESIDED_EXACT_PSD = Ref(false)

function psd_lmin(cone::Cones.PosSemidefTri{T}, irtmu::T) where {T <: Real}
    Z = Cones.svec_to_smat!(similar(cone.mat), cone.dual_point, cone.rt2)
    U = cone.fact_mat.U
    W = U * Hermitian(Z, :U) * U'
    return T(eigmin(Hermitian(W))) * irtmu
end

function in_onesided(cone::Cones.PosSemidefTri{T}, c::T, proxsqr::T, irtmu::T, beta::T) where {T <: Real}
    ONESIDED_EXACT_PSD[] || return onesided_lower(c, T(Cones.get_nu(cone)), proxsqr) >= beta * max(1, c)
    return psd_lmin(cone, irtmu) >= beta * max(1, c)
end

function log_block(cone::Cones.PosSemidefTri{T}, c::T, proxsqr::T, irtmu::T) where {T <: Real}
    l = (ONESIDED_EXACT_PSD[] ? psd_lmin(cone, irtmu) : onesided_lower(c, T(Cones.get_nu(cone)), proxsqr))
    return (l, c, c, l)
end
