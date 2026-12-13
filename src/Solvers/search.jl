#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
step distance search helpers for s,z
=#

# per-iteration step log (research spike): trials, alpha, proximity, direction local norms
const STEP_LOG_ON = Ref(false)
const STEP_TRIALS = Ref(0)
const STEP_LOG = Any[]
# PERFECT_STEP: refine the grid's accepted alpha by bisection to the largest alpha passing
# check_cone_points (stand-in for an analytic step oracle; its CPU is not the method's)
const PERFECT_STEP = Ref(false)
const STEP_ALPHA_GRID = Ref(NaN)
# first failing test of the last check_cone_points call: (test, cone type, dim, nu, block prox)
const STEP_FAIL = Ref{Any}(("none", "", 0, 0.0, NaN))
# per perfect step: failure at the bisection's upper bracket and at the next grid value above
const STEP_FAILINFO = Ref{Any}(ntuple(_ -> "", 10))
fail_at!(test, cone = nothing, prox = NaN) = (STEP_FAIL[] = cone === nothing ? (test, "", 0, 0.0, prox) :
    (test, string(nameof(typeof(cone))), Cones.dimension(cone), Float64(Cones.get_nu(cone)), Float64(prox)); false)

# sqrt(sum_k v_k' W_k v_k / mu): local norm of a direction's barrier-side part in the metric W
# the arm factors (H for the stock stepper, M under HKM) at the current point
function step_log_norm(solver::Solver{T}, dir) where {T <: Real}
    acc = zero(T)
    model = solver.model
    q = model.q
    for (k, cone_k) in enumerate(model.cones)
        idxs = model.cone_idxs[k]
        # ztsk layout: z (q), tau, s (q), kap
        v = Cones.use_dual_barrier(cone_k) ? dir.ztsk[idxs] : dir.ztsk[q + 1 .+ idxs]
        tmp = similar(v)
        kkt_hess_prod!(tmp, v, cone_k)
        acc += dot(v, tmp)
    end
    return sqrt(abs(acc) / solver.mu)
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
    sched0 = sched

    while sched <= length(searcher.alpha_sched)
        alpha = searcher.alpha_sched[sched]
        STEP_TRIALS[] += 1
        # update ztsk only in stepper.temp
        update_stepper_points(alpha, point, stepper, true)

        # NOTE updates cone points and grad
        if check_cone_points(model, stepper)
            searcher.prev_sched = sched
            STEP_ALPHA_GRID[] = alpha
            PERFECT_STEP[] || return alpha
            lo = alpha
            hi = (sched > sched0 ? searcher.alpha_sched[sched - 1] : one(T))
            for _ in 1:60
                (hi - lo) <= T(1e-3) * (1 - lo) && break
                mid = (lo + hi) / 2
                update_stepper_points(mid, point, stepper, true)
                check_cone_points(model, stepper) ? (lo = mid) : (hi = mid)
            end
            # which test binds just above the accepted alpha, and at the next grid value above it
            fi = Any[]
            above = filter(>(lo), searcher.alpha_sched)
            for a in (hi, isempty(above) ? one(T) : minimum(above))
                update_stepper_points(a, point, stepper, true)
                ok = check_cone_points(model, stepper)
                append!(fi, ok ? ("pass", "", 0, 0.0, NaN) : STEP_FAIL[])
            end
            STEP_FAILINFO[] = Tuple(fi)
            # reload the cones at the accepted alpha
            update_stepper_points(lo, point, stepper, true)
            check_cone_points(model, stepper) || error("perfect step: lower bracket failed")
            return lo
        end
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

    taukap_rel = taukap / mu
    (taukap_rel < min_prox) && return fail_at!("gap_taukap_rel")
    taukap_proxsqr = abs2(taukap_rel - 1)
    (taukap_proxsqr > proxsqr_bound) && return fail_at!("prox_taukap", nothing, sqrt(taukap_proxsqr))

    for k in eachindex(cones)
        nu_k = Cones.get_nu(cones[k])
        sz_rel_k = szk[k] / (mu * nu_k)
        if (sz_rel_k < min_prox) || (nu_k * abs2(sz_rel_k - 1) > proxsqr_bound)
            return fail_at!("gap_sz_rel", cones[k], sqrt(nu_k * abs2(sz_rel_k - 1)))
        end
    end

    # order the cones by how long it takes to check proximity condition and
    # iterate in that order, to improve efficiency
    cone_order = searcher.cone_order
    sortperm!(cone_order, searcher.cone_times, initialized = true) # stochastic

    irtmu = inv(sqrt(mu))
    agg_proxsqr = taukap_proxsqr
    aggfun = (use_max_prox ? max : +)

    for k in cone_order
        cone_k = cones[k]
        start_time = time()
        Cones.load_point(cone_k, cand.primal_views[k], irtmu)
        Cones.load_dual_point(cone_k, cand.dual_views[k])
        Cones.reset_data(cone_k)

        in_prox_k = false
        if !PERFECT_STEP[]
        elseif !Cones.is_feas(cone_k)
            fail_at!("primal_feas", cone_k)
        elseif !Cones.is_dual_feas(cone_k)
            fail_at!("dual_feas", cone_k)
        elseif searcher.screen_cones[k] &&
               aggfun(agg_proxsqr, Cones.proxsqr_lower_bound(cone_k, irtmu)) >= proxsqr_bound
            fail_at!("prox_screen", cone_k, sqrt(Cones.proxsqr_lower_bound(cone_k, irtmu)))
        elseif !Cones.check_numerics(cone_k)
            fail_at!("numerics", cone_k)
        end
        if Cones.is_feas(cone_k) &&
           Cones.is_dual_feas(cone_k) &&
           !(
               searcher.screen_cones[k] &&
               aggfun(agg_proxsqr, Cones.proxsqr_lower_bound(cone_k, irtmu)) >=
               proxsqr_bound
           ) &&
           Cones.check_numerics(cone_k)
            proxsqr_k = Cones.get_proxsqr(cone_k, irtmu, use_max_prox)
            agg_proxsqr = aggfun(agg_proxsqr, proxsqr_k)
            in_prox_k = (agg_proxsqr < proxsqr_bound)
            in_prox_k || fail_at!("prox", cone_k, sqrt(proxsqr_k))
            # if the exact check factorized the Hessian, try the cheaper lower bound first
            # at later trials
            searcher.screen_cones[k] =
                hasproperty(cone_k, :hess_fact_updated) && cone_k.hess_fact_updated
        end
        searcher.cone_times[k] = time() - start_time
        in_prox_k || return false
    end

    searcher.prox = sqrt(agg_proxsqr)
    return true
end
