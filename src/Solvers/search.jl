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

    while sched <= length(searcher.alpha_sched)
        alpha = searcher.alpha_sched[sched]
        # update ztsk only in stepper.temp
        update_stepper_points(alpha, point, stepper, true)

        # NOTE updates cone points and grad
        if check_cone_points(model, stepper)
            searcher.prev_sched = sched
            return alpha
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
    (min(cand.tau[], cand.kap[], taukap) < eps(T)) && return false

    for k in eachindex(cones)
        szk[k] = dot(cand.primal_views[k], cand.dual_views[k])
        (szk[k] < eps(T)) && return false
    end
    mu = (sum(szk) + taukap) / searcher.nup1
    (mu < eps(T)) && return false

    beta = T(ONESIDED_BETA[])
    onesided = !isnan(beta)
    c_min = (onesided ? max(min_prox, beta) : min_prox)

    taukap_rel = taukap / mu
    (taukap_rel < c_min) && return false
    taukap_proxsqr = abs2(taukap_rel - 1)
    (!onesided && taukap_proxsqr > proxsqr_bound) && return false

    for k in eachindex(cones)
        nu_k = Cones.get_nu(cones[k])
        sz_rel_k = szk[k] / (mu * nu_k)
        (sz_rel_k < c_min) && return false
        (!onesided && nu_k * abs2(sz_rel_k - 1) > proxsqr_bound) && return false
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
        if Cones.is_feas(cone_k) &&
           Cones.is_dual_feas(cone_k) &&
           !(searcher.screen_cones[k] && screen_fails(cone_k, k, agg_proxsqr, irtmu, mu, searcher)) &&
           Cones.check_numerics(cone_k)
            proxsqr_k = Cones.get_proxsqr(cone_k, irtmu, use_max_prox)
            agg_proxsqr = aggfun(agg_proxsqr, proxsqr_k)
            in_prox_k = if onesided
                in_onesided(cone_k, szk[k] / (mu * Cones.get_nu(cone_k)), proxsqr_k, irtmu, beta)
            else
                (agg_proxsqr < proxsqr_bound)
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
