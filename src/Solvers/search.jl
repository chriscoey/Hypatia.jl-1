#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
step distance search helpers for s,z
=#

mutable struct StepSearcher{T <: Real}
    min_prox::T
    prox_bound::T
    use_max_prox::Bool
    alpha_sched::Vector{T}
    rule::Symbol # max, maxrow, sum or phi
    search::Symbol # sched, geo, bisect or warm
    ratio::T
    alpha_top::T
    guar::Bool # one fallback, the short step with a guarantee, instead of three
    stop::Symbol # old, or half: slow if the improvement is below half of the step length
    fallback::Bool
    wide::Bool # fall back to the short step from the last iterate with a sum below 1/4
    once::Bool # after going back, keep the sum below 1/4 for the rest of the solve
    inject::Int # reject the main search in every such iteration, to test the fallback
    safe::Vector{Vector{T}}
    restores::Int
    steps::Int
    # accept only if mu (:mu), or the square of the residual factor over mu (:rel), falls by at
    # least half of the step length
    gate::Symbol
    mu_now::T
    alpha_now::T
    gate_rejects::Int
    damp::T # centring part (1 - alpha) / (1 + damp * D) for the current distance D

    szk::Vector{T}
    nus::Vector{T}
    nup1::T
    cone_times::Vector{Float64}
    cone_order::Vector{Int}
    screen_cones::Vector{Bool}
    prev_sched::Int
    prox::T

    # counters of this study
    log_alpha::T
    trials::Int
    cone_checks::Int
    exact_checks::Int
    reasons::Vector{Int}
    d_sum::T
    d_max::T
    d_now::T
    mu_cand::T
    log::Vector{Any}

    function StepSearcher{T}(
        model::Models.Model{T};
        min_prox::T = T(0.01),
        prox_bound::T = T(0.99),
        use_max_prox::Bool = true,
        alpha_sched::Vector{T} = default_alpha_sched(T),
        rule::Symbol = (use_max_prox ? :max : :sum),
        search::Symbol = :sched,
        ratio::Real = 0.75,
        alpha_top::T = T(0.9999),
        damp::Real = 0,
        guar::Bool = false,
        wide::Bool = false,
        inject::Int = 0,
        once::Bool = false,
        gate::Symbol = :none,
        stop::Symbol = :old,
    ) where {T <: Real}
        cones = model.cones
        searcher = new{T}()
        searcher.min_prox = min_prox
        searcher.prox_bound = prox_bound
        searcher.use_max_prox = (rule in (:max, :maxrow))
        searcher.alpha_sched = alpha_sched
        searcher.rule = rule
        searcher.search = search
        searcher.ratio = T(ratio)
        searcher.alpha_top = alpha_top
        searcher.damp = T(damp)
        searcher.guar = guar
        searcher.stop = stop
        searcher.fallback = false
        searcher.wide = wide
        searcher.inject = inject
        searcher.once = once
        searcher.safe = Vector{T}[]
        searcher.restores = searcher.steps = 0
        searcher.gate = gate
        searcher.mu_now = searcher.alpha_now = zero(T)
        searcher.gate_rejects = 0
        searcher.szk = zeros(T, length(cones))
        searcher.nus = T[Cones.get_nu(cone_k) for cone_k in cones]
        searcher.nup1 = T(model.nu + 1)
        searcher.cone_times = zeros(length(cones))
        searcher.cone_order = collect(1:length(cones))
        searcher.screen_cones = fill(false, length(cones))
        searcher.prev_sched = 0
        searcher.prox = zero(T)
        searcher.log_alpha = zero(T)
        searcher.trials = searcher.cone_checks = searcher.exact_checks = 0
        searcher.reasons = zeros(Int, 9)
        searcher.d_sum = searcher.d_max = searcher.mu_cand = searcher.d_now = zero(T)
        searcher.log = Any[]
        return searcher
    end
end

function default_alpha_sched(T::Type{<:Real})
    return T[
        0.9999, 0.999, 0.99, 0.97, 0.95, 0.9, 0.85, 0.8, 0.7,
        0.6, 0.5, 0.3, 0.1, 0.05, 0.01, 0.005, 0.001, 0.0005,
    ]
end

# whether the point for step alpha is accepted
function try_alpha(alpha::T, point::Point{T}, model::Models.Model{T}, stepper) where {T <: Real}
    update_stepper_points(alpha, point, stepper, true)
    stepper.searcher.trials += 1
    stepper.searcher.alpha_now = alpha
    return check_cone_points(model, stepper)
end

# step lengths with -log(1 - alpha) in a geometric sequence
alpha_of(g::T) where {T <: Real} = -expm1(-g)

# smallest step tried on the combined curve; for the centring curve the theory gives
# (1 - d) / (d (2 - d)) for the current distance d
function min_alpha(stepper::Stepper{T}) where {T <: Real}
    searcher = stepper.searcher
    if hasproperty(stepper, :cent_only) && stepper.cent_only
        d = searcher.d_now
        d < T(0.5) && return T(0.5)
        d < 1 && return searcher.ratio * (1 - d) / (d * (2 - d))
    end
    return inv(10 * sqrt(searcher.nup1))
end

function search_alpha(
    point::Point{T},
    model::Models.Model{T},
    stepper::Stepper{T};
    sched::Int = start_sched(stepper, stepper.searcher),
) where {T <: Real}
    searcher = stepper.searcher
    if searcher.search == :sched
        while sched <= length(searcher.alpha_sched)
            alpha = searcher.alpha_sched[sched]
            if try_alpha(alpha, point, model, stepper)
                searcher.prev_sched = sched
                return alpha
            end
            sched += 1
        end
        searcher.prev_sched = sched
        return zero(T)
    end

    ok(g) = try_alpha(alpha_of(g), point, model, stepper)
    r = searcher.ratio
    g_top = -log1p(-searcher.alpha_top)
    g_min = -log1p(-min_alpha(stepper))
    is_comb = !(hasproperty(stepper, :cent_only) && stepper.cent_only)
    g = g_top
    if searcher.search == :warm && is_comb && searcher.log_alpha > 0
        g = min(g_top, searcher.log_alpha / r)
    end
    if searcher.search in (:shift, :merit) && is_comb && searcher.log_alpha > 0
        g = min(g_top, searcher.log_alpha / r / r)
    end
    g_bad = zero(T)
    accepted = ok(g)
    if accepted && searcher.search == :warm
        while g < g_top
            g_next = min(g_top, g / r)
            if ok(g_next)
                g = g_next
            else
                ok(g) || return zero(T) # load the accepted point again
                break
            end
        end
    end
    while !accepted
        g_bad = g
        g *= r
        g < g_min && return zero(T)
        accepted = ok(g)
    end
    if searcher.search == :bisect && g_bad > 0
        last_ok = true
        for _ in 1:10
            g_mid = (g + g_bad) / 2
            last_ok = ok(g_mid)
            last_ok ? (g = g_mid) : (g_bad = g_mid)
        end
        last_ok || ok(g) || return zero(T)
    end
    if searcher.search == :merit
        # largest progress per iteration, if one more iteration is needed for each unit of the
        # sum of -d_k - log(1 - d_k)
        omega = searcher.prox^2 / 2
        while omega > (1 - r) / r
            g_next = r * g
            merit = g / (1 + omega)
            if g_next >= g_min && ok(g_next) && g_next / (1 + searcher.prox^2 / 2) > merit
                g = g_next
                omega = searcher.prox^2 / 2
            else
                ok(g) || return zero(T)
                break
            end
        end
    end
    is_comb && (searcher.log_alpha = g)
    return alpha_of(g)
end

# fallback starts at first alpha in schedule
start_sched(stepper::Stepper, searcher::StepSearcher) = 1

function reject(searcher::StepSearcher, i::Int)
    searcher.reasons[i] += 1
    return false
end

function check_cone_points(model::Models.Model{T}, stepper::Stepper{T};) where {T <: Real}
    searcher = stepper.searcher
    cand = stepper.temp
    szk = searcher.szk
    cones = model.cones
    min_prox = searcher.min_prox
    bound = abs2(searcher.prox_bound)
    rule = searcher.rule

    taukap = cand.tau[] * cand.kap[]
    (min(cand.tau[], cand.kap[], taukap) > 0) || return reject(searcher, 1)

    for k in eachindex(cones)
        szk[k] = dot(cand.primal_views[k], cand.dual_views[k])
        (szk[k] > 0) || return reject(searcher, 2)
    end
    mu = (sum(szk) + taukap) / searcher.nup1
    alpha = searcher.alpha_now
    if searcher.mu_now > 0 && !searcher.fallback && (
        (searcher.gate == :mu && mu > (1 - alpha / 2) * searcher.mu_now) ||
        (searcher.gate == :rel && mu * (1 - alpha / 2) < abs2(1 - alpha) * searcher.mu_now)
    )
        searcher.gate_rejects += 1
        return false
    end
    # used in the directions
    (0 < mu / cand.tau[] / cand.tau[] < Inf) || return reject(searcher, 1)

    # a distance d_k counts as d_k^2, or as 2 (-d_k - log(1 - d_k)), which is about d_k^2, for phi
    count(dsqr::T) = (rule != :phi ? dsqr : dsqr >= 1 ? T(Inf) : -2 * (sqrt(dsqr) + log1p(-sqrt(dsqr))))
    rule == :phi && (bound = 2 * (searcher.prox_bound == T(0.99) ? one(T) : searcher.prox_bound))

    taukap_rel = taukap / mu
    taukap_sqr = abs2(taukap_rel - 1)
    (rule in (:max, :maxrow)) && (taukap_rel < min_prox) && return reject(searcher, 3)
    total = count(taukap_sqr)
    (total > bound) && return reject(searcher, 4)

    lower(k) = begin
        rel = szk[k] / (mu * searcher.nus[k]) - 1
        # for phi, the rows of a nonnegative cone count separately, and count is superadditive in d^2
        # only for one row, so use the convexity of count over nu rows with equal deviations
        (rule == :phi && cones[k] isa Cones.Nonnegative) ? searcher.nus[k] * count(abs2(rel)) :
        (rule == :maxrow && cones[k] isa Cones.Nonnegative) ? abs2(rel) :
        count(searcher.nus[k] * abs2(rel))
    end
    is_max = searcher.use_max_prox
    for k in eachindex(cones)
        if is_max
            (szk[k] / (mu * searcher.nus[k]) < min_prox) && return reject(searcher, 3)
            (lower(k) > bound) && return reject(searcher, 4)
        else
            total += lower(k)
        end
    end
    (!is_max && total > bound) && return reject(searcher, 4)

    cone_order = searcher.cone_order
    if rule == :max
        sortperm!(cone_order, searcher.cone_times, initialized = true)
    end

    irtmu = inv(sqrt(mu))
    agg = total
    for k in cone_order
        start_time = time()
        other = (is_max ? agg : agg - lower(k))
        (in_prox_k, agg) =
            check_cone_prox(cones[k], k, cand, searcher, irtmu, other, bound, count)::Tuple{Bool, T}
        searcher.cone_times[k] = time() - start_time
        in_prox_k || return false
    end

    searcher.prox = sqrt(abs(agg))

    # distances of the accepted point, only for the log
    sum_sqr = max_sqr = taukap_sqr
    for (k, cone_k) in enumerate(cones)
        sum_sqr += Cones.get_proxsqr(cone_k, irtmu, false)
        max_sqr = max(max_sqr, Cones.get_proxsqr(cone_k, irtmu, true))
    end
    searcher.d_sum = sqrt(sum_sqr)
    searcher.d_max = sqrt(max_sqr)
    searcher.mu_cand = mu
    return true
end

# load the candidate point into cone k and add its proximity to the aggregate, a
# separate method so that the cone has a concrete type
function check_cone_prox(
    cone_k::Cones.Cone{T},
    k::Int,
    cand::Point{T},
    searcher::StepSearcher{T},
    irtmu::T,
    agg::T,
    bound::T,
    count::F,
) where {T <: Real, F}
    is_max = searcher.use_max_prox
    aggfun = (is_max ? max : +)
    searcher.cone_checks += 1

    Cones.load_point(cone_k, cand.primal_views[k], irtmu)
    Cones.load_dual_point(cone_k, cand.dual_views[k])
    Cones.reset_data(cone_k)

    Cones.is_feas(cone_k) || return (reject(searcher, 5), agg)
    Cones.is_dual_feas(cone_k) || return (reject(searcher, 6), agg)
    if searcher.screen_cones[k] &&
       aggfun(agg, count(Cones.proxsqr_lower_bound(cone_k, irtmu))) >= bound
        return (reject(searcher, 7), agg)
    end
    searcher.exact_checks += 1
    Cones.check_numerics(cone_k) || return (reject(searcher, 8), agg)
    if cone_k isa Cones.Nonnegative && !is_max
        value = sum(count(abs2(si * zi * irtmu - 1)) for (si, zi) in zip(cone_k.point, cone_k.dual_point))
    else
        value = count(Cones.get_proxsqr(cone_k, irtmu, is_max))
    end
    agg = T(aggfun(agg, value))
    # if the exact check factorized the Hessian, try the cheaper lower bound first
    # at later trials
    searcher.screen_cones[k] =
        hasproperty(cone_k, :hess_fact_updated) && cone_k.hess_fact_updated
    (agg < bound) || return (reject(searcher, 9), agg)
    return (true, agg)
end
