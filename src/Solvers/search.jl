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

    szk::Vector{T}
    nus::Vector{T}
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
    ) where {T <: Real}
        cones = model.cones
        searcher = new{T}()
        searcher.min_prox = min_prox
        searcher.prox_bound = prox_bound
        searcher.use_max_prox = use_max_prox
        searcher.alpha_sched = alpha_schedule(T)
        searcher.szk = zeros(T, length(cones))
        searcher.nus = T[Cones.get_nu(cone_k) for cone_k in cones]
        searcher.nup1 = T(model.nu + 1)
        searcher.cone_times = zeros(length(cones))
        searcher.cone_order = collect(1:length(cones))
        searcher.screen_cones = fill(false, length(cones))
        searcher.prev_sched = 1
        searcher.prox = zero(T)
        return searcher
    end
end

# the step lengths to try, from long to short: a step reduces the residuals by a factor
# 1 - alpha, and the logarithms of successive factors have a constant ratio
function alpha_schedule(T::Type{<:Real})
    (max_alpha, min_alpha, ratio) = (T(0.9999), T(0.0005), T(0.75))
    max_log = log1p(-max_alpha)
    num_steps = 1 + floor(Int, log(ratio, log1p(-min_alpha) / max_log))
    return T[-expm1(ratio^i * max_log) for i in 0:(num_steps - 1)]
end

# return the first step length in the schedule, from index sched, for which the point is
# acceptable, or zero if there is none
function search_alpha(
    point::Point{T},
    model::Models.Model{T},
    stepper::Stepper{T};
    sched::Int = start_sched(stepper),
) where {T <: Real}
    searcher = stepper.searcher

    for i in sched:length(searcher.alpha_sched)
        alpha = searcher.alpha_sched[i]
        # update ztsk only in stepper.temp
        update_stepper_points(alpha, point, stepper, true)

        # NOTE updates cone points and grad
        if check_cone_points(model, stepper)
            searcher.prev_sched = i
            return alpha
        end
    end

    return zero(T)
end

# index in the schedule of the first step length to try
start_sched(stepper::Stepper) = 1

function check_cone_points(model::Models.Model{T}, stepper::Stepper{T};) where {T <: Real}
    searcher = stepper.searcher
    cand = stepper.temp
    szk = searcher.szk
    cones = model.cones
    min_prox = searcher.min_prox
    proxsqr_bound = abs2(searcher.prox_bound)

    taukap = cand.tau[] * cand.kap[]
    (min(cand.tau[], cand.kap[], taukap) > 0) || return false

    for k in eachindex(cones)
        szk[k] = dot(cand.primal_views[k], cand.dual_views[k])
        (szk[k] > 0) || return false
    end
    mu = (sum(szk) + taukap) / searcher.nup1
    # used in the directions
    (0 < mu / cand.tau[] / cand.tau[] < Inf) || return false

    taukap_rel = taukap / mu
    (taukap_rel < min_prox) && return false
    taukap_proxsqr = abs2(taukap_rel - 1)
    (taukap_proxsqr > proxsqr_bound) && return false

    for k in eachindex(cones)
        nu_k = searcher.nus[k]
        sz_rel_k = szk[k] / (mu * nu_k)
        if (sz_rel_k < min_prox) || (nu_k * abs2(sz_rel_k - 1) > proxsqr_bound)
            return false
        end
    end

    # order the cones by how long it takes to check proximity condition and
    # iterate in that order, to improve efficiency; the measured times vary, so keep
    # the order fixed if it affects the result, through the rounding of a sum
    cone_order = searcher.cone_order
    if searcher.use_max_prox
        sortperm!(cone_order, searcher.cone_times, initialized = true)
    end

    irtmu = inv(sqrt(mu))
    agg_proxsqr = taukap_proxsqr

    for k in cone_order
        start_time = time()
        (in_prox_k, agg_proxsqr) =
            check_cone_prox(cones[k], k, cand, searcher, irtmu, agg_proxsqr)::Tuple{Bool, T}
        searcher.cone_times[k] = time() - start_time
        in_prox_k || return false
    end

    searcher.prox = sqrt(agg_proxsqr)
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
    agg_proxsqr::T,
) where {T <: Real}
    use_max_prox = searcher.use_max_prox
    proxsqr_bound = abs2(searcher.prox_bound)
    aggfun = (use_max_prox ? max : +)

    Cones.load_point(cone_k, cand.primal_views[k], irtmu)
    Cones.load_dual_point(cone_k, cand.dual_views[k])
    Cones.reset_data(cone_k)

    in_prox_k = false
    if Cones.is_feas(cone_k) &&
       Cones.is_dual_feas(cone_k) &&
       !(
           searcher.screen_cones[k] &&
           aggfun(agg_proxsqr, Cones.proxsqr_lower_bound(cone_k, irtmu)) >= proxsqr_bound
       ) &&
       Cones.check_numerics(cone_k)
        proxsqr_k = Cones.get_proxsqr(cone_k, irtmu, use_max_prox)
        agg_proxsqr = T(aggfun(agg_proxsqr, proxsqr_k))
        in_prox_k = (agg_proxsqr < proxsqr_bound)
        # if the exact check factorized the Hessian, try the cheaper lower bound first
        # at later trials
        searcher.screen_cones[k] =
            hasproperty(cone_k, :hess_fact_updated) && cone_k.hess_fact_updated
    end
    return (in_prox_k, agg_proxsqr)
end
