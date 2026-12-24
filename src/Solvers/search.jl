#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
step distance search helpers for s,z
=#

# bound on the proximity of every cone: the primal and dual points are interior if it is below 1,
# but for a proximity d near 1, a centering step is known to help only up to a length of about
# 1 - d, which must not be shorter than the shortest step to try
const PROX_BOUND = 0.99

mutable struct StepSearcher{T <: Real}
    alpha_sched::Vector{T}

    szk::Vector{T}
    nus::Vector{T}
    nup1::T
    screen_cones::Vector{Bool}
    prev_sched::Int
    prox::T

    function StepSearcher{T}(model::Models.Model{T}) where {T <: Real}
        cones = model.cones
        searcher = new{T}()
        searcher.alpha_sched = alpha_schedule(T)
        searcher.szk = zeros(T, length(cones))
        searcher.nus = T[Cones.get_nu(cone_k) for cone_k in cones]
        searcher.nup1 = T(model.nu + 1)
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

    taukap = cand.tau[] * cand.kap[]
    (min(cand.tau[], cand.kap[], taukap) > 0) || return false

    for k in eachindex(cones)
        szk[k] = dot(cand.primal_views[k], cand.dual_views[k])
        (szk[k] > 0) || return false
    end
    mu = (sum(szk) + taukap) / searcher.nup1
    # used in the directions
    (0 < mu / cand.tau[] / cand.tau[] < Inf) || return false

    proxsqr_bound = abs2(T(PROX_BOUND))
    proxsqr = abs2(taukap / mu - 1)
    (proxsqr < proxsqr_bound) || return false

    # cheap lower bounds on the proximities; for a nonnegative cone, this is a lower bound on the
    # sum over the rows, so it is stricter than the check of the largest one below
    for k in eachindex(cones)
        nu_k = searcher.nus[k]
        (nu_k * abs2(szk[k] / (mu * nu_k) - 1) < proxsqr_bound) || return false
    end

    irtmu = inv(sqrt(mu))
    for k in eachindex(cones)
        proxsqr_k = check_cone_prox(cones[k], k, cand, searcher, irtmu)::T
        (proxsqr_k < proxsqr_bound) || return false
        proxsqr = max(proxsqr, proxsqr_k)
    end

    searcher.prox = sqrt(proxsqr)
    return true
end

# load the candidate point into cone k and return its squared proximity, or infinity if the
# point is rejected before that is computed, a separate method so that the cone has a concrete type
function check_cone_prox(
    cone_k::Cones.Cone{T},
    k::Int,
    cand::Point{T},
    searcher::StepSearcher{T},
    irtmu::T,
) where {T <: Real}
    Cones.load_point(cone_k, cand.primal_views[k], irtmu)
    Cones.load_dual_point(cone_k, cand.dual_views[k])
    Cones.reset_data(cone_k)

    (Cones.is_feas(cone_k) && Cones.is_dual_feas(cone_k)) || return T(Inf)
    if searcher.screen_cones[k] &&
       Cones.proxsqr_lower_bound(cone_k, irtmu) >= abs2(T(PROX_BOUND))
        return T(Inf)
    end
    Cones.check_numerics(cone_k) || return T(Inf)
    proxsqr_k = Cones.get_proxsqr(cone_k, irtmu)
    # if the exact check factorized the Hessian, try the cheaper lower bound first at later trials
    searcher.screen_cones[k] =
        hasproperty(cone_k, :hess_fact_updated) && cone_k.hess_fact_updated
    return proxsqr_k
end
