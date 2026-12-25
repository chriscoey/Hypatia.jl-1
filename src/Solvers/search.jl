#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
step distance search helpers for s,z
=#

# A point is near the path if the sum over the cones of r / (1 - r) is at most their number, where
# r is the squared proximity of a cone. Then every r is below 1, so the primal and dual points are
# interior.
path_val(r::Real) = (r < 1 ? r / (1 - r) : typeof(r)(Inf))

mutable struct StepSearcher{T <: Real}
    alpha_sched::Vector{T}

    nus::Vector{T}
    screen_cones::Vector{Bool}
    prev_sched::Int
    prox::T
    # squared proximities of the cones at the point, and of tau and kappa
    proxsqrs::Vector{T}
    taukap_proxsqr::T
    num_factors::Int

    function StepSearcher{T}(model::Models.Model{T}) where {T <: Real}
        cones = model.cones
        searcher = new{T}()
        searcher.alpha_sched = alpha_schedule(T)
        searcher.nus = T[Cones.get_nu(cone_k) for cone_k in cones]
        searcher.screen_cones = fill(false, length(cones))
        searcher.prev_sched = 1
        searcher.prox = zero(T)
        searcher.proxsqrs = zeros(T, length(cones))
        searcher.taukap_proxsqr = 0
        searcher.num_factors = 1 + sum(num_factors, cones, init = 0)
        return searcher
    end
end

# the step lengths to try, from long to short: a step reduces the residuals by a factor
# 1 - alpha, and the logarithms of successive factors have a constant ratio
function alpha_schedule(T::Type{<:Real})
    (max_alpha, min_alpha, ratio) = (T(0.9999), eps(T), T(0.75))
    max_log = log1p(-max_alpha)
    num_steps = 1 + floor(Int, log(ratio, log1p(-min_alpha) / max_log))
    return T[-expm1(ratio^i * max_log) for i in 0:(num_steps - 1)]
end

# return a step length in the schedule for which the point is acceptable but not for the next longer
# one, or zero if there is none. The search goes from long to short lengths, and if the first one is
# acceptable, it starts again with longer ones
function search_alpha(
    point::Point{T},
    model::Models.Model{T},
    stepper::Stepper{T},
) where {T <: Real}
    searcher = stepper.searcher
    # update only ztsk, in stepper.temp, and the points and gradients of the cones
    function is_acceptable_sched(i::Int)
        alpha = searcher.alpha_sched[i]
        update_stepper_points(alpha, point, stepper, true)
        return is_acceptable(model, stepper, alpha)
    end

    sched = start_sched(stepper)
    num_longer = 2
    while true
        i = findnext(is_acceptable_sched, eachindex(searcher.alpha_sched), sched)
        isnothing(i) && return zero(T)
        if i > sched || sched == 1
            searcher.prev_sched = i
            return searcher.alpha_sched[i]
        end
        num_longer *= 2
        sched = max(1, sched - num_longer)
    end
end

# index in the schedule of the first step length to try
start_sched(stepper::Stepper) = 1

# whether the candidate point is near the path at its own mu
function is_acceptable(model::Models.Model{T}, stepper::Stepper{T}, ::T) where {T <: Real}
    cand = stepper.temp
    mu = (dot(cand.z, cand.s) + cand.tau[] * cand.kap[]) / T(model.nu + 1)
    return is_near_path(model, stepper, mu)
end

# the nonnegative cone is a product of half-lines
num_factors(cone::Cones.Nonnegative) = Cones.dimension(cone)
num_factors(::Cones.Cone) = 1

function is_near_path(
    model::Models.Model{T},
    stepper::Stepper{T},
    path_mu::T,
) where {T <: Real}
    searcher = stepper.searcher
    cand = stepper.temp
    (; proxsqrs, nus) = searcher
    cones = model.cones
    (min(cand.tau[], cand.kap[], path_mu) > 0) || return false
    (path_mu / cand.tau[] / cand.tau[] < Inf) || return false
    bound = T(searcher.num_factors)

    taukap_proxsqr = abs2(cand.tau[] * cand.kap[] / path_mu - 1)
    total = path_val(taukap_proxsqr)
    # cheap lower bounds of all cones first, which are then replaced one by one
    for k in eachindex(cones)
        szk = dot(cand.primal_views[k], cand.dual_views[k])
        (szk > 0) || return false
        proxsqrs[k] = nus[k] * abs2(szk / (path_mu * nus[k]) - 1)
        # for a nonnegative cone, this bounds the sum over the rows
        if !(cones[k] isa Cones.Nonnegative)
            total += path_val(proxsqrs[k])
        end
    end
    (total <= bound) || return false

    irtmu = inv(sqrt(path_mu))
    for k in eachindex(cones)
        cones[k] isa Cones.Nonnegative || (total -= path_val(proxsqrs[k]))
        # the largest squared proximity that the values of the other cones leave for this one
        max_r_k = (bound - total) / (1 + bound - total)
        (proxsqr_k, val_k) =
            cone_path_val(cones[k], k, cand, searcher, irtmu, max_r_k)::Tuple{T, T}
        total += val_k
        (total <= bound) || return false
        proxsqrs[k] = proxsqr_k
    end

    searcher.taukap_proxsqr = taukap_proxsqr
    searcher.prox = sqrt(max(taukap_proxsqr, maximum(proxsqrs, init = zero(T))))
    return true
end

# squared proximity of the cone, the largest one for a product, and the sum of the path values
function cone_path_val(
    cone_k::Cones.Cone{T},
    k::Int,
    cand::Point{T},
    searcher::StepSearcher{T},
    irtmu::T,
    max_proxsqr::T,
) where {T <: Real}
    proxsqr_k = check_cone_prox(cone_k, k, cand, searcher, irtmu, max_proxsqr)
    cone_k isa Cones.Nonnegative || return (proxsqr_k, path_val(proxsqr_k))
    (proxsqr_k < 1) || return (proxsqr_k, T(Inf))
    val_k = zero(T)
    for (s_i, z_i) in zip(cand.primal_views[k], cand.dual_views[k])
        val_k += path_val(abs2(s_i * z_i * irtmu^2 - 1))
    end
    return (proxsqr_k, val_k)
end

# load the candidate point into cone k and return its squared proximity, or infinity if the
# point is rejected before that is computed, a separate method so that the cone has a concrete type
function check_cone_prox(
    cone_k::Cones.Cone{T},
    k::Int,
    cand::Point{T},
    searcher::StepSearcher{T},
    irtmu::T,
    max_proxsqr::T,
) where {T <: Real}
    Cones.load_point(cone_k, cand.primal_views[k], irtmu)
    Cones.load_dual_point(cone_k, cand.dual_views[k])
    Cones.reset_data(cone_k)

    (Cones.is_feas(cone_k) && Cones.is_dual_feas(cone_k)) || return T(Inf)
    if searcher.screen_cones[k] && Cones.proxsqr_lower_bound(cone_k, irtmu) > max_proxsqr
        return T(Inf)
    end
    Cones.check_numerics(cone_k) || return T(Inf)
    proxsqr_k = Cones.get_proxsqr(cone_k, irtmu)
    # if the exact check factorized the Hessian, try the cheaper lower bound first at later trials
    searcher.screen_cones[k] =
        hasproperty(cone_k, :hess_fact_updated) && cone_k.hess_fact_updated
    return proxsqr_k
end
