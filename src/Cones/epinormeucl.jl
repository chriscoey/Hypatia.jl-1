#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

"""
$(TYPEDEF)

Epigraph of Euclidean norm (AKA second-order) cone of dimension `dim`.

    $(FUNCTIONNAME){T}(dim::Int)
"""
mutable struct EpiNormEucl{T <: Real} <: Cone{T}
    dim::Int

    point::Vector{T}
    dual_point::Vector{T}
    grad::Vector{T}
    dder3::Vector{T}
    vec1::Vector{T}
    vec2::Vector{T}
    feas_updated::Bool
    grad_updated::Bool
    hess_updated::Bool
    inv_hess_updated::Bool
    is_feas::Bool
    hess::Symmetric{T, Matrix{T}}
    inv_hess::Symmetric{T, Matrix{T}}

    dist_lo::T
    compensated::Bool
    dist::T

    function EpiNormEucl{T}(dim::Int) where {T <: Real}
        @assert dim >= 2
        cone = new{T}()
        cone.dim = dim
        return cone
    end
end

use_dual_barrier(::EpiNormEucl) = false

function reset_data(cone::EpiNormEucl)
    return (
        cone.feas_updated =
            cone.grad_updated = cone.hess_updated = cone.inv_hess_updated = false
    )
end

use_sqrt_hess_oracles(::Int, cone::EpiNormEucl) = true

get_nu(cone::EpiNormEucl) = 2

function set_initial_point!(arr::AbstractVector, cone::EpiNormEucl{T}) where {T <: Real}
    arr .= 0
    arr[1] = sqrt(T(get_nu(cone)))
    return arr
end

# J is the Lorentz signature matrix. The rotated cone exchanges the first
# two entries before negating the tail. Keep the low word of x'Jd: both
# the dot product and the final rank-one update cancel on a weak direction.
@inline function lorentz_coordinate(x, i, rotated)
    i == 1 && return x[rotated ? 2 : 1]
    rotated && i == 2 && return x[1]
    return -x[i]
end

function lorentz_dot(x, y, rotated, signed)
    hi = lo = zero(eltype(x))
    @inbounds for i in 1:length(x)
        a = signed ? lorentz_coordinate(x, i, rotated) : x[i]
        p = a * y[i]
        total = hi + p
        delta = total - hi
        lo += ((hi - (total - delta)) + (p - delta)) + fma(a, y[i], -p)
        hi = total
    end
    total = hi + lo
    return total, (hi - total) + lo
end

function lorentz_products!(out, arr, cone, rotated, inverse)
    Base.mightalias(out, arr) && (arr = copy(arr))
    x, z, zl = cone.point, cone.dist, cone.dist_lo
    @views for j in axes(arr, 2)
        d = arr[:, j]
        r, rl = lorentz_dot(x, d, rotated, !inverse)
        for i in eachindex(d)
            a = inverse ? x[i] : lorentz_coordinate(x, i, rotated)
            b = lorentz_coordinate(d, i, rotated)
            p = r * a
            numerator = fma(-z, b, p) + (fma(r, a, -p) + fma(rl, a, -zl * b))
            out[i, j] = inverse ? numerator : (numerator / z) / z
        end
    end
    return out
end

# TODO refac with dual feas check
function update_feas(cone::EpiNormEucl{T}) where {T}
    @assert !cone.feas_updated
    u = cone.point[1]

    if u > eps(T)
        @views w = cone.point[2:end]
        cone.dist = (abs2(u) - sum(abs2, w)) / 2
        cone.compensated = T <: Union{Float32, Float64} && abs(cone.dist) <= sqrt(sqrt(eps(T))) * u^2
        if cone.compensated
            hi, lo = lorentz_dot(cone.point, cone.point, false, true)
            cone.dist, cone.dist_lo = hi / 2, lo / 2
        end
        cone.is_feas = (cone.dist > eps(T))
    else
        cone.is_feas = false
    end

    cone.feas_updated = true
    return cone.is_feas
end

function is_dual_feas(cone::EpiNormEucl{T}) where {T}
    u = cone.dual_point[1]

    if u > eps(T)
        w = view(cone.dual_point, 2:(cone.dim))
        @views dual_dist = abs2(u) - sum(abs2, cone.dual_point[2:end])
        return (dual_dist > 2 * eps(T))
    end

    return false
end

function update_grad(cone::EpiNormEucl)
    @assert cone.is_feas

    @. cone.grad = cone.point / cone.dist
    cone.grad[1] *= -1

    cone.grad_updated = true
    return cone.grad
end

function update_hess(cone::EpiNormEucl)
    @assert cone.grad_updated
    isdefined(cone, :hess) || alloc_hess!(cone)

    mul!(cone.hess.data, cone.grad, cone.grad')
    inv_dist = inv(cone.dist)
    @inbounds for j in eachindex(cone.grad)
        cone.hess[j, j] += inv_dist
    end
    cone.hess[1, 1] -= inv_dist + inv_dist

    cone.hess_updated = true
    return cone.hess
end

function update_inv_hess(cone::EpiNormEucl)
    @assert cone.is_feas
    isdefined(cone, :inv_hess) || alloc_inv_hess!(cone)

    mul!(cone.inv_hess.data, cone.point, cone.point')
    @inbounds for j in eachindex(cone.grad)
        cone.inv_hess[j, j] += cone.dist
    end
    cone.inv_hess[1, 1] -= cone.dist + cone.dist

    cone.inv_hess_updated = true
    return cone.inv_hess
end

function hess_prod!(prod::AbstractVecOrMat, arr::AbstractVecOrMat, cone::EpiNormEucl)
    @assert cone.is_feas
    cone.compensated && return lorentz_products!(prod, arr, cone, false, false)
    u = cone.point[1]
    w = @view cone.point[2:end]

    @inbounds for j in 1:size(prod, 2)
        uj = arr[1, j]
        wj = @view arr[2:end, j]
        ga = (dot(w, wj) - u * uj) / cone.dist
        prod[1, j] = -ga * u - uj
        @. @views prod[2:end, j] = ga * w + wj
    end
    @. prod ./= cone.dist

    return prod
end

function inv_hess_prod!(prod::AbstractVecOrMat, arr::AbstractVecOrMat, cone::EpiNormEucl)
    @assert cone.is_feas
    cone.compensated && return lorentz_products!(prod, arr, cone, false, true)

    @inbounds for j in 1:size(prod, 2)
        @views pa = dot(cone.point, arr[:, j])
        @. @views prod[:, j] = pa * cone.point
    end
    @. @views prod[1, :] -= cone.dist * arr[1, :]
    @. @views prod[2:end, :] += cone.dist * arr[2:end, :]

    return prod
end

function sqrt_hess_prod!(
    prod::AbstractVecOrMat{T},
    arr::AbstractVecOrMat{T},
    cone::EpiNormEucl{T},
) where {T <: Real}
    @assert cone.is_feas
    u = cone.point[1]
    w = @view cone.point[2:end]

    rt2 = sqrt(T(2))
    distrt2 = cone.dist * rt2
    rtdist = sqrt(cone.dist)
    urtdist = u + rtdist * rt2
    @inbounds for j in 1:size(arr, 2)
        uj = arr[1, j]
        @views wj = arr[2:end, j]
        dotwwj = dot(w, wj)
        prod[1, j] = (u * uj - dotwwj) / distrt2
        wmulj = (dotwwj / urtdist - uj) / distrt2
        @. @views prod[2:end, j] = w * wmulj + wj / rtdist
    end

    return prod
end

function inv_sqrt_hess_prod!(
    prod::AbstractVecOrMat{T},
    arr::AbstractVecOrMat{T},
    cone::EpiNormEucl{T},
) where {T <: Real}
    @assert cone.is_feas
    u = cone.point[1]
    w = @view cone.point[2:end]

    rt2 = sqrt(T(2))
    rtdist = sqrt(cone.dist)
    urtdist = u + rtdist * rt2
    @inbounds for j in 1:size(arr, 2)
        uj = arr[1, j]
        @views wj = arr[2:end, j]
        dotwwj = dot(w, wj)
        prod[1, j] = (u * uj + dotwwj) / rt2
        wmulj = (dotwwj / urtdist + uj) / rt2
        @. @views prod[2:end, j] = w * wmulj + wj * rtdist
    end

    return prod
end

function dder3(cone::EpiNormEucl{T}, dir::AbstractVector{T}) where {T}
    @assert cone.grad_updated
    u = cone.point[1]
    @views w = cone.point[2:end]
    @views r = dir[2:end]
    dder3 = cone.dder3
    @views rperp = dder3[2:end]

    # Jordan frame: eigenvalues u ± norm(w) along (1, ±w / norm(w));
    # at w = 0 any split of r is exact, so use the frame vector 0
    nw = norm(w)
    inw = (iszero(nw) ? nw : inv(nw))
    rpar = inw * dot(w, r)
    @. rperp = r - rpar * inw * w
    # project once more, else rperp's rounding error along w is amplified
    c = inw * dot(w, rperp)
    @. rperp -= c * inw * w
    l1 = u + nw
    (c_u, c_w, c_perp) =
        soc_frame_dder3(dir[1], rpar + c, sum(abs2, rperp), l1, 2 * cone.dist / l1)
    dder3[1] = c_u
    @. rperp = c_w * inw * w + c_perp * rperp

    return dder3
end

# dder3 of the second-order cone barrier -log(l1 * l2) in its Jordan frame, where
# l1 and l2 are the eigenvalues, p ± rpar are the direction's components along the
# two idempotents, and rperp2 is the squared norm of its remaining part rperp;
# returns the dder3 coefficients of (1, 0), (0, frame vector) and (0, rperp)
function soc_frame_dder3(p::T, rpar::T, rperp2::T, l1::T, l2::T) where {T <: Real}
    l12 = l1 * l2
    a1 = (p + rpar) / l1
    a2 = (p - rpar) / l2
    g2 = rperp2 / l12
    c1 = (abs2(a1) + g2) / l1
    c2 = (abs2(a2) + g2) / l2
    return (c1 + c2, c1 - c2, 2 * (a1 + a2) / l12)
end

pretty_name(cone::EpiNormEucl) = "Euclidean norm"
