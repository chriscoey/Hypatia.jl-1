#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

"""
$(TYPEDEF)

Epigraph of perspective function of halved squared Euclidean norm (AKA rotated
second-order) cone of dimension `dim`.

    $(FUNCTIONNAME){T}(dim::Int)
"""
mutable struct EpiPerSquare{T <: Real} <: Cone{T}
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
    sqrt_hess_prod_updated::Bool
    inv_sqrt_hess_prod_updated::Bool
    is_feas::Bool
    hess::Symmetric{T, Matrix{T}}
    inv_hess::Symmetric{T, Matrix{T}}

    dist_lo::T
    compensated::Bool
    dist::T
    rtdist::T
    denom::T
    sqrt_hess_vec::Vector{T}
    inv_sqrt_hess_vec::Vector{T}

    function EpiPerSquare{T}(dim::Int) where {T <: Real}
        @assert dim >= 3
        cone = new{T}()
        cone.dim = dim
        return cone
    end
end

use_dual_barrier(::EpiPerSquare) = false

function reset_data(cone::EpiPerSquare)
    return (
        cone.feas_updated =
            cone.grad_updated =
                cone.hess_updated =
                    cone.inv_hess_updated =
                        cone.sqrt_hess_prod_updated =
                            cone.inv_sqrt_hess_prod_updated = false
    )
end

use_sqrt_hess_oracles(::Int, cone::EpiPerSquare) = true

get_nu(cone::EpiPerSquare) = 2

function set_initial_point!(arr::AbstractVector, cone::EpiPerSquare)
    @views arr[1:2] .= 1
    @views arr[3:end] .= 0
    return arr
end

# TODO refac with dual feas check
function update_feas(cone::EpiPerSquare{T}) where {T}
    @assert !cone.feas_updated
    u = cone.point[1]
    v = cone.point[2]

    if u > eps(T) && v > eps(T)
        @views w = cone.point[3:end]
        cone.dist = u * v - sum(abs2, w) / 2
        cone.compensated = T <: Union{Float32, Float64} && abs(cone.dist) <= sqrt(sqrt(eps(T))) * u * v
        if cone.compensated
            hi, lo = lorentz_dot(cone.point, cone.point, true, true)
            cone.dist, cone.dist_lo = hi / 2, lo / 2
        end
        cone.is_feas = (cone.dist > eps(T))
    else
        cone.is_feas = false
    end

    cone.feas_updated = true
    return cone.is_feas
end

function is_dual_feas(cone::EpiPerSquare{T}) where {T}
    u = cone.dual_point[1]
    v = cone.dual_point[2]

    if u > eps(T) && v > eps(T)
        @views w = cone.dual_point[3:end]
        return (u * v - sum(abs2, w) / 2 > eps(T))
    end

    return false
end

function update_grad(cone::EpiPerSquare)
    @assert cone.is_feas

    @. cone.grad = cone.point / cone.dist
    g2 = cone.grad[2]
    cone.grad[2] = -cone.grad[1]
    cone.grad[1] = -g2

    cone.grad_updated = true
    return cone.grad
end

function update_hess(cone::EpiPerSquare)
    @assert cone.grad_updated
    isdefined(cone, :hess) || alloc_hess!(cone)
    H = cone.hess.data

    mul!(H, cone.grad, cone.grad')
    inv_dist = inv(cone.dist)
    @inbounds for j in 3:(cone.dim)
        H[j, j] += inv_dist
    end
    H[1, 2] -= inv_dist

    cone.hess_updated = true
    return cone.hess
end

function update_inv_hess(cone::EpiPerSquare)
    @assert cone.is_feas
    isdefined(cone, :inv_hess) || alloc_inv_hess!(cone)
    Hi = cone.inv_hess.data

    mul!(Hi, cone.point, cone.point')
    @inbounds for j in 3:(cone.dim)
        Hi[j, j] += cone.dist
    end
    Hi[1, 2] -= cone.dist

    cone.inv_hess_updated = true
    return cone.inv_hess
end

function hess_prod!(prod::AbstractVecOrMat, arr::AbstractVecOrMat, cone::EpiPerSquare)
    cone.compensated && return lorentz_products!(prod, arr, cone, true, false)
    u = cone.point[1]
    v = cone.point[2]
    w = @view cone.point[3:end]

    @inbounds for j in 1:size(prod, 2)
        uj = arr[1, j]
        vj = arr[2, j]
        @views wj = arr[3:end, j]
        ga = (dot(w, wj) - v * uj - u * vj) / cone.dist
        prod[1, j] = -ga * v - vj
        prod[2, j] = -ga * u - uj
        @. @views prod[3:end, j] = ga * w + wj
    end
    @. prod /= cone.dist

    return prod
end

function inv_hess_prod!(prod::AbstractVecOrMat, arr::AbstractVecOrMat, cone::EpiPerSquare)
    cone.compensated && return lorentz_products!(prod, arr, cone, true, true)
    @assert cone.is_feas

    @inbounds @views for j in 1:size(prod, 2)
        pa = dot(cone.point, arr[:, j])
        @. prod[:, j] = pa * cone.point
    end
    @. @views prod[1, :] -= cone.dist * arr[2, :]
    @. @views prod[2, :] -= cone.dist * arr[1, :]
    @. @views prod[3:end, :] += cone.dist * arr[3:end, :]

    return prod
end

function update_sqrt_hess_prod(cone::EpiPerSquare{T}) where {T}
    @assert cone.is_feas
    @assert !cone.sqrt_hess_prod_updated
    if !isdefined(cone, :sqrt_hess_vec)
        cone.sqrt_hess_vec = zeros(T, cone.dim)
    end

    rtdist = cone.rtdist = sqrt(cone.dist)
    cone.denom = 2 * rtdist + cone.point[1] + cone.point[2]
    vec = cone.sqrt_hess_vec
    @. @views vec[3:end] = cone.point[3:end] / rtdist
    vec[1] = -cone.point[2] / rtdist - 1
    vec[2] = -cone.point[1] / rtdist - 1

    cone.sqrt_hess_prod_updated = true
    return
end

function update_inv_sqrt_hess_prod(cone::EpiPerSquare{T}) where {T}
    @assert cone.is_feas
    @assert !cone.inv_sqrt_hess_prod_updated
    if !isdefined(cone, :inv_sqrt_hess_vec)
        cone.inv_sqrt_hess_vec = zeros(T, cone.dim)
    end

    rtdist = cone.rtdist = sqrt(cone.dist)
    cone.denom = 2 * rtdist + cone.point[1] + cone.point[2]
    vec = cone.inv_sqrt_hess_vec
    copyto!(vec, cone.point)
    vec[1:2] .+= rtdist

    cone.inv_sqrt_hess_prod_updated = true
    return
end

function sqrt_hess_prod!(
    prod::AbstractVecOrMat{T},
    arr::AbstractVecOrMat{T},
    cone::EpiPerSquare{T},
) where {T <: Real}
    if !cone.sqrt_hess_prod_updated
        update_sqrt_hess_prod(cone)
    end
    vec = cone.sqrt_hess_vec
    rtdist = cone.rtdist

    @inbounds @views for j in 1:size(arr, 2)
        dotj = dot(vec, arr[:, j]) / cone.denom
        @. prod[:, j] = dotj * vec
    end
    @. @views prod[1, :] -= arr[2, :] / rtdist
    @. @views prod[2, :] -= arr[1, :] / rtdist
    @. @views prod[3:end, :] += arr[3:end, :] / rtdist

    return prod
end

function inv_sqrt_hess_prod!(
    prod::AbstractVecOrMat{T},
    arr::AbstractVecOrMat{T},
    cone::EpiPerSquare{T},
) where {T <: Real}
    if !cone.inv_sqrt_hess_prod_updated
        update_inv_sqrt_hess_prod(cone)
    end
    vec = cone.inv_sqrt_hess_vec
    rtdist = cone.rtdist

    @inbounds @views for j in 1:size(arr, 2)
        dotj = dot(vec, arr[:, j]) / cone.denom
        @. prod[:, j] = dotj * vec
    end
    @. @views prod[1, :] -= arr[2, :] * rtdist
    @. @views prod[2, :] -= arr[1, :] * rtdist
    @. @views prod[3:end, :] += arr[3:end, :] * rtdist

    return prod
end

function dder3(cone::EpiPerSquare{T}, dir::AbstractVector{T}) where {T}
    @assert cone.grad_updated
    rt2 = sqrt(T(2))
    point = cone.point
    @views w = point[3:end]
    @views r = dir[3:end]
    dder3 = cone.dder3
    @views rperp = dder3[3:end]

    # with t = (u + v) / rt2 and s = (u - v) / rt2, (t, s, w) is in the second-order
    # cone, with eigenvalues t ± norm((s, w)); use its dder3 as for EpiNormEucl
    s = (point[1] - point[2]) / rt2
    r_s = (dir[1] - dir[2]) / rt2
    ny = hypot(s, norm(w))
    iny = (iszero(ny) ? ny : inv(ny))
    rpar = iny * (s * r_s + dot(w, r))
    rperp_s = r_s - rpar * iny * s
    @. rperp = r - rpar * iny * w
    c = iny * (s * rperp_s + dot(w, rperp))
    rperp_s -= c * iny * s
    @. rperp -= c * iny * w
    l1 = (point[1] + point[2]) / rt2 + ny
    rperp2 = abs2(rperp_s) + sum(abs2, rperp)
    (c_t, c_y, c_perp) =
        soc_frame_dder3((dir[1] + dir[2]) / rt2, rpar + c, rperp2, l1, 2 * cone.dist / l1)
    c_s = c_y * iny * s + c_perp * rperp_s
    dder3[1] = (c_t + c_s) / rt2
    dder3[2] = (c_t - c_s) / rt2
    @. rperp = c_y * iny * w + c_perp * rperp

    return dder3
end

pretty_name(cone::EpiPerSquare) = "halved squared Euclidean norm"
