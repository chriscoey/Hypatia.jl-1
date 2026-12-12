#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

"""
$(TYPEDEF)

A cone of squares on a Jordan algebra.
"""
abstract type ConeOfSquares{T <: Real} end

# a cache for a cone of squares implementation
abstract type CSqrCache{T <: Real} end

"""
$(TYPEDEF)

A univariate convex function defined on positive reals.
"""
abstract type SepSpectralFun end

"""
$(TYPEDEF)

Epigraph of perspective function of a convex separable spectral function `h`
over a cone of squares `Q` on a Jordan algebra with rank `d`.

    $(FUNCTIONNAME){Q, T}(h::Hypatia.Cones.SepSpectralFun, d::Int, use_dual::Bool = false)
"""
mutable struct EpiPerSepSpectral{Q <: ConeOfSquares, T <: Real} <: Cone{T}
    h::SepSpectralFun
    use_dual_barrier::Bool
    d::Int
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
    hess_aux_updated::Bool
    inv_hess_aux_updated::Bool
    dder3_aux_updated::Bool
    hess_fact_updated::Bool
    is_feas::Bool
    hess::Symmetric{T, Matrix{T}}
    inv_hess::Symmetric{T, Matrix{T}}
    hess_fact_mat::Symmetric{T, Matrix{T}}
    hess_fact::Factorization{T}

    w_view::SubArray{T, 1, Vector{T}, Tuple{UnitRange{Int}}, true}
    # read with get_cache, which asserts the concrete cache type
    cache::CSqrCache{T}

    function EpiPerSepSpectral{Q, T}(
        h::SepSpectralFun,
        d::Int; # dimension/rank parametrizing the cone of squares
        use_dual::Bool = false,
    ) where {T <: Real, Q <: ConeOfSquares{T}}
        @assert d >= 1
        cone = new{Q, T}()
        cone.h = h
        cone.use_dual_barrier = use_dual
        cone.d = d
        cone.dim = 2 + vector_dim(Q, d)
        return cone
    end
end

function reset_data(cone::EpiPerSepSpectral)
    return (
        cone.feas_updated =
            cone.grad_updated =
                cone.hess_updated =
                    cone.inv_hess_updated =
                        cone.hess_aux_updated =
                            cone.inv_hess_aux_updated =
                                cone.dder3_aux_updated = cone.hess_fact_updated = false
    )
end

function setup_extra_data!(cone::EpiPerSepSpectral)
    @views cone.w_view = cone.point[3:end]
    setup_csqr_cache(cone)
    return cone
end

get_nu(cone::EpiPerSepSpectral) = 2 + cone.d

# In the eigenbasis of W/v (the coordinate basis for vectors), with p = du, q = dv and
# r = dW rotated, the Hessian is S'S for the rows
#   (p - σq - ∑ᵢ h′ᵢ rᵢᵢ) / ζ,   √k₃ q,   √θᵢⱼ (rᵢⱼ - δᵢⱼ γᵢ q),
# where θᵢⱼ = 1 / (wᵢ wⱼ) + h′[λᵢ, λⱼ] / (vζ), from completing the squares in q.
use_sqrt_hess_oracles(::Int, cone::EpiPerSepSpectral) = true

# rows of S for p and q, given the diagonal r of the rotated direction, which is shifted
# in place to r - γq
function sqrt_hess_scalars!(r::AbstractVector, p, q, cache::CSqrCache)
    a = (muladd(-cache.σ, q, p) - dot(cache.∇h, r)) / cache.ζ
    @. r = muladd(-cache.γ, q, r)
    return (a, sqrt(cache.k3) * q)
end

# rows of S⁻ᵀ for p and q, given the diagonal r of the rotated covector, which is shifted
# in place to r + h′p
function inv_sqrt_hess_scalars!(r::AbstractVector, p, q, cache::CSqrCache)
    @. r = muladd(cache.∇h, p, r)
    return (cache.ζ * p, (muladd(cache.σ, p, q) + dot(cache.γ, r)) / sqrt(cache.k3))
end

include("vectorcsqr.jl")
include("matrixcsqr.jl")

include("sepspectralfun.jl")

pretty_name(Q::Type{<:VectorCSqr}) = "vector"
function pretty_name(Q::Type{MatrixCSqr{T, R}}) where {T, R}
    return (R <: Complex ? "complex" : "real") * " matrix"
end
pretty_name(h::SepSpectralFun) = string(typeof(h))

function pretty_name(cone::EpiPerSepSpectral{Q, T}) where {Q, T}
    primalordual = use_dual_barrier(cone) ? "dual " : ""
    return primalordual * pretty_name(Q) * " " * pretty_name(cone.h)
end
