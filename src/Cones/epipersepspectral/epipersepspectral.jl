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
    wide_oracle::Union{Nothing, Cone{BigFloat}}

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
    cone.wide_oracle = nothing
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

include("vectorcsqr.jl")
include("matrixcsqr.jl")

wide_square_type(::Type{VectorCSqr{Float64}}) = VectorCSqr{BigFloat}
function wide_square_type(::Type{MatrixCSqr{Float64, R}}) where {R}
    return MatrixCSqr{BigFloat, R <: Real ? BigFloat : Complex{BigFloat}}
end

# A weak direction can cancel twice against the spectral normal. Evaluate
# the same divided-difference action on the represented point for just
# those columns. The eigenbasis is cached across products at this point.
function refine_spectral_prod!(out, arr, c::EpiPerSepSpectral{Q, T}, inverse) where {Q, T}
    T == Float64 && precision(BigFloat) >= 128 || return out
    c.h isa Union{NegLogSSF, NegEntropySSF, NegSqrtSSF, NegPower01SSF, Power12SSF} || return out
    gain = norm(inverse ? c.point : c.grad, Inf)^2
    @views for j in axes(arr, 2)
        dir = arr[:, j]
        norm(out[:, j], Inf) > c.dim * sqrt(eps(T)) * gain * norm(dir, Inf) && continue
        if isnothing(c.wide_oracle)
            wide = EpiPerSepSpectral{wide_square_type(Q), BigFloat}(c.h, c.d)
            setup_data!(wide)
            load_point(wide, big.(c.point))
            is_feas(wide) || return out
            grad(wide)
            c.wide_oracle = wide
        end
        wide = c.wide_oracle
        rhs = big.(dir)
        action = inverse ? inv_hess_prod! : hess_prod!
        out[:, j] .= action(wide.vec1, rhs, wide)
    end
    return out
end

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
