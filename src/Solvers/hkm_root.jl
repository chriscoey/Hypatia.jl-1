#=
Intrinsic HKM metric in root coordinates.

With H = S'S from the cone's root oracle (Cones.sqrt_hess_prod!), the scaled point e = S x is
the identity of the normalized product u ∘ v = S⁻ᵀ B[S⁻¹ u, S⁻¹ v], B = -F'''/2. With
d = S⁻ᵀ zn, M = B[H⁻¹ zn] = S' L_d S, where L_d u = d ∘ u. The KKT Gram uses the root
R = W S with W'W = L_d, so no dense H or M is formed. The mixed corrector is
B[p, H⁻¹ q] = S'((S p) ∘ (S⁻ᵀ q)).

A family supplies root_load! (d and the factors of L_d), ld_prod! (L_d), ld_sqrt_prod! (W),
jordan_prod! (∘) and root_adj_prod! (S'), and may fuse W S (root_prod!) or S' L_d S
(metric_prod!).
=#

abstract type RootMetric{T <: Real} end

# families without a structured L_d use the dense route
root_metric(::Cones.Cone) = nothing

# R arr = W S arr
function root_prod!(prod::AbstractVecOrMat, arr::AbstractVecOrMat, rm::RootMetric, cone::Cones.Cone)
    Cones.sqrt_hess_prod!(prod, arr, cone)
    return ld_sqrt_prod!(prod, prod, rm)
end

# M arr = S' L_d S arr
function metric_prod!(prod::AbstractVecOrMat, arr::AbstractVecOrMat, rm::RootMetric, cone::Cones.Cone)
    t = similar(prod)
    Cones.sqrt_hess_prod!(t, arr, cone)
    ld_prod!(t, t, rm)
    return root_adj_prod!(prod, t, rm, cone)
end

# B[p, H⁻¹ q] = S'((S p) ∘ (S⁻ᵀ q))
function root_corr!(out::AbstractVector, p::AbstractVector, q::AbstractVector, rm::RootMetric, cone::Cones.Cone)
    a = similar(out)
    b = similar(out)
    Cones.sqrt_hess_prod!(a, p, cone)
    Cones.inv_sqrt_hess_prod!(b, q, cone)
    jordan_prod!(a, a, b, rm)
    return root_adj_prod!(out, a, rm, cone)
end

# orthant: S = Diagonal(1 ./ x), e = 1, u ∘ v = u .* v, L_d = Diagonal(x .* zn)
mutable struct OrthantRoot{T <: Real} <: RootMetric{T}
    d::Vector{T}
    rtd::Vector{T}
end

root_metric(c::Cones.Nonnegative{T}) where {T} = OrthantRoot{T}(zeros(T, c.dim), zeros(T, c.dim))

function root_load!(rm::OrthantRoot, cone::Cones.Nonnegative, zn::AbstractVector)
    @. rm.d = cone.point * zn
    @. rm.rtd = sqrt(rm.d)
    return rm
end

ld_prod!(out, y, rm::OrthantRoot) = (out .= rm.d .* y)
ld_sqrt_prod!(out, y, rm::OrthantRoot) = (out .= rm.rtd .* y)
jordan_prod!(out, u, v, ::OrthantRoot) = (out .= u .* v)
root_adj_prod!(out, y, ::OrthantRoot, cone) = Cones.sqrt_hess_prod!(out, y, cone)

# spin factors (EpiNormEucl, EpiPerSquare): any root maps the cone onto a Lorentz cone whose
# axis is ê = e / |e|; with κ = 1 / |e| and u₀ = ê'u, u ∘ v = κ ((u'v - 2 u₀ v₀) ê + u₀ v + v₀ u).
# On span{ê, d̂} (d = d₀ ê + r d̂) L_d = κ [d₀ r; r d₀], and κ d₀ on the complement.
# The roots of both cones are symmetric, so S' = S.
mutable struct SpinRoot{T <: Real} <: RootMetric{T}
    ehat::Vector{T}
    dhat::Vector{T}
    κ::T
    d0::T
    r::T
    a::T # W = [a b; b a] on span{ê, d̂}, c0 I on the complement
    b::T
    c0::T
end

const SpinCone{T} = Union{Cones.EpiNormEucl{T}, Cones.EpiPerSquare{T}}

root_metric(c::SpinCone{T}) where {T} =
    SpinRoot{T}(zeros(T, c.dim), zeros(T, c.dim), zero(T), zero(T), zero(T), zero(T), zero(T), zero(T))

function root_load!(rm::SpinRoot{T}, cone::SpinCone{T}, zn::AbstractVector) where {T}
    ehat = rm.ehat
    dhat = rm.dhat
    Cones.sqrt_hess_prod!(ehat, cone.point, cone)
    ne = norm(ehat)
    ehat ./= ne
    κ = rm.κ = inv(ne)
    Cones.inv_sqrt_hess_prod!(dhat, zn, cone)
    d0 = rm.d0 = dot(ehat, dhat)
    @. dhat -= d0 * ehat
    r = rm.r = norm(dhat)
    iszero(r) || (dhat ./= r)
    rp = sqrt(κ * (d0 + r))
    rn = sqrt(κ * (d0 - r))
    rm.a = (rp + rn) / 2
    rm.b = (rp - rn) / 2
    rm.c0 = sqrt(κ * d0)
    return rm
end

function ld_prod!(out::AbstractVecOrMat, y::AbstractVecOrMat, rm::SpinRoot)
    (ehat, dhat, κ, d0, r) = (rm.ehat, rm.dhat, rm.κ, rm.d0, rm.r)
    @inbounds @views for j in 1:size(y, 2)
        y0 = dot(ehat, y[:, j])
        dy = d0 * y0 + r * dot(dhat, y[:, j])
        @. out[:, j] = κ * (d0 * (y[:, j] - y0 * ehat) + dy * ehat + y0 * r * dhat)
    end
    return out
end

function ld_sqrt_prod!(out::AbstractVecOrMat, y::AbstractVecOrMat, rm::SpinRoot)
    (ehat, dhat, a, b, c0) = (rm.ehat, rm.dhat, rm.a, rm.b, rm.c0)
    @inbounds @views for j in 1:size(y, 2)
        y0 = dot(ehat, y[:, j])
        yd = dot(dhat, y[:, j])
        @. out[:, j] = c0 * y[:, j] + ((a - c0) * y0 + b * yd) * ehat + ((a - c0) * yd + b * y0) * dhat
    end
    return out
end

function jordan_prod!(out::AbstractVector, u::AbstractVector, v::AbstractVector, rm::SpinRoot)
    ehat = rm.ehat
    u0 = dot(ehat, u)
    v0 = dot(ehat, v)
    uv = dot(u, v)
    @. out = rm.κ * ((uv - 2 * u0 * v0) * ehat + u0 * v + v0 * u)
    return out
end

root_adj_prod!(out, y, ::SpinRoot, cone) = Cones.sqrt_hess_prod!(out, y, cone)

# Hermitian PSD (real or complex), X = U'U: S V = U⁻ᴴ V U⁻¹, e = I, U ∘ V = (UV + VU) / 2,
# D = U Zn Uᴴ = Q Λ Qᴴ. L_d is diagonal in the basis Q E_ij Qᴴ with weights (λ_i + λ_j) / 2, so
# with P = U⁻¹ Q: R G = rtW ∘ (Pᴴ G P) (an orthogonal Q-conjugation dropped from W S) and
# M V = P (W ∘ (Pᴴ V P)) Pᴴ.
mutable struct MatRoot{T <: Real, R <: Cones.RealOrComplex{T}} <: RootMetric{T}
    P::Matrix{R}
    W::Matrix{T}
    rtW::Matrix{T}
    m1::Matrix{R}
    m2::Matrix{R}
    rt2::T
end

function root_metric(c::Cones.PosSemidefTri{T, R}) where {T, R}
    s = c.side
    return MatRoot{T, R}(zeros(R, s, s), zeros(T, s, s), zeros(T, s, s), zeros(R, s, s),
        zeros(R, s, s), c.rt2)
end

function root_load!(rm::MatRoot, cone::Cones.PosSemidefTri, zn::AbstractVector)
    D = rm.m1
    Cones.svec_to_smat!(D, zn, rm.rt2)
    copytri!(D, 'U', true)
    U = cone.fact_mat.U
    rmul!(D, U')
    lmul!(U, D)
    F = eigen!(Hermitian(hermitianpart!(D)))
    λ = F.values
    copyto!(rm.P, F.vectors)
    ldiv!(U, rm.P)
    @. rm.W = (λ + λ') / 2
    @. rm.rtW = sqrt(rm.W)
    return rm
end

# Pᴴ V P, weighted elementwise
function _congr_weight!(out_mat, V, rm::MatRoot, w::Matrix)
    mul!(rm.m2, V, rm.P)
    mul!(out_mat, rm.P', rm.m2)
    out_mat .*= w
    return out_mat
end

function root_prod!(prod::AbstractVecOrMat, arr::AbstractVecOrMat, rm::MatRoot, cone::Cones.PosSemidefTri)
    @inbounds @views for j in 1:size(arr, 2)
        Cones.svec_to_smat!(rm.m1, arr[:, j], rm.rt2)
        copytri!(rm.m1, 'U', true)
        _congr_weight!(rm.m1, copy(rm.m1), rm, rm.rtW)
        Cones.smat_to_svec!(prod[:, j], rm.m1, rm.rt2)
    end
    return prod
end

function metric_prod!(prod::AbstractVecOrMat, arr::AbstractVecOrMat, rm::MatRoot, cone::Cones.PosSemidefTri)
    @inbounds @views for j in 1:size(arr, 2)
        Cones.svec_to_smat!(rm.m1, arr[:, j], rm.rt2)
        copytri!(rm.m1, 'U', true)
        Y = _congr_weight!(similar(rm.m1), rm.m1, rm, rm.W)
        mul!(rm.m2, rm.P, Y)
        mul!(rm.m1, rm.m2, rm.P')
        hermitianpart!(rm.m1)
        Cones.smat_to_svec!(prod[:, j], rm.m1, rm.rt2)
    end
    return prod
end

function jordan_prod!(out::AbstractVector, u::AbstractVector, v::AbstractVector, rm::MatRoot)
    A = rm.m1
    B = rm.m2
    Cones.svec_to_smat!(A, u, rm.rt2)
    copytri!(A, 'U', true)
    Cones.svec_to_smat!(B, v, rm.rt2)
    copytri!(B, 'U', true)
    C = A * B
    C .= (C .+ C') ./ 2
    Cones.smat_to_svec!(out, C, rm.rt2)
    return out
end

function root_adj_prod!(out::AbstractVector, y::AbstractVector, rm::MatRoot, cone::Cones.PosSemidefTri)
    A = rm.m1
    Cones.svec_to_smat!(A, y, rm.rt2)
    copytri!(A, 'U', true)
    U = cone.fact_mat.U
    ldiv!(U, A)
    rdiv!(A, U')
    hermitianpart!(A)
    Cones.smat_to_svec!(out, A, rm.rt2)
    return out
end
