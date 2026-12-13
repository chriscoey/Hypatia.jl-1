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

# spin factors (EpiNormEucl, EpiPerSquare): the cone's root maps it onto a Lorentz cone with a
# fixed axis ê, and |e|² = x'Hx = ν = 2. With κ = 1 / √2 and u₀ = ê'u,
# u ∘ v = κ ((u'v - 2 u₀ v₀) ê + u₀ v + v₀ u). With d = d₀ ê + r d̂, the small eigenvalue
# κ (d₀ - r) of L_d comes from det(d) = d₀² - r² = det_K(x) det_K(zn) / 2 (det_K the cone's
# quadratic form), not by subtraction. The roots of both cones are symmetric, so S' = S.
mutable struct SpinRoot{T <: Real} <: RootMetric{T}
    ehat::Vector{T}
    dhat::Vector{T}
    κ::T
    d0::T
    r::T
    rp::T # √(κ (d₀ ± r)) and √(κ d₀): the eigenvalues of W
    rn::T
    c0::T
end

const SpinCone{T} = Union{Cones.EpiNormEucl{T}, Cones.EpiPerSquare{T}}

function root_metric(c::SpinCone{T}) where {T}
    ehat = zeros(T, c.dim)
    spin_axis!(ehat, c)
    return SpinRoot{T}(ehat, zeros(T, c.dim), inv(sqrt(T(2))), zero(T), zero(T), zero(T), zero(T), zero(T))
end

spin_axis!(ehat, ::Cones.EpiNormEucl) = (ehat[1] = 1; ehat)
spin_axis!(ehat, ::Cones.EpiPerSquare{T}) where {T} = (ehat[1:2] .= inv(sqrt(T(2))); ehat)

function spin_det(::Cones.EpiNormEucl, v::AbstractVector)
    @views n = norm(v[2:end])
    return (v[1] - n) * (v[1] + n)
end
spin_det(::Cones.EpiPerSquare, v::AbstractVector) = @views 2 * v[1] * v[2] - sum(abs2, v[3:end])

function root_load!(rm::SpinRoot{T}, cone::SpinCone{T}, zn::AbstractVector) where {T}
    (ehat, dhat, κ) = (rm.ehat, rm.dhat, rm.κ)
    Cones.inv_sqrt_hess_prod!(dhat, zn, cone)
    d0 = rm.d0 = dot(ehat, dhat)
    @. dhat -= d0 * ehat
    r = rm.r = norm(dhat)
    iszero(r) || (dhat ./= r)
    # det_K(x) = 2 dist in both cones, so det(d) = dist det_K(zn)
    dm = cone.dist * spin_det(cone, zn) / (d0 + r)
    rp = sqrt(κ * (d0 + r))
    rn = sqrt(κ * dm)
    rm.rp = rp
    rm.rn = rn
    rm.c0 = sqrt(κ * d0)
    return rm
end

# L_d^p y for p = 1 (ld_prod!) and p = 1/2 (W = ld_sqrt_prod!) in L_d's eigenbasis
# v± = (ê ± d̂) / √2 (eigenvalues κ (d₀ ± r)) and its complement (κ d₀)
function _spin_pow!(out::AbstractVecOrMat, y::AbstractVecOrMat, rm::SpinRoot, sp, sn, s0)
    (ehat, dhat) = (rm.ehat, rm.dhat)
    @inbounds @views for j in 1:size(y, 2)
        y0 = dot(ehat, y[:, j])
        yd = dot(dhat, y[:, j])
        cp = sp * (y0 + yd) / 2
        cn = sn * (y0 - yd) / 2
        @. out[:, j] = s0 * (y[:, j] - y0 * ehat - yd * dhat) + (cp + cn) * ehat + (cp - cn) * dhat
    end
    return out
end

ld_prod!(out, y, rm::SpinRoot) = _spin_pow!(out, y, rm, abs2(rm.rp), abs2(rm.rn), abs2(rm.c0))
ld_sqrt_prod!(out, y, rm::SpinRoot) = _spin_pow!(out, y, rm, rm.rp, rm.rn, rm.c0)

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
    Z::Matrix{R} # Zn, and its upper Cholesky factor Uz (factored Gram only)
    Uz::Matrix{R}
    P::Matrix{R}
    W::Matrix{T}
    rtW::Matrix{T}
    m1::Matrix{R}
    m2::Matrix{R}
    rt2::T
end

function root_metric(c::Cones.PosSemidefTri{T, R}) where {T, R}
    s = c.side
    return MatRoot{T, R}(zeros(R, s, s), zeros(R, s, s), zeros(R, s, s), zeros(T, s, s),
        zeros(T, s, s), zeros(R, s, s), zeros(R, s, s), c.rt2)
end

function root_load!(rm::MatRoot, cone::Cones.PosSemidefTri, zn::AbstractVector)
    if PSD_KGRAM[]
        Cones.svec_to_smat!(rm.Z, zn, rm.rt2)
        LinearAlgebra.copytri!(rm.Z, 'U', true)
        copyto!(rm.Uz, rm.Z)
        rm.Uz .= cholesky!(Hermitian(rm.Uz, :U)).U
        return rm
    end
    D = rm.m1
    Cones.svec_to_smat!(D, zn, rm.rt2)
    LinearAlgebra.copytri!(D, 'U', true)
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

# w ∘ (Pᴴ V P); out_mat may alias V
function _congr_weight!(out_mat, V, rm::MatRoot, w::Matrix)
    mul!(rm.m2, V, rm.P)
    mul!(out_mat, rm.P', rm.m2)
    out_mat .*= w
    return out_mat
end

function root_prod!(prod::AbstractVecOrMat, arr::AbstractVecOrMat, rm::MatRoot, cone::Cones.PosSemidefTri)
    @inbounds @views for j in 1:size(arr, 2)
        Cones.svec_to_smat!(rm.m1, arr[:, j], rm.rt2)
        LinearAlgebra.copytri!(rm.m1, 'U', true)
        _congr_weight!(rm.m1, rm.m1, rm, rm.rtW)
        Cones.smat_to_svec!(prod[:, j], rm.m1, rm.rt2)
    end
    return prod
end

function metric_prod!(prod::AbstractVecOrMat, arr::AbstractVecOrMat, rm::MatRoot, cone::Cones.PosSemidefTri)
    PSD_KGRAM[] && return _metric_prod_direct!(prod, arr, rm, cone)
    @inbounds @views for j in 1:size(arr, 2)
        Cones.svec_to_smat!(rm.m1, arr[:, j], rm.rt2)
        LinearAlgebra.copytri!(rm.m1, 'U', true)
        _congr_weight!(rm.m1, rm.m1, rm, rm.W)
        mul!(rm.m2, rm.P, rm.m1)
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
    LinearAlgebra.copytri!(A, 'U', true)
    Cones.svec_to_smat!(B, v, rm.rt2)
    LinearAlgebra.copytri!(B, 'U', true)
    C = A * B
    C .= (C .+ C') ./ 2
    Cones.smat_to_svec!(out, C, rm.rt2)
    return out
end

function root_adj_prod!(out::AbstractVector, y::AbstractVector, rm::MatRoot, cone::Cones.PosSemidefTri)
    A = rm.m1
    Cones.svec_to_smat!(A, y, rm.rt2)
    LinearAlgebra.copytri!(A, 'U', true)
    U = cone.fact_mat.U
    ldiv!(U, A)
    rdiv!(A, U')
    hermitianpart!(A)
    Cones.smat_to_svec!(out, A, rm.rt2)
    return out
end

# factored Gram (spike A/B against the eigenbasis root): with Zn = Uzᴴ Uz and X = Uᴴ U,
# ⟨G_i, M G_j⟩ = Re tr(G_i Zn G_j X⁻¹) = Re⟨K_i, K_j⟩ for K = Uz G U⁻¹, an exact root with
# side² (complex: 2 side²) rows and two triangular products per column; no eigendecomposition
const PSD_KGRAM = Ref(false)

own_gram(::RootMetric) = false
own_gram(::MatRoot) = PSD_KGRAM[]

function root_gram!(lhs::AbstractMatrix, arr::AbstractMatrix, rm::MatRoot{T, R}, cone::Cones.PosSemidefTri) where {T, R}
    s = size(rm.Z, 1)
    K = Matrix{R}(undef, s * s, size(arr, 2))
    U = UpperTriangular(cone.fact_mat.U)
    Uz = UpperTriangular(rm.Uz)
    A = rm.m1
    @inbounds @views for j in 1:size(arr, 2)
        Cones.svec_to_smat!(A, arr[:, j], rm.rt2)
        LinearAlgebra.copytri!(A, 'U', true)
        lmul!(Uz, A)
        rdiv!(A, U)
        copyto!(K[:, j], A)
    end
    Kr = (R <: Complex ? reinterpret(T, K) : K)
    outer_prod!(Matrix(Kr), lhs, true, true)
    return lhs
end

# M V = (Zn V X⁻¹ + X⁻¹ V Zn) / 2
function _metric_prod_direct!(prod, arr, rm::MatRoot, cone::Cones.PosSemidefTri)
    U = cone.fact_mat.U
    @inbounds @views for j in 1:size(arr, 2)
        Cones.svec_to_smat!(rm.m1, arr[:, j], rm.rt2)
        LinearAlgebra.copytri!(rm.m1, 'U', true)
        rdiv!(rm.m1, U)
        rdiv!(rm.m1, U')
        mul!(rm.m2, rm.Z, rm.m1)
        hermitianpart!(rm.m2)
        Cones.smat_to_svec!(prod[:, j], rm.m2, rm.rt2)
    end
    return prod
end
