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

# a block small enough to keep R = W S as a dense q × q matrix returns it (applied by BLAS)
dense_root(::RootMetric) = nothing

# R arr = W S arr
function root_prod!(prod::AbstractVecOrMat, arr::AbstractVecOrMat, rm::RootMetric, cone::Cones.Cone)
    R = dense_root(rm)
    R === nothing || return mul!(prod, R, arr)
    Cones.sqrt_hess_prod!(prod, arr, cone)
    return ld_sqrt_prod!(prod, prod, rm)
end

# M arr = S' L_d S arr
function metric_prod!(prod::AbstractVecOrMat, arr::AbstractVecOrMat, rm::RootMetric, cone::Cones.Cone)
    R = dense_root(rm)
    R === nothing || return mul!(prod, R', R * arr)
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

#=
Diagonal-plus-low-rank metrics, L_d = Diag(D) + U J Uᵀ with D possibly indefinite. Every
eigenvalue of L_d lies in [l, 2c - l] (self-concordance; c = ⟨d, e⟩ / ν and l the (N)
certificate, so l ≥ β c on accepted iterates). Clipping D to that interval moves the difference
exactly into the correction, so with D̃ the clipped base, B = D̃^-½ L_d D̃^-½ = I + Q (C - I) Qᵀ
(Q an orthonormal basis of D̃^-½ span(U, clipped coordinates), C = Qᵀ B Q from metric products)
and C = Wcᵀ Wc, the root is W = (I + Q (Wc - I) Qᵀ) D̃^½. When q ≤ k the correction is no
smaller than the block, so the factor is dense instead (dense_factor!): L_d from q kernel columns,
W = chol(L_d) with no clipping, and the KKT root R = W S formed once per load and applied by BLAS.
A family supplies ld_kernel!, root_load! (calling dense_factor! or lowrank_factor!) and root_adj_prod!.
=#
# families whose L_d u is computed for any d by one kernel ld_kernel!(out, d, u, rm), which also gives
# the Jordan product u ∘ v = L_u v
abstract type KernelMetric{T <: Real} <: RootMetric{T} end

ld_prod!(out, y, rm::KernelMetric) = ld_kernel!(out, rm.d, y, rm)
jordan_prod!(out, u, v, rm::KernelMetric) = ld_kernel!(out, u, v, rm)

abstract type LowRankMetric{T <: Real} <: KernelMetric{T} end

mutable struct LowRankFactor{T <: Real}
    rtD::Vector{T}
    Q::Matrix{T}
    Wm::Matrix{T} # Wc - I
    W::Matrix{T} # q ≤ k: scratch for chol(L_d)
    R::Matrix{T} # q ≤ k: W S
end

function LowRankFactor{T}(q::Int, k::Int) where {T}
    m = (q <= k ? q : 0)
    return LowRankFactor{T}(zeros(T, q), zeros(T, q, 0), zeros(T, 0, 0), zeros(T, m, m), zeros(T, m, m))
end

dense_root(rm::LowRankMetric) = (isempty(rm.lr.R) ? nothing : rm.lr.R)

function dense_factor!(rm::LowRankMetric{T}, cone::Cones.Cone) where {T}
    lr = rm.lr
    Id = Matrix{T}(I, size(lr.R))
    ld_kernel!(lr.W, rm.d, Id, rm)
    cholesky!(Symmetric(lr.W, :U))
    Cones.sqrt_hess_prod!(lr.R, Id, cone)
    lmul!(UpperTriangular(lr.W), lr.R)
    return rm
end

function lowrank_factor!(lr::LowRankFactor{T}, D::Vector{T}, U::Matrix{T}, lo::T, hi::T, ldprod!) where {T}
    @. lr.rtD = sqrt(clamp(D, lo, hi))
    clip = findall(Di -> !(lo <= Di <= hi), D)
    E = zeros(T, length(D), length(clip))
    for (j, i) in enumerate(clip)
        E[i, j] = 1
    end
    V = hcat(U, E) ./ lr.rtD
    Q = Matrix(qr(V).Q)
    Y = Q ./ lr.rtD
    LY = similar(Y)
    ldprod!(LY, Y)
    C = Q' * (LY ./ lr.rtD)
    Wc = cholesky!(Symmetric((C + C') / 2, :U)).U
    lr.Q = Q
    lr.Wm = Wc - I
    return lr
end

function ld_sqrt_prod!(out::AbstractVecOrMat, y::AbstractVecOrMat, rm::LowRankMetric)
    lr = rm.lr
    out .= lr.rtD .* y
    out .+= lr.Q * (lr.Wm * (lr.Q' * out))
    return out
end

# the (N) interval [l, 2c - l] of L_d's spectrum, from d = S⁻ᵀ zn and e = S x
function ld_interval(d::AbstractVector{T}, e::AbstractVector{T}, nu) where {T}
    c = dot(d, e) / nu
    l = c - sqrt((nu - 1) / nu) * norm(d - c * e)
    return (l, 2c - l)
end

#=
HypoGeoMean and HypoPowerMean in the variance roots of Cones.hypomean_sqrt_hess_prod!
(γ = ϕ α / ζ, D = 1 + γ, σ the variance root's scale). With A = D^-½, B = √(γ / D),
r = α A / σ, h = γ / (D (1 + σ)), l = (1 + σ D) / (D (1 + σ)), p = √γ l, and u = (t, y),
m = rᵀy, a = A y + h m, v = B y - p m, L_d is the polarization of
Q(u) = s t² + Σ b a² + Σ f v² + (t + m) Δᵀv, linear in d = (s, z): with Mz = rᵀz,
b = A z + h Mz, Δ = B z - p Mz, f = (s + Mz) / 2 + A z - l Mz. Base diagonal
(s, A² b + B² f); correction span {e_t, r, A b h, B f p, B Δ}.
=#
mutable struct VarRoot{T <: Real} <: LowRankMetric{T}
    d::Vector{T}
    e::Vector{T}
    α::Vector{T}
    γ::Vector{T}
    rtD::Vector{T}
    A::Vector{T}
    B::Vector{T}
    r::Vector{T}
    h::Vector{T}
    l::Vector{T}
    p::Vector{T}
    b::Vector{T}
    Δ::Vector{T}
    f::Vector{T}
    ta::Vector{T}
    tv::Vector{T}
    σ::T
    lr::LowRankFactor{T}
end

const HypoMeanCone{T} = Union{Cones.HypoGeoMean{T}, Cones.HypoPowerMean{T}}

function root_metric(c::HypoMeanCone{T}) where {T}
    (q, n) = (c.dim, c.dim - 1)
    vs = [zeros(T, n) for _ in 1:14]
    return VarRoot{T}(zeros(T, q), zeros(T, q), vs..., zero(T), LowRankFactor{T}(q, 5))
end

hypomean_α!(α, c::Cones.HypoGeoMean) = fill!(α, c.di)
hypomean_α!(α, c::Cones.HypoPowerMean) = copyto!(α, c.α)

function var_coefs!(rm::VarRoot, d::AbstractVector)
    (A, B, r, h, l, p) = (rm.A, rm.B, rm.r, rm.h, rm.l, rm.p)
    s = d[1]
    @views z = d[2:end]
    Mz = dot(r, z)
    @. rm.b = A * z + h * Mz
    @. rm.Δ = B * z - p * Mz
    @. rm.f = (s + Mz) / 2 + A * z - l * Mz
    return s
end

function ld_kernel!(out::AbstractVecOrMat, d::AbstractVector, u::AbstractVecOrMat, rm::VarRoot)
    (A, B, r, h, p, a, v) = (rm.A, rm.B, rm.r, rm.h, rm.p, rm.ta, rm.tv)
    s = var_coefs!(rm, d)
    (b, Δ, f) = (rm.b, rm.Δ, rm.f)
    @inbounds @views for j in 1:size(u, 2)
        t = u[1, j]
        y = u[2:end, j]
        m = dot(r, y)
        @. a = b * (A * y + h * m)
        @. v = B * y - p * m
        Δv = dot(Δ, v)
        @. v = f * v + Δ * (t + m) / 2
        k = dot(h, a) - dot(p, v) + Δv / 2
        out[1, j] = s * t + Δv / 2
        @. out[2:end, j] = A * a + B * v + r * k
    end
    return out
end

function root_load!(rm::VarRoot{T}, cone::HypoMeanCone{T}, zn::AbstractVector) where {T}
    (α, γ, rtD, A, B, r, h, l, p) = (rm.α, rm.γ, rm.rtD, rm.A, rm.B, rm.r, rm.h, rm.l, rm.p)
    hypomean_α!(α, cone)
    @. γ = cone.ϕ / cone.ζ * α
    σ = rm.σ = sqrt(first(Cones.variance_root_data(α, true, 1 .+ γ)))
    @. rtD = sqrt(1 + γ)
    @. A = inv(rtD)
    @. B = sqrt(γ) / rtD
    @. r = α * A / σ
    @. h = γ / (abs2(rtD) * (1 + σ))
    @. l = (1 + σ * abs2(rtD)) / (abs2(rtD) * (1 + σ))
    @. p = sqrt(γ) * l
    Cones.inv_sqrt_hess_prod!(rm.d, zn, cone)
    dense_root(rm) === nothing || return dense_factor!(rm, cone)
    Cones.sqrt_hess_prod!(rm.e, cone.point, cone)
    (lo, hi) = ld_interval(rm.d, rm.e, Cones.get_nu(cone))
    s = var_coefs!(rm, rm.d)
    q = cone.dim
    U = zeros(T, q, 5)
    U[1, 1] = 1
    @views begin
        U[2:end, 2] .= r
        @. U[2:end, 3] = A * rm.b * h
        @. U[2:end, 4] = B * rm.f * p
        @. U[2:end, 5] = B * rm.Δ
    end
    Dg = vcat(s, @. A^2 * rm.b + B^2 * rm.f)
    lowrank_factor!(rm.lr, Dg, U, lo, hi, (o, Y) -> ld_kernel!(o, rm.d, Y, rm))
    return rm
end

# Sᵀ (y₁, y₂) = (-y₁ / ζ, (ϕ α y₁ / ζ + Rᵀ y₂) ./ w), Rᵀ y₂ = √D y₂ - α Σ γ y₂ / ((1 + σ) √D)
function root_adj_prod!(out::AbstractVecOrMat, y::AbstractVecOrMat, rm::VarRoot, cone::HypoMeanCone)
    (α, γ, rtD, σ) = (rm.α, rm.γ, rm.rtD, rm.σ)
    @views w = cone.point[2:end]
    βϕ = cone.ϕ / cone.ζ
    @inbounds @views for j in 1:size(y, 2)
        y1 = y[1, j]
        k = sum(γ .* y[2:end, j] ./ rtD) / (1 + σ)
        @. out[2:end, j] = (rtD * y[2:end, j] + α * (βϕ * y1 - k)) / w
        out[1, j] = -y1 / cone.ζ
    end
    return out
end

#=
HypoPerLog (the exponential cone at dimension 3) in the roots of Cones.sqrt_hess_prod!: with
J û = (â, v̂ / κ, ŵ / ρ + τ v̂ / κ) (the coordinates a, ṽ, w̃ of the root), Δ = w̃ - ṽ and
-F'''[ṡ, ṡ, ṡ] / 2 = a³ + ṽ³ + Σ w̃³ + 3 r (a + ṽ) Σ Δ² / 2 + r Σ Δ³, L_d = Jᵀ K(J d) J with
K the Hessian of that cubic over 6: diagonal on w̃ plus two borders (a, ṽ).
=#
mutable struct PerLogRoot{T <: Real} <: LowRankMetric{T}
    d::Vector{T}
    e::Vector{T}
    Δd::Vector{T}
    tw::Vector{T}
    r::T
    κ::T
    ρ::T
    τ::T
    lr::LowRankFactor{T}
end

function root_metric(c::Cones.HypoPerLog{T}) where {T}
    (q, n) = (c.dim, c.dim - 2)
    z = zero(T)
    return PerLogRoot{T}(zeros(T, q), zeros(T, q), zeros(T, n), zeros(T, n), z, z, z, z, LowRankFactor{T}(q, 4))
end

function ld_kernel!(out::AbstractVecOrMat, d::AbstractVector, u::AbstractVecOrMat, rm::PerLogRoot)
    (r, κ, ρ, τ, Δd, δ) = (rm.r, rm.κ, rm.ρ, rm.τ, rm.Δd, rm.tw)
    n = length(Δd)
    ad = d[1]
    vd = d[2] / κ
    @views @. Δd = d[3:end] / ρ - vd / (1 + r)
    bd = ad + vd
    SΔ = sum(Δd)
    @inbounds @views for j in 1:size(u, 2)
        α = u[1, j]
        β = u[2, j] / κ
        @. δ = u[3:end, j] / ρ - β / (1 + r)
        SΔδ = dot(Δd, δ)
        Sδ = sum(δ)
        ka = ad * α + r / 2 * SΔδ
        # k_v + τ Σ k_w, with the √r-growing terms of k_v and τ Σ k_w cancelled in closed form
        kvw = (1 + n * τ) * vd * β + r / 2 * SΔδ + τ / 2 * ((β - α) * SΔ + (vd - ad) * Sδ)
        # k_w = w̃_d γ + r ((α + β) Δ_d + b_d δ) / 2 + r Δ_d δ, with w̃_d = Δ_d + ṽ_d, γ = δ + β
        @. δ = (Δd + vd) * (δ + β) + r * ((α + β) * Δd + bd * δ) / 2 + r * Δd * δ
        out[1, j] = ka
        out[2, j] = kvw / κ
        @. out[3:end, j] = δ / ρ
    end
    return out
end

function root_load!(rm::PerLogRoot{T}, cone::Cones.HypoPerLog{T}, zn::AbstractVector) where {T}
    (_, rm.r, rm.κ, rm.ρ, rm.τ, _) = Cones._hypoperlog_root_data(cone)
    Cones.inv_sqrt_hess_prod!(rm.d, zn, cone)
    dense_root(rm) === nothing || return dense_factor!(rm, cone)
    # e = S x = (1, κ, 1 / ρ) exactly (the oracle would cancel near the boundary)
    rm.e[1] = 1
    rm.e[2] = rm.κ
    @views rm.e[3:end] .= inv(rm.ρ)
    (lo, hi) = ld_interval(rm.d, rm.e, Cones.get_nu(cone))
    q = cone.dim
    U = zeros(T, q, 4)
    U[1, 1] = U[2, 2] = 1
    @views ld_kernel!(U[:, 3:4], rm.d, U[:, 1:2], rm)
    D = zeros(T, q)
    D[1] = U[1, 3]
    D[2] = U[2, 4]
    r = rm.r
    # w block of L_d: (w̃_d + r ((a_d + ṽ_d) / 2 + Δ_d)) / (1 + r)
    vd = rm.d[2] / rm.κ
    @views @. D[3:end] = (rm.Δd + vd + r * ((rm.d[1] + vd) / 2 + rm.Δd)) / (1 + r)
    lowrank_factor!(rm.lr, D, U, lo, hi, (o, Y) -> ld_kernel!(o, rm.d, Y, rm))
    return rm
end

# Sᵀ y = (-y_a / ζ, (r (ϕ - n) y_a + κ y_v - ρ τ Σ y_w) / v, (r y_a + ρ y_w) ./ w)
function root_adj_prod!(out::AbstractVecOrMat, y::AbstractVecOrMat, rm::PerLogRoot, cone::Cones.HypoPerLog)
    (v, r, κ, ρ, τ, ψn) = Cones._hypoperlog_root_data(cone)
    @views w = cone.point[3:end]
    @inbounds @views for j in 1:size(y, 2)
        ya = y[1, j]
        yv = y[2, j]
        sw = sum(y[3:end, j])
        @. out[3:end, j] = (r * ya + ρ * y[3:end, j]) / w
        out[2, j] = (r * ψn * ya + κ * yv - ρ * τ * sw) / v
        out[1, j] = -ya / cone.ζ
    end
    return out
end

#=
GeneralizedPower in the variance/Lorentz roots of Cones.sqrt_hess_prod!: with u = (y, t),
L_d = Diag(D) + R Pᵀ + P Rᵀ + G Zᵀ + Z Gᵀ, R and G fixed by the point, D, P, Z linear in d
(derivation: spike-stage2b codex-astra-r1.out §1).
=#
mutable struct GenPowRoot{T <: Real} <: LowRankMetric{T}
    d::Vector{T}
    e::Vector{T}
    D::Vector{T}
    U::Matrix{T} # columns R, G, P, Z
    A::Vector{T}
    h::Vector{T}
    l::Vector{T}
    B::Vector{T}
    p::Vector{T}
    c::Vector{T}
    err::T
    lr::LowRankFactor{T}
end

function root_metric(c::Cones.GeneralizedPower{T}) where {T}
    q = c.dim
    vs = [zeros(T, length(c.α)) for _ in 1:6]
    return GenPowRoot{T}(zeros(T, q), zeros(T, q), zeros(T, q), zeros(T, q, 4), vs..., zero(T),
        LowRankFactor{T}(q, 4))
end

function gp_coefs!(rm::GenPowRoot, d::AbstractVector)
    D = rm.D
    (R, G, P, Z) = eachcol(rm.U)
    m = dot(R, d)
    λ = dot(G, d) / 2
    fill!(D, λ)
    fill!(P, 0)
    @. Z = d - λ * G
    ρ = rm.err * m
    χ = zero(m)
    @inbounds for i in eachindex(rm.A)
        (A, h, l, B, p, c) = (rm.A[i], rm.h[i], rm.l[i], rm.B[i], rm.p[i], rm.c[i])
        b = A * d[i] + h * m
        g = A * d[i] - l * m
        f = c * (b - λ)
        D[i] += A^2 * f + B^2 * g
        P[i] = A * f * h - B * g * p
        ρ += h^2 * f + p^2 * g
        Z[i] -= A * c * b
        χ += h * c * b
    end
    @. P += (ρ / 2) * R
    @. Z = (Z - χ * R) / 2
    return rm
end

function ld_kernel!(out::AbstractVecOrMat, d::AbstractVector, u::AbstractVecOrMat, rm::GenPowRoot)
    gp_coefs!(rm, d)
    (R, G, P, Z) = eachcol(rm.U)
    @inbounds @views for j in 1:size(u, 2)
        x = u[:, j]
        (a, b, c, f) = (dot(R, x), dot(G, x), dot(P, x), dot(Z, x))
        @. out[:, j] = rm.D * x + R * c + P * a + G * f + Z * b
    end
    return out
end

function root_load!(rm::GenPowRoot{T}, cone::Cones.GeneralizedPower{T}, zn::AbstractVector) where {T}
    (_, _, k, base, D, σ2, ε) = Cones._genpow_root_data(cone)
    σ = sqrt(σ2)
    rm.err = (k + 1) * ε
    (R, G, _, _) = eachcol(rm.U)
    @inbounds for i in cone.u_idxs
        α = cone.α[i]
        A = rm.A[i] = inv(sqrt(D[i]))
        rm.h[i] = (k - inv(k)) * α / (D[i] * (1 + σ))
        l = rm.l[i] = (base[i] / D[i] + σ) / (1 + σ)
        γrt = sqrt((k + 1) * α)
        rm.B[i] = γrt * A
        rm.p[i] = γrt * l
        rm.c[i] = 1 - α
        R[i] = α * A / σ
        G[i] = (1 + inv(k)) * R[i]
    end
    J = cone.w_idxs
    @views @. G[J] = -sqrt(1 + inv(k)) * (cone.point[J] / sqrt(cone.z))
    Cones.inv_sqrt_hess_prod!(rm.d, zn, cone)
    dense_root(rm) === nothing || return dense_factor!(rm, cone)
    Cones.sqrt_hess_prod!(rm.e, cone.point, cone)
    (lo, hi) = ld_interval(rm.d, rm.e, Cones.get_nu(cone))
    gp_coefs!(rm, rm.d)
    lowrank_factor!(rm.lr, rm.D, rm.U, lo, hi, (o, Y) -> ld_kernel!(o, rm.d, Y, rm))
    return rm
end

function root_adj_prod!(out::AbstractVecOrMat, y::AbstractVecOrMat, rm::GenPowRoot, cone::Cones.GeneralizedPower)
    (Iu, J) = (cone.u_idxs, cone.w_idxs)
    @views (x, w) = (cone.point[Iu], cone.point[J])
    k = cone.zwzwi
    t = sqrt(2 / cone.zw)
    b = 2 / (1 + sqrt(k)) / cone.zw
    @inbounds @views for j in 1:size(y, 2)
        v = y[Iu, j]
        z = y[J, j]
        a = b * dot(w, z)
        @. out[J, j] = t * (z + a * w)
        s = (1 + inv(k)) * dot(w, out[J, j]) + sum(rm.h[i] / rm.A[i] * v[i] for i in Iu)
        @. out[Iu, j] = (v / rm.A - cone.α * s) / x
    end
    return out
end

#=
EpiRelEntropy in the common/difference root of Cones.sqrt_hess_prod!: L_d is block diagonal with one
2×2 block per (v_i, w_i) pair plus a scalar border, so W is its exact O(n) block Cholesky (pairs, then the
scalar Schur complement); no clipping (derivation: spike-stage2b codex-astra-r1.out §2).
=#
mutable struct EntRoot{T <: Real} <: KernelMetric{T}
    d::Vector{T}
    κ::T
    invρ::Vector{T}
    β::Vector{T}
    blocks::Vector{NTuple{4, T}} # (A, B, C, H): pair block [A B; B C], coupling H of t_i to the scalar
    rows::Vector{NTuple{4, T}} # block Cholesky rows
    pivot::T
end

function root_metric(c::Cones.EpiRelEntropy{T}) where {T}
    n = c.w_dim
    return EntRoot{T}(zeros(T, c.dim), inv(sqrt(T(2))), zeros(T, n), zeros(T, n),
        Vector{NTuple{4, T}}(undef, n), Vector{NTuple{4, T}}(undef, n), zero(T))
end

function ent_blocks!(rm::EntRoot, d::AbstractVector)
    κ = rm.κ
    n = length(rm.invρ)
    s = d[1]
    @inbounds for l in 1:n
        (y, t) = (d[1 + l], d[1 + n + l])
        h = rm.invρ[l]
        b = rm.β[l]
        a = κ * (1 + h^2) / 2
        rm.blocks[l] = (κ * y, a * t, a * y + b * (s + κ * h * t), b * t)
    end
    return s
end

function ld_kernel!(out::AbstractVecOrMat, d::AbstractVector, u::AbstractVecOrMat, rm::EntRoot)
    s = ent_blocks!(rm, d)
    n = length(rm.blocks)
    @inbounds for j in 1:size(u, 2)
        x = u[1, j]
        v = s * x
        for l in 1:n
            (i, k) = (1 + l, 1 + n + l)
            (y, t) = (u[i, j], u[k, j])
            (A, B, C, H) = rm.blocks[l]
            v += H * t
            out[i, j] = A * y + B * t
            out[k, j] = B * y + C * t + H * x
        end
        out[1, j] = v
    end
    return out
end

function ld_sqrt_prod!(out::AbstractVecOrMat, u::AbstractVecOrMat, rm::EntRoot)
    n = length(rm.rows)
    @inbounds for j in 1:size(u, 2)
        x = u[1, j]
        for l in 1:n
            (i, k) = (1 + l, 1 + n + l)
            (y, t) = (u[i, j], u[k, j])
            (a, b, c, h) = rm.rows[l]
            out[i, j] = a * y + b * t
            out[k, j] = c * t + h * x
        end
        out[1, j] = rm.pivot * x
    end
    return out
end

function root_load!(rm::EntRoot{T}, c::Cones.EpiRelEntropy{T}, zn::AbstractVector) where {T}
    for (l, k) in enumerate(c.w_idxs)
        r = c.point[k] / c.z
        rm.invρ[l] = inv(sqrt(1 + 2 * r))
        rm.β[l] = r / (1 + 2 * r)
    end
    Cones.inv_sqrt_hess_prod!(rm.d, zn, c)
    s = ent_blocks!(rm, rm.d)
    @inbounds for l in eachindex(rm.rows)
        (A, B, C, H) = rm.blocks[l]
        a = sqrt(A)
        b = B / a
        cc = sqrt(C - b^2)
        h = H / cc
        rm.rows[l] = (a, b, cc, h)
        s -= h^2
    end
    rm.pivot = sqrt(s)
    return rm
end

function root_adj_prod!(out::AbstractVecOrMat, y::AbstractVecOrMat, rm::EntRoot, c::Cones.EpiRelEntropy)
    @inbounds for j in 1:size(y, 2)
        b = y[1, j] / c.z
        for (l, i, k) in zip(eachindex(c.lwv), c.v_idxs, c.w_idxs)
            (v, w) = (c.point[i], c.point[k])
            (p, t) = (rm.κ * y[i, j], rm.κ * y[k, j] / rm.invρ[l])
            out[i, j] = (p + t + w * b) / v
            out[k, j] = (p - t) / w - (1 + c.lwv[l]) * b
        end
        out[1, j] = b
    end
    return out
end

#=
EpiNormInf (real): F = -Σ log(u² - w_i²) + (n - 1) log u is a sum of pieces -log(s₁) - log(s₂),
s₁ = u - w_i, s₂ = u + w_i, sharing u, so with v = H⁻¹ zn, M = B[v] is an arrowhead:
c₁ e₁e₁ᵀ + c₂ e₂e₂ᵀ on each (u, w_i) (e₁ = (1, -1), e₂ = (1, 1), c₁ = (v_u - v_i) / s₁³,
c₂ = (v_u + v_i) / s₂³) and -(n - 1) v_u / u³ on (u, u). The root R (RᵀR = M) is its arrowhead
Cholesky with u last (Schur terms 4 c₁ c₂ / (c₁ + c₂)), O(n) per column; no S or L_d is formed.
=#
mutable struct ArrowRoot{T <: Real} <: RootMetric{T}
    s1::Vector{T}
    s2::Vector{T}
    v::Vector{T}
    c1::Vector{T}
    c2::Vector{T}
    a::Vector{T} # root diagonal on w
    b::Vector{T} # root coupling of w_i to u
    ruu::T
    muu::T
end

function root_metric(c::Cones.EpiNormInf{T, T}) where {T}
    n = c.dim - 1
    return ArrowRoot{T}([zeros(T, n) for _ in 1:2]..., zeros(T, c.dim), [zeros(T, n) for _ in 1:4]..., zero(T), zero(T))
end

function root_load!(rm::ArrowRoot{T}, cone::Cones.EpiNormInf{T, T}, zn::AbstractVector) where {T}
    u = cone.point[1]
    @views w = cone.point[2:end]
    @. rm.s1 = u - w
    @. rm.s2 = u + w
    Cones.inv_hess_prod!(rm.v, zn, cone)
    vu = rm.v[1]
    @views @. rm.c1 = (vu - rm.v[2:end]) / rm.s1^3
    @views @. rm.c2 = (vu + rm.v[2:end]) / rm.s2^3
    g = (length(w) - 1) * vu / u^3
    rm.muu = sum(rm.c1) + sum(rm.c2) - g
    @. rm.a = sqrt(rm.c1 + rm.c2)
    @. rm.b = (rm.c2 - rm.c1) / rm.a
    rm.ruu = sqrt(sum(4 * c1 * c2 / (c1 + c2) for (c1, c2) in zip(rm.c1, rm.c2)) - g)
    return rm
end

function root_prod!(prod::AbstractVecOrMat, arr::AbstractVecOrMat, rm::ArrowRoot, ::Cones.EpiNormInf)
    @inbounds @views for j in 1:size(arr, 2)
        xu = arr[1, j]
        @. prod[2:end, j] = rm.a * arr[2:end, j] + rm.b * xu
        prod[1, j] = rm.ruu * xu
    end
    return prod
end

function metric_prod!(prod::AbstractVecOrMat, arr::AbstractVecOrMat, rm::ArrowRoot, ::Cones.EpiNormInf)
    @inbounds @views for j in 1:size(arr, 2)
        xu = arr[1, j]
        x = arr[2:end, j]
        pu = rm.muu * xu + sum((c2 - c1) * xi for (c1, c2, xi) in zip(rm.c1, rm.c2, x))
        @. prod[2:end, j] = (rm.c2 - rm.c1) * xu + (rm.c1 + rm.c2) * x
        prod[1, j] = pu
    end
    return prod
end

# B[p, H⁻¹ q]: the arrowhead pieces with v replaced by y = H⁻¹ q, applied to p
function root_corr!(out::AbstractVector, p::AbstractVector, q::AbstractVector, rm::ArrowRoot, cone::Cones.EpiNormInf)
    y = similar(out)
    Cones.inv_hess_prod!(y, q, cone)
    u = cone.point[1]
    n = length(rm.s1)
    ou = -(n - 1) * p[1] * y[1] / u^3
    @inbounds for i in 1:n
        k1 = (p[1] - p[1 + i]) * (y[1] - y[1 + i]) / rm.s1[i]^3
        k2 = (p[1] + p[1 + i]) * (y[1] + y[1 + i]) / rm.s2[i]^3
        ou += k1 + k2
        out[1 + i] = k2 - k1
    end
    out[1] = ou
    return out
end

# dual-barrier cones: the Gram takes rows of R⁻ᵀ (R⁻¹R⁻ᵀ = M⁻¹) and the RHS M⁻¹, by back-substitution
# through a triangular R; families whose R is not triangular stay off the root path for these cones
inv_root(::RootMetric) = false
inv_root(::ArrowRoot) = true

# R = [Diag(a) b; 0 ruu] with u last: R⁻ᵀ y and M⁻¹ y = R⁻¹ R⁻ᵀ y in O(n) per column
function root_inv_prod!(prod::AbstractVecOrMat, arr::AbstractVecOrMat, rm::ArrowRoot, ::Cones.EpiNormInf)
    @inbounds @views for j in 1:size(arr, 2)
        @. prod[2:end, j] = arr[2:end, j] / rm.a
        prod[1, j] = (arr[1, j] - dot(rm.b, prod[2:end, j])) / rm.ruu
    end
    return prod
end

function metric_inv_prod!(prod::AbstractVecOrMat, arr::AbstractVecOrMat, rm::ArrowRoot, cone::Cones.EpiNormInf)
    root_inv_prod!(prod, arr, rm, cone)
    @inbounds @views for j in 1:size(arr, 2)
        prod[1, j] /= rm.ruu
        @. prod[2:end, j] = (prod[2:end, j] - rm.b * prod[1, j]) / rm.a
    end
    return prod
end

#=
Barriers built from -logdet of a linear image Λ = A(x) (LinMatrixIneq, WSOSInterpNonnegative,
PosSemidefTriSparse, and DoublyNonnegativeTri's PSD term): H = K(Λ⁻¹, Λ⁻¹) with K(P, Q)[U, V] =
tr(P U Q V) on the image, and -F'''/2 polarizes it: B[u] = (K(Y, Λ⁻¹) + K(Λ⁻¹, Y)) / 2 with
Y = Λ⁻¹ A(u) Λ⁻¹. In whitened coordinates (Ã = L⁻¹ A L⁻ᴴ, Λ = L Lᴴ) B[v] is Jordan multiplication by
ω = L⁻¹ A(v) L⁻ᴴ, so M = B[H⁻¹ zn] ≻ 0 when ω ≻ 0, which (N) gives (λ_min(ω) ≥ l). Since B[x] = H, M is
assembled as H + B[u], u = H⁻¹ (zn + g): the cone's own Hessian carries the dominant part and each
family adds the polarized correction in the form of its Hessian (dense_metric!); forming B[H⁻¹ zn]
directly loses the PD-ness to rounding near the boundary (Y ≈ Λ⁻¹ through Λ⁻¹ Λ Λ⁻¹). R = chol(M) is
applied by BLAS. The mixed corrector polarizes the cone's dder3.
=#
mutable struct DenseRoot{T <: Real, C} <: RootMetric{T}
    v::Vector{T} # u = H⁻¹ (zn + g)
    M::Matrix{T} # H + B[u], overwritten by its Cholesky factor R
    w::C # family scratch
end

DenseRoot{T}(d::Int, w) where {T} = DenseRoot{T, typeof(w)}(zeros(T, d), zeros(T, d, d), w)

dense_root(rm::DenseRoot) = UpperTriangular(rm.M)
inv_root(::DenseRoot) = true

function root_load!(rm::DenseRoot, cone::Cones.Cone, zn::AbstractVector)
    Cones.inv_hess_prod!(rm.v, zn + Cones.grad(cone), cone)
    copyto!(rm.M, Cones.hess(cone).data)
    dense_metric!(rm.M, rm, cone)
    cholesky!(Symmetric(rm.M, :U))
    return rm
end

function root_inv_prod!(prod::AbstractVecOrMat, arr::AbstractVecOrMat, rm::DenseRoot, ::Cones.Cone)
    copyto!(prod, arr)
    return ldiv!(dense_root(rm)', prod)
end

function metric_inv_prod!(prod::AbstractVecOrMat, arr::AbstractVecOrMat, rm::DenseRoot, cone::Cones.Cone)
    root_inv_prod!(prod, arr, rm, cone)
    return ldiv!(dense_root(rm), prod)
end

# B[p, y], y = H⁻¹ q: (dder3(y + t p) - dder3(y - t p)) / 4t, exact for the quadratic dder3, with
# t balancing the two arguments in the metric norm
function root_corr!(out::AbstractVector, p::AbstractVector, q::AbstractVector, rm::DenseRoot, cone::Cones.Cone)
    y = similar(out)
    Cones.inv_hess_prod!(y, q, cone)
    R = dense_root(rm)
    ny = norm(R * y)
    np = norm(R * p)
    (iszero(ny) || iszero(np)) && return fill!(out, 0)
    t = ny / np
    out .= Cones.dder3(cone, y + t * p)
    out .-= Cones.dder3(cone, y - t * p)
    out ./= 4 * t
    return out
end

# dense_metric!(M, rm, cone) adds B[rm.v] to the upper triangle of M
# LinMatrixIneq: the cone keeps the whitened Ãᵢ = L⁻¹ Aᵢ L⁻ᴴ, so B[u]_ij = Re tr(Ãᵢ ω Ãⱼ), ω = Σ uᵢ Ãᵢ
function root_metric(c::Cones.LinMatrixIneq{T, R}) where {T, R}
    return DenseRoot{T}(c.dim, (zeros(R, c.side, c.side), zeros(R, c.side, c.side)))
end

function dense_metric!(M::Matrix, rm::DenseRoot, cone::Cones.LinMatrixIneq)
    As = (cone.is_sparse ? cone.sparsesumAinvAs : cone.densesumAinvAs)
    (ω, C) = rm.w
    fill!(ω, 0)
    for (vi, Ai) in zip(rm.v, As)
        ω .+= vi .* Ai
    end
    @inbounds for j in eachindex(As)
        mul!(C, ω, As[j])
        for i in 1:j
            M[i, j] += real(dot(As[i], C))
        end
    end
    return M
end

# WSOSInterpNonnegative: Λₖ = Pₖ' Diag(x) Pₖ with Aₖ = Lₖ⁻¹ Pₖ' gives rank-one whitened columns
# aᵢaᵢᴴ, so B[u] = Σₖ Re(conj(Kₖ) ∘ Gₖ), Kₖ = AₖᴴAₖ (master's Hessian is Σₖ |Kₖ|²) and
# Gₖ = Aₖᴴ ωₖ Aₖ, ωₖ = Aₖ Diag(u) Aₖᴴ
function root_metric(c::Cones.WSOSInterpNonnegative{T, R}) where {T, R}
    U = c.dim
    w = ([zeros(R, size(P, 2), U) for P in c.Ps], [zeros(R, size(P, 2), size(P, 2)) for P in c.Ps],
        zeros(R, U, U), zeros(R, U, U))
    return DenseRoot{T}(U, w)
end

function dense_metric!(M::Matrix, rm::DenseRoot, cone::Cones.WSOSInterpNonnegative)
    (LUs, LLs, K, G) = rm.w
    @inbounds for k in eachindex(cone.Ps)
        A = cone.ΛFLP[k]
        Cones.partial_lambda!(LUs[k], rm.v, LLs[k], A)
        mul!(G, A', LUs[k])
        mul!(K, A', A)
        @. M += real(conj(K) * G)
    end
    return M
end

# real smat images on an index pattern (rows[k], cols[k]) of the svec coordinates: Λ⁻¹ = Li,
# W = smat(u), Y = Li W Li, and B[u] = (K(Y, Li) + K(Li, Y)) / 2 entrywise, the polarized form of
# master's pattern Hessian
struct PatternPSD{T <: Real}
    rows::Vector{Int}
    cols::Vector{Int}
    W::Matrix{T}
    Y::Matrix{T}
    rt2::T
end

PatternPSD{T}(side::Int, rows, cols) where {T} =
    PatternPSD{T}(rows, cols, zeros(T, side, side), zeros(T, side, side), sqrt(T(2)))

function pattern_metric!(M::Matrix{T}, w::PatternPSD{T}, Li::Matrix{T}, v::AbstractVector{T}) where {T}
    (rows, cols, W, Y, rt2) = (w.rows, w.cols, w.W, w.Y, w.rt2)
    fill!(W, 0)
    @inbounds for (k, (i, j)) in enumerate(zip(rows, cols))
        W[i, j] = W[j, i] = (i == j ? v[k] : v[k] / rt2)
    end
    mul!(Y, Li, W * Li)
    @inbounds for (k2, (i2, j2)) in enumerate(zip(rows, cols)), k1 in 1:k2
        (i1, j1) = (rows[k1], cols[k1])
        M[k1, k2] += if (i1 == j1) && (i2 == j2)
            Y[i1, i2] * Li[i1, i2]
        elseif xor(i1 == j1, i2 == j2)
            rt2 * (Y[i1, i2] * Li[j1, j2] + Li[i1, i2] * Y[j1, j2]) / 2
        else
            (Y[i1, i2] * Li[j1, j2] + Li[i1, i2] * Y[j1, j2] + Y[i1, j2] * Li[j1, i2] +
             Li[i1, j2] * Y[j1, i2]) / 2
        end
    end
    return M
end

function root_metric(c::Cones.PosSemidefTriSparse{Cones.PSDSparseDense, T, T}) where {T}
    return DenseRoot{T}(c.dim, PatternPSD{T}(c.side, c.row_idxs, c.col_idxs))
end

dense_metric!(M::Matrix, rm::DenseRoot, cone::Cones.PosSemidefTriSparse{Cones.PSDSparseDense}) =
    pattern_metric!(M, rm.w, Cones.get_cache(cone).inv_mat, rm.v)

# DoublyNonnegativeTri: the PSD term on the full svec pattern plus the orthant term on the
# off-diagonals, -½ (-log s)'''[v] = v / s³
function root_metric(c::Cones.DoublyNonnegativeTri{T}) where {T}
    s = c.side
    rows = [i for j in 1:s for i in 1:j]
    cols = [j for j in 1:s for i in 1:j]
    return DenseRoot{T}(c.dim, PatternPSD{T}(s, rows, cols))
end

function dense_metric!(M::Matrix, rm::DenseRoot, cone::Cones.DoublyNonnegativeTri)
    LinearAlgebra.copytri!(cone.inv_mat, 'U')
    pattern_metric!(M, rm.w, cone.inv_mat, rm.v)
    @inbounds for i in cone.offdiag_idxs
        M[i, i] += rm.v[i] / cone.point[i]^3
    end
    return M
end
