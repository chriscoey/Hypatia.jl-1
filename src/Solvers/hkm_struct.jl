#=
Structured Float64 oracles for the intrinsic HKM metric (research spike).

One primitive per family, M(v) = -1/2 F'''(x)[H(x)^-1 v, ., .] (a d x d matrix, linear in
v), formed without the inverse of the dense Hessian and without the subtraction H - ...:
the metric is M(zn) and the mixed corrector is M(P_z) * P_s.

Symmetric cones (EpiNormEucl, EpiPerSquare): F = -log det(x) + const in the Jordan algebra
of the second-order cone, and M(v) is the Jordan triple product {x^-1, ., v} (soc_M).
EpiPerSquare is the SOC under the symmetric orthogonal map T = [1 1; 1 -1]/sqrt(2) + I.

Barriers F = -log zeta(x) - sum_i c_i log x_i (HypoPerLog, GeneralizedPower):
    a = grad zeta / zeta, Q = hess zeta / zeta, T[h] = D^3 zeta[h] / zeta,
    H = a a' - Q + Diag(c / x^2),
    -1/2 F'''[h] = s a a' - (q a' + a q') / 2 + T[h] / 2 - s Q / 2 + Diag(c h / x^3),
    s = a'h, q = Q h;
H^-1 v by the bordered system [K a; a' -1] [w; t] = [v; 0], K = Diag(c / x^2) - Q,
which never forms the 1/zeta^2 rank-one term.
=#

const HKM_ZBIG = Ref(false)

hkm_has_struct(::Cones.Cone) = false
hkm_has_struct(::Cones.EpiNormEucl) = true
hkm_has_struct(::Cones.EpiPerSquare) = true
hkm_has_struct(::Cones.HypoPerLog) = true
hkm_has_struct(::Cones.GeneralizedPower) = true

# SOC: with R = Diag(1, -1, ..., -1), det(x) = x'R x, xi = R x / det(x) and the polarized
# quadratic representation P(a, b) = a b' + b a' - (a'R b) R, H = 2 P(xi) and
# M(v) = P(xi, v) = (R x v' + v x' R - (x'v) R) / det(x)
function soc_M(x::AbstractVector{T}, v::AbstractVector{T}) where {T}
    nw = norm(view(x, 2:length(x)))
    det = (x[1] - nw) * (x[1] + nw)
    Rx = copy(x)
    @views Rx[2:end] .*= -1
    M = Rx * v' + v * Rx'
    xv = dot(x, v)
    M[1, 1] -= xv
    for i in 2:length(x)
        M[i, i] += xv
    end
    return M ./ det
end

function rsoc_T(v::AbstractVector{T}) where {T}
    out = copy(v)
    r = inv(sqrt(T(2)))
    out[1] = (v[1] + v[2]) * r
    out[2] = (v[1] - v[2]) * r
    return out
end
function rsoc_TmT(A::AbstractMatrix)
    B = similar(A)
    for j in 1:size(A, 2)
        B[:, j] = rsoc_T(A[:, j])
    end
    for i in 1:size(A, 1)
        B[i, :] = rsoc_T(B[i, :])
    end
    return B
end

hkm_M(c::Cones.EpiNormEucl, v) = soc_M(c.point, v)
hkm_M(c::Cones.EpiPerSquare, v) = rsoc_TmT(soc_M(rsoc_T(c.point), rsoc_T(v)))

# zeta-template data: (zeta, grad zeta, hess zeta, h -> D^3 zeta[h], c)
function hkm_zeta(cone::Cones.HypoPerLog{T}) where {T}
    x = cone.point
    u = x[1]; v = x[2]; w = x[3:end]; d = length(w)
    ϕ = sum(log(wi / v) for wi in w)
    ζ = v * ϕ - u
    if HKM_ZBIG[] # diagnostic only: zeta and phi of the Float64 point at 256 bits
        (ϕ, ζ) = setprecision(BigFloat, 256) do
            ϕb = sum(log(big(wi) / big(v)) for wi in w)
            (T(ϕb), T(big(v) * ϕb - big(u)))
        end
    end
    n = length(x)
    gz = vcat(-one(T), ϕ - d, v ./ w)
    Hz = zeros(T, n, n)
    Hz[2, 2] = -d / v
    for i in 1:d
        Hz[2, 2 + i] = Hz[2 + i, 2] = inv(w[i])
        Hz[2 + i, 2 + i] = -v / abs2(w[i])
    end
    function D3(h)
        Tm = zeros(T, n, n)
        Tm[2, 2] = d * h[2] / abs2(v)
        for i in 1:d
            Tm[2, 2 + i] = Tm[2 + i, 2] = -h[2 + i] / abs2(w[i])
            Tm[2 + i, 2 + i] = -h[2] / abs2(w[i]) + 2 * v * h[2 + i] / w[i]^3
        end
        return Tm
    end
    c = vcat(zero(T), ones(T, n - 1))
    return (ζ, gz, Hz, D3, c)
end

function hkm_zeta(cone::Cones.GeneralizedPower{T}) where {T}
    x = cone.point
    α = cone.α
    m = length(α)
    n = length(x)
    u = x[1:m]; w = x[(m + 1):end]
    P = exp(2 * sum(α[i] * log(u[i]) for i in 1:m))
    ζ = P - sum(abs2, w)
    b = 2 .* α ./ u
    gz = vcat(P .* b, -2 .* w)
    Hz = zeros(T, n, n)
    Hz[1:m, 1:m] .= P .* (b * b' - Diagonal(b ./ u))
    for j in (m + 1):n
        Hz[j, j] = -2
    end
    function D3(h)
        hu = h[1:m]
        bu = b ./ u
        r = bu .* hu
        Tm = zeros(T, n, n)
        Tm[1:m, 1:m] .= P .* (dot(b, hu) .* (b * b' - Diagonal(bu)) .- r * b' .- b * r' .+
            Diagonal(2 .* b .* hu ./ abs2.(u)))
        return Tm
    end
    c = vcat(one(T) .- α, zeros(T, n - m))
    return (ζ, gz, Hz, D3, c)
end

function zeta_hinv(cone, v)
    (ζ, gz, Hz, _, c) = hkm_zeta(cone)
    x = cone.point
    n = length(x)
    a = gz / ζ
    K = Diagonal([iszero(ci) ? zero(ci) : ci / abs2(xi) for (ci, xi) in zip(c, x)]) - Hz / ζ
    A = zeros(eltype(x), n + 1, n + 1)
    A[1:n, 1:n] .= K
    A[1:n, n + 1] .= a
    A[n + 1, 1:n] .= a
    A[n + 1, n + 1] = -1
    return (lu(A) \ vcat(v, 0))[1:n]
end

function zeta_bmat(cone, h)
    (ζ, gz, Hz, D3, c) = hkm_zeta(cone)
    x = cone.point
    a = gz / ζ
    Q = Hz / ζ
    s = dot(a, h)
    q = Q * h
    B = s * (a * a') - (q * a' + a * q') / 2 + D3(h) / (2 * ζ) - (s / 2) * Q +
        Diagonal([iszero(ci) ? zero(ci) : ci * hi / xi^3 for (ci, hi, xi) in zip(c, h, x)])
    return (B + B') / 2
end

hkm_M(c::Union{Cones.HypoPerLog, Cones.GeneralizedPower}, zn) = zeta_bmat(c, zeta_hinv(c, zn))

# real PSD: M(V) = svec((X^-1 V Z + Z V X^-1) / 2), Z = smat(v), the HKM operator; formed by
# columns here (O(d n^3)), entrywise as a two-factor symmetric Kronecker product when shipped
hkm_has_struct(::Cones.PosSemidefTri{T, T}) where {T} = true
function hkm_M(c::Cones.PosSemidefTri{T, T}, v) where {T}
    n = c.side
    d = length(v)
    rt2 = sqrt(T(2))
    X = zeros(T, n, n)
    Cones.svec_to_smat!(X, c.point, rt2)
    Z = zeros(T, n, n)
    Cones.svec_to_smat!(Z, v, rt2)
    Z = Matrix(Symmetric(Z, :U))
    Xi = Matrix(inv(cholesky(Symmetric(X, :U))))
    M = zeros(T, d, d)
    E = zeros(T, n, n)
    e = zeros(T, d)
    col = zeros(T, d)
    for j in 1:d
        e[j] = 1
        Cones.svec_to_smat!(E, e, rt2)
        P = Xi * Matrix(Symmetric(E, :U)) * Z
        Cones.smat_to_svec!(col, (P + P') / 2, rt2)
        M[:, j] .= col
        e[j] = 0
    end
    return (M + M') / 2
end
