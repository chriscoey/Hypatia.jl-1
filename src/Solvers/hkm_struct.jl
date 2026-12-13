#=
Structured Float64 oracles for the intrinsic HKM metric (research spike).

Two primitives per family, neither forming the inverse of the dense Hessian:
    hkm_hinv(cone, v)  = H(x)^-1 v
    hkm_bmat(cone, h)  = -1/2 F'''(x)[h, ., .]   (a d x d matrix)
so that M = hkm_bmat(cone, hkm_hinv(cone, zn)) with no subtraction H - ..., and the
mixed corrector is hkm_bmat(cone, hkm_hinv(cone, P_z)) * P_s.

Symmetric cones (EpiNormEucl, EpiPerSquare): Jordan algebra of the second-order cone,
F = -log det(x) + const, H = 2 P(x^-1), H^-1 = P(x) / 2, and
    -1/2 F'''(x)[h] = 2 (L(y) L(xi) + L(xi) L(y) - L(xi o y)),  xi = x^-1,  y = P(xi) h,
so M = L(zn) L(xi) + L(xi) L(zn) - L(xi o zn) (y = zn / 2), the Jordan triple product.
EpiPerSquare is the SOC under the symmetric orthogonal map T = [1 1; 1 -1]/sqrt(2) + I.

Barriers F = -log zeta(x) - sum_i c_i log x_i (HypoPerLog, GeneralizedPower):
    a = grad zeta / zeta, Q = hess zeta / zeta, T[h] = D^3 zeta[h] / zeta,
    H = a a' - Q + Diag(c / x^2),
    -1/2 F'''[h] = s a a' - (q a' + a q') / 2 + T[h] / 2 - s Q / 2 + Diag(c h / x^3),
    s = a'h, q = Q h;
H^-1 v by the bordered system [K a; a' -1] [w; t] = [v; 0], K = Diag(c / x^2) - Q,
which never forms the 1/zeta^2 rank-one term.
=#

hkm_has_struct(::Cones.Cone) = false
hkm_has_struct(::Cones.EpiNormEucl) = true
hkm_has_struct(::Cones.EpiPerSquare) = true
hkm_has_struct(::Cones.HypoPerLog) = true
hkm_has_struct(::Cones.GeneralizedPower) = true

# SOC Jordan algebra in Euclidean coordinates
function soc_arrow(a::AbstractVector{T}) where {T}
    d = length(a)
    L = Matrix{T}(I * a[1], d, d)
    @views L[1, 2:end] .= a[2:end]
    @views L[2:end, 1] .= a[2:end]
    return L
end
soc_prod(a, b) = vcat(dot(a, b), a[1] * b[2:end] + b[1] * a[2:end])
function soc_inv(x::AbstractVector{T}) where {T}
    nw = norm(view(x, 2:length(x)))
    det = (x[1] - nw) * (x[1] + nw)
    xi = -x / det
    xi[1] = x[1] / det
    return xi
end
soc_P(a) = (La = soc_arrow(a); 2 * La * La - soc_arrow(soc_prod(a, a)))

soc_hinv(x, v) = soc_P(x) * v / 2
function soc_bmat_y(x, y)
    xi = soc_inv(x)
    Lx = soc_arrow(xi)
    Ly = soc_arrow(y)
    B = Ly * Lx + Lx * Ly - soc_arrow(soc_prod(xi, y))
    return (B + B') / 2
end
# -1/2 F'''[h] = 2 (triple with y = P(xi) h)
soc_bmat(x, h) = 2 * soc_bmat_y(x, soc_P(soc_inv(x)) * h)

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

hkm_hinv(c::Cones.EpiNormEucl, v) = soc_hinv(c.point, v)
hkm_bmat(c::Cones.EpiNormEucl, h) = soc_bmat(c.point, h)
hkm_M(c::Cones.EpiNormEucl, zn) = soc_bmat_y(c.point, zn) # triple product, y = zn / 2 times 2
hkm_hinv(c::Cones.EpiPerSquare, v) = rsoc_T(soc_hinv(rsoc_T(c.point), rsoc_T(v)))
hkm_bmat(c::Cones.EpiPerSquare, h) = rsoc_TmT(soc_bmat(rsoc_T(c.point), rsoc_T(h)))
hkm_M(c::Cones.EpiPerSquare, zn) = rsoc_TmT(soc_bmat_y(rsoc_T(c.point), rsoc_T(zn)))

# zeta-template data: (zeta, grad zeta, hess zeta, h -> D^3 zeta[h], c)
function hkm_zeta(cone::Cones.HypoPerLog{T}) where {T}
    x = cone.point
    u = x[1]; v = x[2]; w = x[3:end]; d = length(w)
    ϕ = sum(log(wi / v) for wi in w)
    ζ = v * ϕ - u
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
    K = Diagonal(c ./ abs2.(x)) - Hz / ζ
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
        Diagonal(c .* h ./ x .^ 3)
    return (B + B') / 2
end

hkm_hinv(c::Union{Cones.HypoPerLog, Cones.GeneralizedPower}, v) = zeta_hinv(c, v)
hkm_bmat(c::Union{Cones.HypoPerLog, Cones.GeneralizedPower}, h) = zeta_bmat(c, h)
hkm_M(c::Union{Cones.HypoPerLog, Cones.GeneralizedPower}, zn) = zeta_bmat(c, zeta_hinv(c, zn))
