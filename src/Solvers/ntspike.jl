#=
NT-scaling spike (experimental, not for merge)

NT_VARIANT[]:
0 master
1 tau-kap row linearized as kap/tau (instead of mu/tau^2), Mehrotra-type kap
  second-order term -dtau*dkap/tau in both adjustment directions
2 variant 1 plus Nesterov-Todd scaling W (W s = z) in place of mu*H(s) in the
  system solver LHS for Nonnegative, EpiNormEucl, EpiPerSquare, real PosSemidefTri
  (adjustment RHS for cones stays as master: mu*H(s)*ds + dder3)
3 variant 2 plus NT-consistent (Jordan/Mehrotra) second-order terms for those
  cones in both adjustment directions: -R'(lam \ ((R ds) o (R^-T dz)))
NT_TOA[]: false disables both adjustment directions in CombinedStepper
=#

const NT_VARIANT = Ref(0)
const NT_TOA = Ref(true)
const NT_SCAL = IdDict{Any, Any}()
const NT_FALLBACKS = Ref(0)
const NT_SECANT_ERR = Ref(0.0) # max relative ||W s - z|| seen
const NT_RES0 = Float64[] # relative residual of each first (unrefined) solve
const NT_ITER = Ref(0)
const NT_RES0_EARLY = Ref(0.0) # max relative first-solve residual in iterations <= 10

function nt_reset_stats()
    NT_FALLBACKS[] = 0
    NT_SECANT_ERR[] = 0.0
    empty!(NT_RES0)
    NT_ITER[] = 0
    NT_RES0_EARLY[] = 0.0
    empty!(NT_SCAL)
    return
end

taukap_coef(solver::Solver) =
    (NT_VARIANT[] >= 1 ? solver.point.kap[] / solver.point.tau[] :
     solver.mu / abs2(solver.point.tau[]))

# ---- second-order cone Jordan algebra (x = (x0, x1)) ----

jdet(x::AbstractVector) = (x[1] - norm(@view x[2:end])) * (x[1] + norm(@view x[2:end]))

function jsqrt(x::AbstractVector{T}) where {T}
    d = sqrt(jdet(x))
    a = sqrt((x[1] + d) / 2)
    y = similar(x, length(x))
    y[1] = a
    @views @. y[2:end] = x[2:end] / (2 * a)
    return y
end

function jinv(x::AbstractVector{T}) where {T}
    d = jdet(x)
    y = x / d
    @views y[2:end] .*= -1
    return y
end

function jprod(x::AbstractVector{T}, y::AbstractVector{T}) where {T}
    p = similar(x, length(x))
    p[1] = dot(x, y)
    @views @. p[2:end] = x[1] * y[2:end] + y[1] * x[2:end]
    return p
end

# solve lam o x = c
function jdiv(lam::AbstractVector{T}, c::AbstractVector{T}) where {T}
    x = similar(c, length(c))
    @views x[1] = (lam[1] * c[1] - dot(lam[2:end], c[2:end])) / jdet(lam)
    @views @. x[2:end] = (c[2:end] - x[1] * lam[2:end]) / lam[1]
    return x
end

# prod = P(x) arr = 2 x x' arr - det(x) J arr (columns of arr)
function jP!(prod::AbstractMatrix{T}, arr::AbstractMatrix{T}, x::AbstractVector{T}, detx::T) where {T}
    xa = arr' * x
    mul!(prod, x, xa')
    prod .*= 2
    @views @. prod[1, :] -= detx * arr[1, :]
    @views @. prod[2:end, :] += detx * arr[2:end, :]
    return prod
end
jP(x, detx, a::AbstractVector) = vec(jP!(zeros(eltype(a), length(a), 1), reshape(collect(a), :, 1), x, detx))

const RT2INV = inv(sqrt(2.0))

function rot!(a::AbstractVecOrMat)
    @views for j in 1:size(a, 2)
        (p, q) = (a[1, j], a[2, j])
        a[1, j] = (p + q) * RT2INV
        a[2, j] = (p - q) * RT2INV
    end
    return a
end

asmat(a::AbstractVector) = reshape(a, :, 1)
asmat(a::AbstractMatrix) = a

# ---- scalings ----

struct NTNonneg{T}
    w::Vector{T}
    rtw::Vector{T}
    s::Vector{T}
end

struct NTSOC{T}
    rot::Bool
    u::Vector{T} # W = P(u) in SOC coordinates
    detu::T
    r::Vector{T} # R = P(r) = W^(1/2)
    detr::T
    lam::Vector{T} # R s = R^-1 z
end

struct NTPSD{T}
    side::Int
    rt2::T
    G::Matrix{T} # G Σ G' = S, G' Z G = Σ
    Ginv::Matrix{T} # R[D] = Ginv D Ginv'
    lam::Vector{T} # Σ
end

function nt_scaling(cone::Cones.Nonnegative{T}, s, z) where {T}
    w = z ./ s
    return NTNonneg{T}(w, sqrt.(w), copy(s))
end

function nt_soc(rot::Bool, s0::AbstractVector{T}, z0::AbstractVector{T}) where {T}
    s = collect(s0)
    z = collect(z0)
    if rot
        rot!(s)
        rot!(z)
    end
    (jdet(s) > 0 && jdet(z) > 0 && s[1] > 0 && z[1] > 0) || return nothing
    zr = jsqrt(z)
    detzr = sqrt(jdet(z))
    a = jP(zr, detzr, s)
    jdet(a) > 0 || return nothing
    b = jinv(jsqrt(a))
    u = jP(zr, detzr, b)
    detu = jdet(u)
    (detu > 0 && u[1] > 0) || return nothing
    r = jsqrt(u)
    detr = sqrt(detu)
    lam = jP(r, detr, s)
    return NTSOC{T}(rot, u, detu, r, detr, lam)
end

nt_scaling(cone::Cones.EpiNormEucl, s, z) = nt_soc(false, s, z)
nt_scaling(cone::Cones.EpiPerSquare, s, z) = nt_soc(true, s, z)

function nt_scaling(cone::Cones.PosSemidefTri{T, T}, s, z) where {T <: Real}
    side = cone.side
    S = Symmetric(Cones.svec_to_smat!(zeros(T, side, side), collect(s), cone.rt2), :U)
    Z = Symmetric(Cones.svec_to_smat!(zeros(T, side, side), collect(z), cone.rt2), :U)
    cS = cholesky(S; check = false)
    cZ = cholesky(Z; check = false)
    (issuccess(cS) && issuccess(cZ)) || return nothing
    LS = cS.L
    F = svd(Matrix(cZ.U * LS)) # L_Z' L_S = U Σ V'
    all(>(0), F.S) || return nothing
    G = (LS * F.V) * Diagonal(inv.(sqrt.(F.S)))
    Ginv = Diagonal(sqrt.(F.S)) * (F.Vt / LS)
    return NTPSD{T}(side, cone.rt2, G, Ginv, F.S)
end

nt_scaling(cone, s, z) = nothing

# prod = W arr
function nt_prod!(prod, arr, sc::NTNonneg)
    @. prod = sc.w * arr
    return prod
end

# prod = R arr with R' R = W
function nt_sqrt_prod!(prod, arr, sc::NTNonneg)
    @. prod = sc.rtw * arr
    return prod
end

function nt_soc_apply!(prod, arr, sc::NTSOC, x, detx)
    a = Matrix(asmat(arr))
    sc.rot && rot!(a)
    p = similar(a)
    jP!(p, a, x, detx)
    sc.rot && rot!(p)
    copyto!(prod, p)
    return prod
end
nt_prod!(prod, arr, sc::NTSOC) = nt_soc_apply!(prod, arr, sc, sc.u, sc.detu)
# R = P(r) Rot (rotation applied after for symmetric form Rot P(r) Rot; R'R is the same)
nt_sqrt_prod!(prod, arr, sc::NTSOC) = nt_soc_apply!(prod, arr, sc, sc.r, sc.detr)

function nt_psd_apply!(prod, arr, sc::NTPSD{T}, op) where {T}
    side = sc.side
    M = zeros(T, side, side)
    pm = asmat(prod)
    am = asmat(arr)
    for j in 1:size(am, 2)
        Cones.svec_to_smat!(M, am[:, j], sc.rt2)
        D = Symmetric(M, :U)
        E = op(D)
        E = (E + E') / 2
        Cones.smat_to_svec!(view(pm, :, j), E, sc.rt2)
    end
    return prod
end
nt_prod!(prod, arr, sc::NTPSD) = nt_psd_apply!(prod, arr, sc, D -> sc.Ginv' * ((sc.Ginv * D * sc.Ginv') * sc.Ginv))
nt_sqrt_prod!(prod, arr, sc::NTPSD) = nt_psd_apply!(prod, arr, sc, D -> sc.Ginv * D * sc.Ginv')

# NT-consistent second-order term: -R'(lam \ ((R ds) o (R^-T dz)))
function nt_corr(sc::NTNonneg, ds, dz)
    return -ds .* dz ./ sc.s
end

function nt_corr(sc::NTSOC{T}, ds0, dz0) where {T}
    ds = collect(ds0)
    dz = collect(dz0)
    if sc.rot
        rot!(ds)
        rot!(dz)
    end
    a = jP(sc.r, sc.detr, ds)
    rinv = jinv(sc.r) # P(r)^-1 = P(r^-1), det(r^-1) = 1/det(r)
    b = jP(rinv, inv(sc.detr), dz)
    c = jdiv(sc.lam, jprod(a, b))
    out = -jP(sc.r, sc.detr, c)
    sc.rot && rot!(out)
    return out
end

function nt_corr(sc::NTPSD{T}, ds, dz) where {T}
    side = sc.side
    DS = Symmetric(Cones.svec_to_smat!(zeros(T, side, side), collect(ds), sc.rt2), :U)
    DZ = Symmetric(Cones.svec_to_smat!(zeros(T, side, side), collect(dz), sc.rt2), :U)
    A = sc.Ginv * DS * sc.Ginv'
    B = sc.G' * DZ * sc.G
    C = (A * B + B * A) / 2
    lam = sc.lam
    X = [2 * C[i, j] / (lam[i] + lam[j]) for i in 1:side, j in 1:side]
    E = -(sc.Ginv' * X * sc.Ginv)
    E = (E + E') / 2
    return Cones.smat_to_svec!(zeros(T, length(ds)), E, sc.rt2)
end

# ---- refresh per iteration ----

function nt_update!(solver::Solver{T}) where {T}
    empty!(NT_SCAL)
    NT_ITER[] += 1
    NT_VARIANT[] >= 2 || return
    @assert solver.syssolver isa QRCholDenseSystemSolver
    point = solver.point
    for (k, cone_k) in enumerate(solver.model.cones)
        Cones.use_dual_barrier(cone_k) && continue
        s = point.primal_views[k]
        z = point.dual_views[k]
        sc = nt_scaling(cone_k, s, z)
        if sc === nothing
            if cone_k isa Union{Cones.Nonnegative, Cones.EpiNormEucl, Cones.EpiPerSquare, Cones.PosSemidefTri}
                NT_FALLBACKS[] += 1
            end
            continue
        end
        Ws = nt_prod!(zeros(T, length(s)), collect(s), sc)
        NT_SECANT_ERR[] = max(NT_SECANT_ERR[], Float64(norm(Ws - z) / norm(z)))
        NT_SCAL[cone_k] = sc
    end
    return
end

nt_get(cone) = (NT_VARIANT[] >= 2 ? get(NT_SCAL, cone, nothing) : nothing)
