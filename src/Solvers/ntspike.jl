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
4..7 keep V3 on supported symmetric blocks. On primal NTMixedCone blocks,
  use the polarized corrector at p=s/sqrt(mu) (4,7), exact w (5), or w2 (6).
  6 and 7 impose the secant by a BFGS update. Failed setups use master's block.
8 uses V5 plus the inverse mixed-Jacobian normalization that recovers V3.
9 replays V6 using one cone state. Variants 10..16 stop on a block failure.
10 uses capped V6 and a structured Gram repair. 11/12 use transported N1
with dense/CG division, 13/14 use u5 with dense/CG division. 15/16 also
transport centering for N1/u5 with dense division. All retain native NT on
self-scaled blocks. NT_GEO_GRAM toggles the geometric-mean Gram ablation.
17/20 use repaired polynomial division of degrees 2/4 at N1; 18/19 use
degrees 2/4 at the forward-only fifth-order trial. 21 is its dense control.
22..26 and 28 ablate the polish, radial scale, seed, and numerator transport.
27 transports polynomial centering. 29 applies repaired division to radial
V6's raw tensor. 30/31 control for the polarization coordinates of 25/24.
32/33 apply the polished metric through QRChol's native kernels at w. 33 adds
the polished output and exact small-block division. 34/35 use the same two
equations with a native base factor built from the analytic Gram by QR.
NT_TOA[]: false disables both adjustment directions in CombinedStepper
=#

# Observations only. The round-5 comparison uses the round-4 directions.
const NT_PROFILE = Ref(false)
const NT_SETUP_NS = Ref(UInt64(0))
const NT_DIV_NS = Ref(UInt64(0))
const NT_FAILURE_OBSERVE = Ref{Any}(nothing)
const NT_SEARCH_OBSERVE = Ref{Any}(nothing)
const NT_DIAG = Ref(false)
const NT_STOP = Ref("")
const NT_MATRIX_POINT = Float64[]
const NT_RAW_STATUS = Ref("")
const NT_STAGE = Ref(:none)
const NT_LAST_REJECT = Ref("")
const NT_NATIVE_MATRIX = Ref(true)
const NT_STRUCT_POWER = Ref(true)
nt_r4_candidate(v) = v in (17,18,19,20,21,27,29,32,33,34,35)
nt_r4_use_structured(v) = NT_STRUCT_POWER[] && nt_r4_candidate(v)
nt_r4_gram(c) = nt_gram(c)
const NT_VARIANT = Ref(0)
const NT_CENTER_GRAD = IdDict{Any,Any}()
const NT_QR_SQRT = IdDict{Any,Bool}()
const NT_OBSERVE = Ref{Any}(nothing)
const NT_TOA = Ref(true)
const NT_SCAL = IdDict{Any, Any}()
const NT_FALLBACKS = Ref(0)
const NT_SECANT_ERR = Ref(0.0) # max relative ||W s - z|| seen
const NT_RES0 = Float64[] # relative residual of each first (unrefined) solve
const NT_ITER = Ref(0)
const NT_RES0_EARLY = Ref(0.0) # max relative first-solve residual in iterations <= 10

# Counts refer to attempted outer steps, including a failed final line search.
const NT_COUNTS = Dict{Symbol, Int}()
nt_count!(key, n = 1) = (NT_COUNTS[key] = get(NT_COUNTS, key, 0) + n)

function nt_reset_stats()
    NT_SETUP_NS[] = NT_DIV_NS[] = 0
    NT_STOP[] = ""
    empty!(NT_MATRIX_POINT)
    NT_RAW_STATUS[] = ""
    NT_LAST_REJECT[] = ""
    empty!(NT_COUNTS)
    empty!(NT_BLOCK_ERR)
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
     solver.mu / solver.point.tau[] / solver.point.tau[])

# ---- second-order cone Jordan algebra, coordinate-free in the cone's own coordinates ----
# EpiNormEucl: x = (t, x1), identity e = (1, 0), J = 2ee' - I = diag(1, -I)
# EpiPerSquare (rot): x = (u, v, w), e = (1, 1, 0)/sqrt(2), J = [0 1; 1 0] + (-I)
# x o y = (x'y) e + (e'x) y + (e'y) x - 2 (e'x)(e'y) e; det(x) = x'Jx computed without
# cancellation in each cone's own form

jdet(rot::Bool, x) = (rot ? 2 * x[1] * x[2] - sum(abs2, @view x[3:end]) :
    (x[1] - norm(@view x[2:end])) * (x[1] + norm(@view x[2:end])))

edot(rot::Bool, x::AbstractVector{T}) where {T} = (rot ? (x[1] + x[2]) / sqrt(T(2)) : x[1])

function adde!(rot::Bool, x::AbstractVector{T}, c) where {T}
    if rot
        x[1] += c / sqrt(T(2))
        x[2] += c / sqrt(T(2))
    else
        x[1] += c
    end
    return x
end

# columns of a replaced by J a
function applyJ!(rot::Bool, a::AbstractMatrix)
    if rot
        for j in 1:size(a, 2)
            tmp = a[1, j]
            a[1, j] = a[2, j]
            a[2, j] = tmp
        end
        @views a[3:end, :] .*= -1
    else
        @views a[2:end, :] .*= -1
    end
    return a
end
applyJ(rot::Bool, x::AbstractVector) = vec(applyJ!(rot, reshape(copy(x), :, 1)))

function jsqrt(rot::Bool, x::AbstractVector{T}, detx::T) where {T}
    d = sqrt(detx)
    a = sqrt((edot(rot, x) + d) / 2)
    y = adde!(rot, collect(x), d)
    y ./= 2 * a
    return y
end

jinv(rot::Bool, x::AbstractVector, detx) = applyJ(rot, x) / detx

function jprod(rot::Bool, x::AbstractVector{T}, y::AbstractVector{T}) where {T}
    ex = edot(rot, x)
    ey = edot(rot, y)
    p = ex * y + ey * x
    adde!(rot, p, dot(x, y) - 2 * ex * ey)
    return p
end

# solve lam o x = c
function jdiv(rot::Bool, lam::AbstractVector{T}, c::AbstractVector{T}, detlam::T) where {T}
    x0 = dot(applyJ(rot, lam), c) / detlam
    l0 = edot(rot, lam)
    c0 = edot(rot, c)
    x = (c - x0 * lam) / l0
    adde!(rot, x, x0 - (c0 - x0 * l0) / l0)
    return x
end

# P(x) arr = 2 x x' arr - det(x) J arr (columns of arr)
function jP!(rot::Bool, prod::AbstractMatrix{T}, arr::AbstractMatrix{T}, x::AbstractVector{T}, detx::T) where {T}
    Ja = applyJ!(rot, Matrix(arr))
    xa = arr' * x
    mul!(prod, x, xa')
    prod .*= 2
    prod .-= detx .* Ja
    return prod
end
jP(rot::Bool, x, detx, a::AbstractVector) =
    vec(jP!(rot, zeros(eltype(a), length(a), 1), reshape(collect(a), :, 1), x, detx))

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
    u::Vector{T} # W = P(u)
    detu::T
    r::Vector{T} # R = P(r) = W^(1/2)
    detr::T
    lam::Vector{T} # R s = R^-1 z
    detlam::T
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
    # determinants are propagated multiplicatively from det(s), det(z)
    # (det(P(x) y) = det(x)^2 det(y)), avoiding cancellation
    s = collect(s0)
    z = collect(z0)
    ds = jdet(rot, s)
    dz = jdet(rot, z)
    (ds > 0 && dz > 0 && edot(rot, s) > 0 && edot(rot, z) > 0) || return nothing
    detzr = sqrt(dz)
    zr = jsqrt(rot, z, dz)
    a = jP(rot, zr, detzr, s)
    deta = dz * ds
    rtdeta = sqrt(deta)
    b = jinv(rot, jsqrt(rot, a, deta), rtdeta)
    u = jP(rot, zr, detzr, b)
    detu = dz / rtdeta
    edot(rot, u) > 0 || return nothing
    detr = sqrt(detu)
    r = jsqrt(rot, u, detu)
    lam = jP(rot, r, detr, s)
    return NTSOC{T}(rot, u, detu, r, detr, lam, detu * ds)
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
    p = jP!(sc.rot, zeros(eltype(x), size(asmat(arr))), Matrix(asmat(arr)), x, detx)
    copyto!(prod, p)
    return prod
end
nt_prod!(prod, arr, sc::NTSOC) = nt_soc_apply!(prod, arr, sc, sc.u, sc.detu)
# R = P(r), P(r)^2 = P(r^2) = P(u) = W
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
    rot = sc.rot
    a = jP(rot, sc.r, sc.detr, collect(ds0))
    rinv = jinv(rot, sc.r, sc.detr) # P(r)^-1 = P(r^-1), det(r^-1) = 1/det(r)
    b = jP(rot, rinv, inv(sc.detr), collect(dz0))
    c = jdiv(rot, sc.lam, jprod(rot, a, b), sc.detlam)
    return -jP(rot, sc.r, sc.detr, c)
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

include("ntmixed.jl")
include("ntround3.jl")
include("ntpowergram.jl")
include("ntround6.jl")

# ---- refresh per iteration ----

const NT_BLOCK_ERR = Dict{Symbol,Float64}()
function nt_secant!(Ws, z, key)
    err = Float64(norm(Ws - z) / norm(z))
    NT_SECANT_ERR[] = max(NT_SECANT_ERR[], err)
    NT_BLOCK_ERR[key] = max(get(NT_BLOCK_ERR, key, 0.0), err)
end

function nt_update!(solver::Solver{T}) where {T}
    empty!(NT_SCAL)
    empty!(NT_CENTER_GRAD)
    empty!(NT_QR_SQRT)
    isnothing(NT_OBSERVE[]) || NT_OBSERVE[](solver)
    NT_ITER[] += 1
    NT_VARIANT[] >= 2 || return
    @assert solver.syssolver isa QRCholDenseSystemSolver
    point = solver.point
    for (k, cone_k) in enumerate(solver.model.cones)
        Cones.use_dual_barrier(cone_k) && continue
        s = point.primal_views[k]
        z = point.dual_views[k]
        mixed = NT_VARIANT[] >= 4 && cone_k isa NTMixedCone
        if mixed && nt_r4_candidate(NT_VARIANT[]) && NT_NATIVE_MATRIX[] && cone_k isa Cones.EpiTrRelEntropyTri
            continue
        end
        if mixed
            nt_count!(:target_blocks)
            scaling = NT_REFERENCE_BITS[] > 0 && NT_VARIANT[] != 4 ? nt_reference_scaling : nt_mixed_scaling
            if NT_VARIANT[] >= 10
                NT_CENTER_GRAD[cone_k] = copy(Cones.grad(cone_k))
                sc = nt_fixed_scaling(cone_k,s,z,solver.mu,NT_VARIANT[],length(solver.syssolver.Q2div))
                NT_QR_SQRT[cone_k] = !(sc isa NTNativePolish) || !isempty(sc.factor_axis)
            elseif NT_VARIANT[] == 9
                # Preserve V6's sqrt/product choice at the accepted point.
                NT_CENTER_GRAD[cone_k] = copy(Cones.grad(cone_k))
                original = copy(cone_k.point)
                sys = solver.syssolver
                if !isempty(sys.Q2div)
                    NT_QR_SQRT[cone_k] = Cones.use_sqrt_hess_oracles(length(sys.Q2div), cone_k)
                end
                sc = scaling(cone_k, s, z, solver.mu, 9)
                # Only the historical V6 substitution needs the original point.
                if isnothing(sc)
                    nt_load_w!(cone_k, original) || error("accepted point lost")
                    delete!(NT_QR_SQRT, cone_k)
                end
            else
                sc = scaling(cone_k, s, z, solver.mu, NT_VARIANT[])
            end
        else
            sc = nt_scaling(cone_k, s, z)
        end
        if sc === nothing
            if mixed
                nt_count!(:dense_fallback)
                Ws = Cones.hess_prod!(zeros(T, length(s)), s, cone_k)
                nt_secant!(Ws, z, :mixed_secant)
            elseif cone_k isa Union{Cones.Nonnegative, Cones.EpiNormEucl, Cones.EpiPerSquare, Cones.PosSemidefTri}
                NT_FALLBACKS[] += 1
            end
            continue
        end
        Ws = nt_prod!(zeros(T, length(s)), collect(s), sc)
        nt_secant!(Ws, z, mixed ? :mixed_secant : :symmetric_secant)
        mixed && nt_secant!(Ws, z, :accepted_secant)
        NT_SCAL[cone_k] = sc
    end
    return
end

nt_get(cone) = (NT_VARIANT[] >= 2 ? get(NT_SCAL, cone, nothing) : nothing)
