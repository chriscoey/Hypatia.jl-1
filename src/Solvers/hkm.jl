#=
Intrinsic HKM directions: dense reference implementation (research spike).

Per cone, in normalized coordinates (x = cone point, zn = opposite variable / sqrt(mu)):
    M = -1/2 F'''(x)[H^-1 zn, ., .] = H + B_x[H^-1 (zn + g), .],
where B_x[a, b] = -1/2 F'''(x)[a, b, .] is obtained by polarizing `Cones.dder3`
(dder3(h) = -1/2 F'''(x)[h, h, .]). M replaces H(x) = mu * H(s) in the KKT system;
for dual-barrier cones the roles of s and z are exchanged, as in master.
The (tau, kappa) block uses kappa / tau in place of mu / tau^2.
=#

const HKM_ON = Ref(false)
const HKM_BIG = Ref(false) # assemble M and the corrector in BigFloat where a twin cone exists
# HKM_MODE: :f64 (dense polarization), :big (twin M + corrector), :bigM (twin M only),
# :bigcorr (twin corrector only), :big_u (twin u = H^-1 (zn + g) only), :big_contr (twin
# contraction B[u, .] of the Float64 u only), :big_sub (twin H and B[u] rounded separately,
# summed in Float64), :struct (structured Float64 oracles, hkm_struct.jl)
const HKM_MODE = Ref(:f64)
hkm_twin_mode() = HKM_BIG[] || HKM_MODE[] in (:big, :bigM, :bigcorr, :big_u, :big_contr, :big_sub)
const HKM_BLOCKS = IdDict{Any, Any}()
# HKM_DIAG: per-iteration secant/gap diagnostics and traces (off for CPU timing)
const HKM_DIAG = Ref(true)
# :dual mode: M = H + B[u, .] and the corrector B[p, w] from a caller-supplied derivative of
# dder3 (HKM_EXT_M[](cone, u, H) -> M, HKM_EXT_CORR[](cone, p, w) -> B[p, w]); keeps
# the AD dependency out of the package
const HKM_EXT_M = Ref{Any}(nothing)
const HKM_EXT_CORR = Ref{Any}(nothing)
const HKM_STATS = Dict{Symbol, Any}()

function hkm_reset_stats()
    empty!(HKM_STATS)
    HKM_STATS[:secant] = 0.0 # max relative secant error ||M x - zn||_{H^-1} / ||zn||_{H^-1}
    HKM_STATS[:gap_id] = 0.0 # max |mu+ / mu - expected| over accepted steps
    HKM_STATS[:alphas] = Float64[]
    HKM_STATS[:prox] = Float64[]
    HKM_STATS[:corr_share] = Float64[]
    HKM_STATS[:modes] = String[]
    HKM_STATS[:chol_fail] = 0
    HKM_STATS[:no_dder3] = 0
    HKM_STATS[:metric_time] = 0.0
    HKM_STATS[:dder3_calls] = 0
    HKM_STATS[:it_secant] = 0.0 # forward secant error, max over cones, this iteration
    HKM_STATS[:it_secbwd] = 0.0 # backward secant error ||Mx - zn|| / (||M|| ||x|| + ||zn||)
    HKM_STATS[:it_cholfail] = 0
    HKM_STATS[:it_floor] = 0.0 # same forward measure for master's identity H x = -g
    HKM_STATS[:secbwd] = 0.0
    HKM_STATS[:trace] = Any[]
    return
end
hkm_reset_stats()

# B_x[a, b] = -1/2 F'''(x)[a, b, .] by polarization of dder3, with the two arguments
# balanced in the local norm given by the dense Hessian H
function hkm_bilin!(
    out::AbstractVector{T},
    cone::Cones.Cone{T},
    a::AbstractVector{T},
    b::AbstractVector{T},
    H::AbstractMatrix{T},
    t1::Vector{T},
    t2::Vector{T},
) where {T <: Real}
    na = sqrt(abs(dot(a, H, a)))
    nb = sqrt(abs(dot(b, H, b)))
    if iszero(na) || iszero(nb) || !isfinite(na) || !isfinite(nb)
        fill!(out, 0)
        return out
    end
    t = na / nb
    @. t1 = a + t * b
    copyto!(t2, Cones.dder3(cone, t1))
    @. t1 = a - t * b
    d2 = Cones.dder3(cone, t1)
    @. out = (t2 - d2) / (4 * t)
    HKM_STATS[:dder3_calls] += 2
    return out
end

mutable struct HKMBlock{T <: Real}
    H::Matrix{T}
    M::Matrix{T}
    fact::Any
    t1::Vector{T}
    t2::Vector{T}
    t3::Vector{T}
    twin::Any
    Hbig::Any
end

hkm_twin(::Cones.Cone) = nothing
hkm_twin(c::Cones.HypoPerLog) = Cones.HypoPerLog{BigFloat}(c.dim; use_dual = c.use_dual_barrier)
hkm_twin(c::Cones.EpiNormEucl) = Cones.EpiNormEucl{BigFloat}(c.dim)
hkm_twin(c::Cones.EpiPerSquare) = Cones.EpiPerSquare{BigFloat}(c.dim)
hkm_twin(c::Cones.GeneralizedPower) =
    Cones.GeneralizedPower{BigFloat}(big.(c.α), c.n; use_dual = c.use_dual_barrier)
hkm_twin(c::Cones.PosSemidefTri{T, T}) where {T} = Cones.PosSemidefTri{BigFloat, BigFloat}(c.dim)
hkm_twin(c::Cones.HypoPerLogdetTri{T, T}) where {T} =
    Cones.HypoPerLogdetTri{BigFloat, BigFloat}(c.dim; use_dual = c.use_dual_barrier)
hkm_twin(c::Cones.HypoRootdetTri{T, T}) where {T} =
    Cones.HypoRootdetTri{BigFloat, BigFloat}(c.dim; use_dual = c.use_dual_barrier)
hkm_twin(c::Cones.HypoGeoMean) = Cones.HypoGeoMean{BigFloat}(c.dim; use_dual = c.use_dual_barrier)
hkm_twin(c::Cones.WSOSInterpNonnegative{T, T}) where {T} = Cones.WSOSInterpNonnegative{BigFloat, BigFloat}(
    c.dim, [big.(P) for P in c.Ps]; use_dual = !c.use_dual_barrier)

# M = H + B[H^-1 (zn + g), .] for a loaded cone of any precision
function hkm_assemble(cone::Cones.Cone{T}, zn::Vector{T}) where {T <: Real}
    d = length(zn)
    g = Cones.grad(cone)
    H = Matrix(Symmetric(Cones.hess(cone), :U))
    M = copy(H)
    u = zeros(T, d)
    Cones.inv_hess_prod!(u, zn + g, cone)
    col = zeros(T, d); e = zeros(T, d); t1 = zeros(T, d); t2 = zeros(T, d)
    for j in 1:d
        e[j] = 1
        hkm_bilin!(col, cone, u, e, H, t1, t2)
        @views M[:, j] .+= col
        e[j] = 0
    end
    M = (M + M') / 2
    return (H, M)
end

const HKM_PROBE = Ref(false)
const HKM_PROBE_ROWS = Any[]

# error of a Float64 M against the 256-bit Mb of the same Float64 iterate, in Mb's norm
function hkm_merr(Mv::AbstractMatrix, Lb)
    E = Lb \ (big.(Mv) - Lb * Lb') / Lb'
    return Float64(maximum(abs, eigvals(Symmetric((E + E') / 2))))
end

# at the solver's own iterate, M by each piece swap vs the 256-bit reference
function hkm_probe!(cone::Cones.Cone{T}, x, zn, g, H) where {T <: Real}
    tw = hkm_twin(cone)
    tw === nothing && return
    d = length(x)
    setprecision(BigFloat, 256) do
        Cones.setup_data!(tw)
        Cones.load_point(tw, big.(x))
        Cones.reset_data(tw)
        Cones.is_feas(tw) || return
        zb = big.(zn)
        gb = Cones.grad(tw)
        Hb = Matrix(Symmetric(Cones.hess(tw), :U))
        ub = zeros(BigFloat, d)
        Cones.inv_hess_prod!(ub, zb + gb, tw)
        function Bbig(u)
            B = zeros(BigFloat, d, d)
            col = zeros(BigFloat, d); e = zeros(BigFloat, d)
            for j in 1:d
                e[j] = 1
                hkm_bilin!(col, tw, u, e, Hb, zeros(BigFloat, d), zeros(BigFloat, d))
                B[:, j] .= col
                e[j] = 0
            end
            return (B + B') / 2
        end
        function B64(u)
            B = zeros(T, d, d)
            col = zeros(T, d); e = zeros(T, d)
            for j in 1:d
                e[j] = 1
                hkm_bilin!(col, cone, u, e, H, zeros(T, d), zeros(T, d))
                B[:, j] .= col
                e[j] = 0
            end
            return (B + B') / 2
        end
        Bb = Bbig(ub)
        Mb = Hb + Bb
        Fb = cholesky(Symmetric(Mb), check = false)
        issuccess(Fb) || return
        Lb = Fb.L
        u64 = zeros(T, d)
        Cones.inv_hess_prod!(u64, zn + g, cone)
        uerr = Float64(sqrt(abs(dot(big.(u64) - ub, Hb, big.(u64) - ub))))
        unrm = Float64(sqrt(abs(dot(ub, Hb, ub))))
        Hr = Float64.(Hb)
        vars = (
            f64 = H + B64(u64),
            big_u = H + B64(Float64.(ub)),
            big_contr = H + Float64.(Bbig(big.(u64))),
            big_sub = Hr + Float64.(Bb),
            H64_exactB = H + Float64.(Bb),
            round = Float64.(Mb),
            str = hkm_has_struct(cone) ? hkm_M(cone, zn) : Float64.(Mb) .* NaN,
        )
        errs = map(Mv -> any(isnan, Mv) ? NaN : hkm_merr(Mv, Lb), vars)
        chol = map(Mv -> any(isnan, Mv) ? -1 : Int(!issuccess(cholesky(Symmetric(Mv), check = false))), vars)
        Herr = Float64(maximum(abs, eigvals(Symmetric((Lb \ (big.(H) - Hb) / Lb' + (Lb \ (big.(H) - Hb) / Lb')') / 2))))
        push!(HKM_PROBE_ROWS, (length(HKM_STATS[:trace]) + 1, string(nameof(typeof(cone))), d,
            uerr, unrm, Herr, errs, chol))
    end
    return
end

function hkm_metric!(cone::Cones.Cone{T}, rtmu::T) where {T <: Real}
    x = cone.point
    d = length(x)
    blk = get(HKM_BLOCKS, cone, nothing)
    if blk === nothing
        blk = HKMBlock{T}(zeros(T, d, d), zeros(T, d, d), nothing,
            zeros(T, d), zeros(T, d), zeros(T, d), hkm_twin_mode() ? hkm_twin(cone) : nothing, nothing)
        HKM_BLOCKS[cone] = blk
    end
    H = blk.H
    M = blk.M
    copyto!(H, Symmetric(Cones.hess(cone), :U))
    g = Cones.grad(cone)
    zn = blk.t3
    @. zn = cone.dual_point / rtmu
    copyto!(M, H)
    HKM_PROBE[] && hkm_probe!(cone, x, zn, g, H)
    mode = HKM_BIG[] ? :big : HKM_MODE[]
    twin_M = false
    if blk.twin !== nothing
        tw = blk.twin
        setprecision(BigFloat, 256) do
            Cones.setup_data!(tw)
            Cones.load_point(tw, big.(x))
            Cones.load_dual_point(tw, big.(cone.dual_point))
            Cones.reset_data(tw)
            Cones.is_feas(tw) || error("twin infeasible")
            zb = big.(cone.dual_point) / big(rtmu)
            if mode in (:big, :bigM, :bigcorr)
                (Hb, Mb) = hkm_assemble(tw, zb)
                blk.Hbig = Hb
                mode === :bigcorr || (M .= Float64.(Mb); twin_M = true)
            elseif mode in (:big_u, :big_contr, :big_sub)
                gb = Cones.grad(tw)
                Hb = Matrix(Symmetric(Cones.hess(tw), :U))
                blk.Hbig = Hb
                if mode === :big_contr
                    u64 = similar(zn)
                    Cones.inv_hess_prod!(u64, zn + g, cone)
                    ub = big.(u64)
                else
                    ub = zeros(BigFloat, d)
                    Cones.inv_hess_prod!(ub, zb + gb, tw)
                end
                if mode === :big_u
                    u = Float64.(ub)
                    col = zeros(T, d); e = zeros(T, d)
                    for j in 1:d
                        e[j] = 1
                        hkm_bilin!(col, cone, u, e, H, blk.t1, blk.t2)
                        @views M[:, j] .+= col
                        e[j] = 0
                    end
                else
                    Bb = zeros(BigFloat, d, d)
                    colb = zeros(BigFloat, d); eb = zeros(BigFloat, d)
                    t1b = zeros(BigFloat, d); t2b = zeros(BigFloat, d)
                    for j in 1:d
                        eb[j] = 1
                        hkm_bilin!(colb, tw, ub, eb, Hb, t1b, t2b)
                        @views Bb[:, j] .= colb
                        eb[j] = 0
                    end
                    # :big_contr adds the twin contraction to the Float64 H;
                    # :big_sub rounds the exact H and B[u] separately before adding
                    mode === :big_sub && (M .= Float64.(Hb))
                    M .+= Float64.(Bb)
                end
                twin_M = true
            end
        end
    end
    if twin_M
        @inbounds for j in 1:d, i in 1:(j - 1)
            M[i, j] = M[j, i] = (M[i, j] + M[j, i]) / 2
        end
    elseif mode === :struct && hkm_has_struct(cone)
        M .= hkm_M(cone, zn)
    elseif mode === :dual && Cones.use_dder3(cone)
        u = similar(zn)
        Cones.inv_hess_prod!(u, zn + g, cone)
        M .= HKM_EXT_M[](cone, u, H)
    elseif Cones.use_dder3(cone)
        r = zn + g
        u = similar(r)
        Cones.inv_hess_prod!(u, r, cone)
        col = zeros(T, d)
        e = zeros(T, d)
        for j in 1:d
            e[j] = 1
            hkm_bilin!(col, cone, u, e, H, blk.t1, blk.t2)
            @views M[:, j] .+= col
            e[j] = 0
        end
        @inbounds for j in 1:d, i in 1:(j - 1)
            M[i, j] = M[j, i] = (M[i, j] + M[j, i]) / 2
        end
    else
        HKM_STATS[:no_dder3] += 1
    end
    fact = cholesky(Symmetric(M, :U), check = false)
    if !issuccess(fact)
        # PD secant fallback keeps M x = zn: H - g g' / nu + zn zn' / (x'zn)
        HKM_STATS[:chol_fail] += 1
        HKM_STATS[:it_cholfail] += 1
        M .= H .- g * g' ./ Cones.get_nu(cone) .+ zn * zn' ./ dot(x, zn)
        fact = cholesky(Symmetric(M, :U), check = false)
        if !issuccess(fact)
            copyto!(M, H)
            fact = cholesky(Symmetric(M, :U), check = false)
        end
    end
    blk.fact = fact

    HKM_DIAG[] || return blk
    # secant control: M x = zn
    sec = M * x - zn
    w = similar(sec)
    Cones.inv_hess_prod!(w, sec, cone)
    w2 = similar(zn)
    Cones.inv_hess_prod!(w2, zn, cone)
    rel = sqrt(abs(dot(sec, w))) / sqrt(abs(dot(zn, w2)))
    HKM_STATS[:secant] = max(HKM_STATS[:secant], rel)
    HKM_STATS[:it_secant] = max(HKM_STATS[:it_secant], rel)
    sec0 = H * x + g
    Cones.inv_hess_prod!(w, sec0, cone)
    HKM_STATS[:it_floor] = max(HKM_STATS[:it_floor], sqrt(abs(dot(sec0, w))) / sqrt(Cones.get_nu(cone)))
    bwd = norm(sec) / (opnorm(M, 1) * norm(x, 1) + norm(zn))
    HKM_STATS[:secbwd] = max(HKM_STATS[:secbwd], bwd)
    HKM_STATS[:it_secbwd] = max(HKM_STATS[:it_secbwd], bwd)
    return blk
end

#=
Low-rank metrics, in the same normalized coordinates (x = cone.point, zn = cone.dual_point /
sqrt(mu), H = hess at x = S'S, g = grad at x):
    Mhat = c H + V J V',   Mhat^-1 = H^-1 / c + A K A',   A = H^-1 V,   K = (c I + J)^-1 - I / c,
with V orthonormal in the H^-1 inner product (V'A = I), J symmetric of order r <= 3.
:rank3 compression of intrinsic HKM: c = x'zn / nu; in root coordinates e = S x, d = S^-T zn,
w = d - c e, U = orthonormal basis of span{e, w, w o w}, V = S'U, J = U' L_w U, where
S'(a o b) = B(S^-1 a, S^-1 b) and B(h, h) = dder3(h). Two dder3 calls, two inv_hess_prod calls.
:bfgs single-secant scaling: Mhat = H + zn zn' / x'zn - g g' / nu (c = 1), orthonormalized.
Both satisfy Mhat x = zn. Nonnegative is a product of rays, each exact: Mhat = Diagonal(zn ./ x).
=#
const LR_MODES = (:rank3, :bfgs)
lr_mode() = HKM_ON[] && HKM_MODE[] in LR_MODES
const LR_TOL = Ref(1e-7) # relative size below which a basis direction is dropped
# corrector in the low-rank modes: :dual (HKM_EXT_CORR2, exact B[p, w] by AD) or :polar
const HKM_CORR = Ref(:dual)
const HKM_EXT_CORR2 = Ref{Any}(nothing)
# diagnostics against the full metric (needs HKM_EXT_M): per-cone defects at every iterate
const LR_DIAG = Ref(false)
const LR_ROWS = Any[]

mutable struct LRBlock{T <: Real}
    c::T
    cvec::Vector{T} # per-ray c for Nonnegative (empty otherwise)
    rank::Int
    V::Matrix{T}
    A::Matrix{T}
    J::Matrix{T}
    K::Matrix{T}
    SA::Matrix{T}  # S A (primal) or S^-T V (dual barrier) for the root path
    Lam::Matrix{T} # sqrt(cI + J) - sqrt(c) I (primal) or its inverse analogue (dual barrier)
    root_ready::Bool
    Mfull::Any
end

const LR_BLOCKS = IdDict{Any, Any}()

function lr_metric!(cone::Cones.Cone{T}, rtmu::T) where {T <: Real}
    x = cone.point
    d = length(x)
    zn = cone.dual_point ./ rtmu
    blk = get(LR_BLOCKS, cone, nothing)
    if blk === nothing
        blk = LRBlock{T}(one(T), T[], 0, zeros(T, d, 0), zeros(T, d, 0), zeros(T, 0, 0),
            zeros(T, 0, 0), zeros(T, d, 0), zeros(T, 0, 0), false, nothing)
        LR_BLOCKS[cone] = blk
    end
    blk.root_ready = false
    if cone isa Cones.Nonnegative
        blk.cvec = x .* zn
        blk.rank = 0
        LR_DIAG[] && lr_diag!(cone, blk, zn)
        return blk
    end
    nu = T(Cones.get_nu(cone))
    g = Cones.grad(cone)
    Hiz = similar(x)
    Cones.inv_hess_prod!(Hiz, zn, cone)
    xz = dot(x, zn)
    (c, V, A, J) = HKM_MODE[] === :bfgs ? lr_bfgs(x, zn, g, Hiz, xz, nu) :
        lr_rank3(cone, x, zn, g, Hiz, xz, nu)
    # re-orthonormalize against the implemented H^-1 (G = V'A = R'R; V J V' is unchanged), so the
    # Woodbury inverse and the root path agree with the operator c H + V J V'
    ok = true
    if size(V, 2) > 0
        F = cholesky(Symmetric(V' * A), check = false)
        if issuccess(F)
            R = F.U
            V = V / R
            A = A / R
            J = R * J * R'
            J = (J + J') / 2
            ok = eigmin(Symmetric(c * I + J)) > sqrt(eps(T)) * c
        else
            ok = false
        end
    end
    if !ok
        # same fallback as the full metric (hkm_metric!): the PD single-secant metric
        HKM_STATS[:chol_fail] += 1
        HKM_STATS[:it_cholfail] += 1
        (c, V, A, J) = lr_bfgs(x, zn, g, Hiz, xz, nu)
        F = cholesky(Symmetric(V' * A), check = false)
        if issuccess(F)
            R = F.U
            V = V / R; A = A / R; J = R * J * R'; J = (J + J') / 2
        else
            V = zeros(T, d, 0); A = zeros(T, d, 0); J = zeros(T, 0, 0)
        end
    end
    r = size(V, 2)
    blk.c = c
    blk.rank = r
    blk.V = V
    blk.A = A
    blk.J = J
    if r > 0
        E = eigen(Symmetric(c * I + J))
        lam = max.(E.values, sqrt(eps(T)) * c)
        blk.K = E.vectors * Diagonal(inv.(lam)) * E.vectors' - I / c
        blk.K = (blk.K + blk.K') / 2
        rc = sqrt(c)
        blk.Lam = Cones.use_dual_barrier(cone) ?
            E.vectors * Diagonal(inv.(sqrt.(lam)) .- inv(rc)) * E.vectors' :
            E.vectors * Diagonal(sqrt.(lam) .- rc) * E.vectors'
    end
    LR_DIAG[] && lr_diag!(cone, blk, zn)
    if HKM_DIAG[]
        # secant defect ||Mhat x - zn||_{H^-1} / ||zn||_{H^-1} and master's floor ||H x + g||_{H^-1} / sqrt(nu)
        t1 = similar(x); t2 = similar(x)
        lr_prod!(t1, x, cone, false, false)
        t1 .-= zn
        Cones.inv_hess_prod!(t2, t1, cone)
        rel = sqrt(abs(dot(t1, t2))) / sqrt(abs(xz / nu > 0 ? dot(zn, Hiz) : one(T)))
        HKM_STATS[:secant] = max(HKM_STATS[:secant], rel)
        HKM_STATS[:it_secant] = max(HKM_STATS[:it_secant], rel)
        Cones.hess_prod!(t1, x, cone)
        t1 .+= g
        Cones.inv_hess_prod!(t2, t1, cone)
        HKM_STATS[:it_floor] = max(HKM_STATS[:it_floor], sqrt(abs(dot(t1, t2))) / sqrt(nu))
    end
    return blk
end

function lr_bfgs(x::Vector{T}, zn, g, Hiz, xz, nu) where {T}
    return (one(T), hcat(zn, g), hcat(Hiz, -x), T[inv(xz) 0; 0 -inv(nu)])
end

function lr_rank3(cone::Cones.Cone{T}, x::Vector{T}, zn, g, Hiz, xz, nu) where {T}
    d = length(x)
    c = xz / nu
    # ||w||^2 = (zn + c g)' H^-1 (zn + c g), from the difference vectors
    V2 = zn + c * g
    A2 = Hiz - c * x
    nw = sqrt(abs(dot(V2, A2)))
    nw <= LR_TOL[] * c * sqrt(nu) && return (c, zeros(T, d, 0), zeros(T, d, 0), zeros(T, 0, 0))
    rnu = sqrt(nu)
    V1 = -g / rnu
    A1 = x / rnu
    V2 ./= nw
    A2 ./= nw
    D2 = copy(Cones.dder3(cone, A2)) # S'(u2 o u2)
    p1 = dot(A1, D2)
    p2 = dot(A2, D2)
    HiD2 = similar(x)
    Cones.inv_hess_prod!(HiD2, D2, cone)
    R3 = D2 - p1 * V1 - p2 * V2
    AR3 = HiD2 - p1 * A1 - p2 * A2
    nr = sqrt(max(dot(R3, AR3), zero(T)))
    nD2 = sqrt(max(dot(D2, HiD2), zero(T)))
    r0 = nw / rnu
    a0 = nw * p2
    HKM_STATS[:dder3_calls] += 1
    if d < 3 || nr <= LR_TOL[] * max(nD2, one(T))
        return (c, hcat(V1, V2), hcat(A1, A2), T[0 r0; r0 a0])
    end
    V3 = R3 / nr
    A3 = AR3 / nr
    b0 = nw * dot(A3, D2)
    D3 = Cones.dder3(cone, A3)
    f0 = nw * dot(A2, D3)
    HKM_STATS[:dder3_calls] += 1
    return (c, hcat(V1, V2, V3), hcat(A1, A2, A3), T[0 r0 0; r0 a0 b0; 0 b0 f0])
end

# Mhat arr (or Mhat^-1 arr) without forming Mhat
function lr_prod!(prod::AbstractVecOrMat, arr::AbstractVecOrMat, cone::Cones.Cone, inv_::Bool, slow::Bool)
    blk = LR_BLOCKS[cone]
    if inv_
        Cones.inv_hess_prod!(prod, arr, cone)
    elseif slow
        Cones.hess_prod_slow!(prod, arr, cone)
    else
        Cones.hess_prod!(prod, arr, cone)
    end
    if isempty(blk.cvec)
        inv_ ? (prod ./= blk.c) : (prod .*= blk.c)
    else
        inv_ ? (prod ./= blk.cvec) : (prod .*= blk.cvec)
    end
    if blk.rank > 0
        (W, Q) = inv_ ? (blk.A, blk.K) : (blk.V, blk.J)
        mul!(prod, W, Q * (W' * arr), true, true)
    end
    return prod
end

# root path for QRChol: rows R arr with (R arr)'(R arr) = arr' Mhat arr (or Mhat^-1 for dual
# barrier cones): sqrt(c) S arr + (S A) Lam (V' arr)
function lr_root_prod!(prod::AbstractMatrix, arr::AbstractMatrix, cone::Cones.Cone{T}) where {T}
    blk = LR_BLOCKS[cone]
    dual = Cones.use_dual_barrier(cone)
    dual ? Cones.inv_sqrt_hess_prod!(prod, arr, cone) : Cones.sqrt_hess_prod!(prod, arr, cone)
    if isempty(blk.cvec)
        prod .*= (dual ? inv(sqrt(blk.c)) : sqrt(blk.c))
    else
        prod .*= sqrt.(blk.cvec)
    end
    if blk.rank > 0
        if !blk.root_ready
            blk.SA = similar(blk.V)
            dual ? Cones.inv_sqrt_hess_prod!(blk.SA, blk.V, cone) : Cones.sqrt_hess_prod!(blk.SA, blk.A, cone)
            blk.root_ready = true
        end
        W = dual ? blk.A : blk.V
        mul!(prod, blk.SA, blk.Lam * (W' * arr), true, true)
    end
    return prod
end

# per-cone defects against the full intrinsic metric (dense, AD route) at the current iterate
function lr_diag!(cone::Cones.Cone{T}, blk, zn) where {T}
    x = cone.point
    d = length(x)
    nu = T(Cones.get_nu(cone))
    g = Cones.grad(cone)
    Hd = Matrix(Symmetric(Cones.hess(cone), :U))
    Mh = zeros(T, d, d)
    lr_prod!(Mh, Matrix{T}(I, d, d), cone, false, false)
    u = similar(x)
    Cones.inv_hess_prod!(u, zn + g, cone)
    Mf = HKM_EXT_M[] === nothing ? nothing : HKM_EXT_M[](cone, u, Hd)
    blk.Mfull = Mf
    hin(v) = (t = similar(v); Cones.inv_hess_prod!(t, v, cone); sqrt(abs(dot(v, t))))
    sec = hin(Mh * x - zn) / hin(zn)
    c = dot(x, zn) / nu
    Hiz = similar(x)
    Cones.inv_hess_prod!(Hiz, zn, cone)
    aw = Hiz - c * x
    if Mf === nothing
        nact = NaN; agree = NaN
    else
        nact = hin((Mh - Mf) * aw) / max(hin(Mf * aw), floatmin(T))
        L = cholesky(Symmetric(Hd), check = false)
        if issuccess(L)
            Lf = L.L
            Ef = Lf \ (Mh - Mf) / Lf'
            Ld = Lf \ Mf / Lf'
            agree = opnorm(Symmetric((Ef + Ef') / 2)) / opnorm(Symmetric((Ld + Ld') / 2))
        else
            agree = NaN
        end
    end
    # J against the full metric's compression U' L_d U - c I = A' M A - c I, and their min eigenvalues
    if Mf === nothing || blk.rank == 0
        jdef = NaN; lmh = NaN; lmf = NaN
    else
        Jf = Symmetric(blk.A' * Mf * blk.A - c * I)
        jdef = opnorm(Matrix(Jf) - blk.J) / max(opnorm(Matrix(Jf) + c * I), floatmin(T))
        lmh = eigmin(Symmetric(blk.J + c * I)) / c
        lmf = eigmin(Symmetric(Matrix(Jf) + c * I)) / c
    end
    orth = blk.rank == 0 ? NaN : opnorm(blk.V' * blk.A - I)
    push!(LR_ROWS, (length(HKM_STATS[:trace]) + 1, string(nameof(typeof(cone))), d, blk.rank,
        Cones.use_dual_barrier(cone), sec, nact, agree, sqrt(abs(dot(aw, Hd * aw))) / sqrt(nu) / c,
        jdef, lmh, lmf, orth))
    return
end

# discarded energy of the predictor, ||(M - Mhat) P_s|| / (||M P_s|| + ||P_z||) in the H^-1 norm,
# accumulated over cones (root sum of squares) for this iteration
const LR_ENERGY = Ref((0.0, 0.0, 0.0))
function lr_energy!(cone::Cones.Cone{T}, Ps, Pz) where {T}
    blk = LR_BLOCKS[cone]
    blk.Mfull === nothing && return
    Mf = blk.Mfull
    hin(v) = (t = similar(v); Cones.inv_hess_prod!(t, v, cone); abs(dot(v, t)))
    Mh_p = similar(Ps)
    lr_prod!(Mh_p, Ps, cone, false, false)
    Mf_p = Mf * Ps
    (a, b, c) = LR_ENERGY[]
    LR_ENERGY[] = (a + hin(Mf_p - Mh_p), b + hin(Mf_p), c + hin(Vector(Pz)))
    return
end

# B_x[a, b] by polarization, balanced in the local norm via the structured hess_prod
function lr_bilin!(out::AbstractVector{T}, cone::Cones.Cone{T}, a::AbstractVector{T}, b::AbstractVector{T}) where {T}
    t1 = similar(a)
    Cones.hess_prod!(t1, a, cone)
    na = sqrt(abs(dot(a, t1)))
    Cones.hess_prod!(t1, b, cone)
    nb = sqrt(abs(dot(b, t1)))
    if iszero(na) || iszero(nb) || !isfinite(na) || !isfinite(nb)
        fill!(out, 0)
        return out
    end
    t = na / nb
    @. t1 = a + t * b
    out .= Cones.dder3(cone, t1)
    @. t1 = a - t * b
    out .-= Cones.dder3(cone, t1)
    out ./= 4 * t
    HKM_STATS[:dder3_calls] += 2
    return out
end

function kkt_hess_prod!(prod::AbstractVecOrMat, arr::AbstractVecOrMat, cone::Cones.Cone)
    if lr_mode()
        lr_prod!(prod, arr, cone, false, false)
    elseif HKM_ON[]
        mul!(prod, HKM_BLOCKS[cone].M, arr)
    else
        Cones.hess_prod!(prod, arr, cone)
    end
    return prod
end

function kkt_hess_prod_slow!(prod::AbstractVecOrMat, arr::AbstractVecOrMat, cone::Cones.Cone)
    if lr_mode()
        lr_prod!(prod, arr, cone, false, true)
    elseif HKM_ON[]
        mul!(prod, HKM_BLOCKS[cone].M, arr)
    else
        Cones.hess_prod_slow!(prod, arr, cone)
    end
    return prod
end

function kkt_inv_hess_prod!(prod::AbstractVecOrMat, arr::AbstractVecOrMat, cone::Cones.Cone)
    if lr_mode()
        lr_prod!(prod, arr, cone, true, false)
    elseif HKM_ON[]
        ldiv!(prod, HKM_BLOCKS[cone].fact, arr)
    else
        Cones.inv_hess_prod!(prod, arr, cone)
    end
    return prod
end
