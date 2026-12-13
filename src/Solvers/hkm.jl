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
# :root measures cones without a structured L_d through the :dual route
hkm_dense_mode() = (HKM_MODE[] === :root ? :dual : HKM_MODE[])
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
    if HKM_MODE[] === :root
        if blk === nothing
            # dual-barrier cones need M⁻¹ products and inverse root rows (inv_root)
            rm = root_metric(cone)
            (rm === nothing || (Cones.use_dual_barrier(cone) && !inv_root(rm))) ||
                (blk = HKM_BLOCKS[cone] = rm)
        end
        blk isa RootMetric && return root_load!(blk, cone, cone.dual_point / rtmu)
    end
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
    mode = HKM_BIG[] ? :big : hkm_dense_mode()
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

function kkt_hess_prod!(prod::AbstractVecOrMat, arr::AbstractVecOrMat, cone::Cones.Cone)
    if HKM_ON[]
        blk = HKM_BLOCKS[cone]
        blk isa RootMetric ? metric_prod!(prod, arr, blk, cone) : mul!(prod, blk.M, arr)
    else
        Cones.hess_prod!(prod, arr, cone)
    end
    return prod
end

function kkt_hess_prod_slow!(prod::AbstractVecOrMat, arr::AbstractVecOrMat, cone::Cones.Cone)
    if HKM_ON[]
        blk = HKM_BLOCKS[cone]
        blk isa RootMetric ? metric_prod!(prod, arr, blk, cone) : mul!(prod, blk.M, arr)
    else
        Cones.hess_prod_slow!(prod, arr, cone)
    end
    return prod
end

function kkt_inv_hess_prod!(prod::AbstractVecOrMat, arr::AbstractVecOrMat, cone::Cones.Cone)
    if HKM_ON[]
        blk = HKM_BLOCKS[cone]
        blk isa RootMetric ? metric_inv_prod!(prod, arr, blk, cone) : ldiv!(prod, blk.fact, arr)
    else
        Cones.inv_hess_prod!(prod, arr, cone)
    end
    return prod
end
