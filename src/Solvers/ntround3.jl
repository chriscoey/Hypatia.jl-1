# Fixed-budget primal-oracle experiments, confined to the QRChol spike.
struct NTBlockFailure <: Exception
    reason::Symbol
end
nt_breakdown(reason) = throw(NTBlockFailure(reason))

# Square factor with one full first row and one parent per lower row.
# Both log barriers have this form after completing squares in their Hessian.
struct NTArrowGram{T}
    diag::Vector{T}
    firstrow::Vector{T}
    parent::Vector{Int}
    off::Vector{T}
    at_point::Vector{T}  # R*x evaluated by homogeneity at its defining x
end
function nt_gram(c::Cones.HypoPerLog)
    x, slack = c.point, c.ζ
    v, y = x[2], x[3:end]
    n = length(y)
    t = v / slack
    gamma = v / (v + slack)
    a, f = sqrt(1 + n * gamma), sqrt(1 + t)
    diag = [-inv(slack); a / v; f ./ y]
    firstrow = [zero(v); (c.ϕ - n) / slack; t ./ y]
    return NTArrowGram(diag, firstrow, [0; 0; fill(2, n)], [0; 0; fill(-f * gamma / v, n)],
        [one(v); a; fill(inv(f), n)])
end
function nt_gram(c::Cones.EpiRelEntropy)
    x, slack = c.point, c.z
    v, y = x[c.v_idxs], x[c.w_idxs]
    n = length(y)
    gamma = y ./ (y .+ slack)
    a, f = sqrt.(1 .+ gamma), sqrt.(1 .+ y ./ slack)
    return NTArrowGram([inv(slack); a ./ v; f ./ y], [zero(slack); c.sigma; c.tau],
        [zeros(Int, n+1); collect(c.v_idxs)], [zeros(eltype(x), n+1); -f .* gamma ./ v],
        [one(slack); a; inv.(f)])
end
nt_gram(c) = nt_dense_gram(c)
function nt_dense_gram(c)
    H = nt_hessian(c)
    f = cholesky(H; check = false)
    if !issuccess(f)
        if NT_DIAG[]
            vals = eigvals(H)
            NT_STOP[] = "$(nameof(typeof(c)))/$(NT_STAGE[])/potrf[$(f.info)]/eig=$(first(vals)),$(last(vals))"
            if c isa Cones.EpiTrRelEntropyTri
                append!(NT_MATRIX_POINT,c.point)
                NT_STOP[] *= "/slack=$(c.z)/Vmin=$(minimum(c.V_fact.values))/Wmin=$(minimum(c.W_fact.values))"
            end
        end
        nt_breakdown(:base_cholesky)
    end
    return f.U
end

gram_mul(R, x) = R * x
gram_tmul(R, x) = R' * x
gram_solve(R, x) = R \ x
gram_tsolve(R, x) = R' \ x
function gram_mul(R::NTArrowGram, x)
    y = R.diag .* x
    y[1] += dot(R.firstrow, x)
    for i in eachindex(x)
        j = R.parent[i]
        j > 0 && (y[i] += R.off[i] * x[j])
    end
    return y
end
function gram_tmul(R::NTArrowGram, x)
    y = R.diag .* x + x[1] * R.firstrow
    for i in eachindex(x)
        j = R.parent[i]
        j > 0 && (y[j] += R.off[i] * x[i])
    end
    return y
end
function gram_solve(R::NTArrowGram, x)
    y = copy(x)
    for i in 2:length(x)
        j = R.parent[i]
        j > 0 && (y[i] -= R.off[i] * y[j])
        y[i] /= R.diag[i]
    end
    y[1] = (x[1] - dot(R.firstrow, y)) / R.diag[1]
    return y
end
function gram_tsolve(R::NTArrowGram, x)
    y = copy(x)
    y[1] /= R.diag[1]
    y .-= y[1] * R.firstrow
    for i in length(x):-1:2
        y[i] /= R.diag[i]
        j = R.parent[i]
        j > 0 && (y[j] -= R.off[i] * y[i])
    end
    return y
end
gram_at(R::NTArrowGram, x) = R.at_point
gram_at(R, x) = gram_mul(R, x)
gram_inv(R, x) = gram_solve(R, gram_tsolve(R, x))

struct NTFixedBlock{C,R,T}
    cone::C
    root::R                 # H(trial) = R'R, H(w) = R'R / alpha^2
    alpha::T
    rtmu::T                 # sqrt of the chosen pair normalization
    jleft::Vector{T}        # R_w L R_w^-1 = I + jleft*jright' (or V6 Gram update)
    jright::Vector{T}
    jden::T
    displacement::Vector{T} # R*(p-trial) for the homogeneous Jacobian product
    p::Vector{T}
    divided::Bool
    q::Vector{T}            # normalized dual, for scalar gap repair
    global_rtmu::T
    variant::Int
    jac::Union{Nothing,Cholesky{T,Matrix{T}}}
end
nt_J(sc, x) = x + sc.jleft * dot(sc.jright, x)
nt_Jt(sc, x) = x + sc.jright * dot(sc.jleft, x)
nt_Jinv(sc, x) = x - sc.jleft * (dot(sc.jright, x) / sc.jden)
nt_Jtinv(sc, x) = x - sc.jright * (dot(sc.jleft, x) / sc.jden)

function nt_sqrt_prod!(out, arr, sc::NTFixedBlock)
    Y, X = asmat(out), asmat(arr)
    for j in axes(X, 2)
        Y[:, j] .= nt_J(sc, gram_mul(sc.root, view(X,:,j))) / sc.alpha
    end
    return out
end
function nt_prod!(out, arr, sc::NTFixedBlock)
    Y, X = asmat(out), asmat(arr)
    for j in axes(X, 2)
        g = nt_J(sc, gram_mul(sc.root, view(X,:,j)))
        Y[:, j] .= gram_tmul(sc.root, nt_Jt(sc, g)) / sc.alpha^2
    end
    return out
end

# Polarize in Gram coordinates. Each Q call uses the same live cone at trial.
# Moving the output to Gram coordinates before subtraction also balances covectors.
function nt_white_b(cone, R, a, b, counter)
    na, nb = norm(a), norm(b)
    (iszero(na) || iszero(nb)) && return zero(a)
    aa, bb = a / na, b / nb
    nt_count!(counter, 2)
    plus = gram_tsolve(R, Cones.dder3(cone, gram_solve(R, aa + bb)))
    minus = gram_tsolve(R, Cones.dder3(cone, gram_solve(R, aa - bb)))
    return (plus - minus) * (na * nb / 4)
end
function nt_white_A(c, R, disp, alpha, v)
    return (v + nt_white_b(c, R, disp, v, :division_d3)) / alpha
end

nt_poly_degree(v) = v in (17,18,27,29) ? 2 : v in (19,20) ? 4 : 0

const NT_CG_RTOL = 1e-8
function nt_divide(sc, b)
    !isnothing(sc.jac) && return sc.jac \ b
    degree = nt_poly_degree(sc.variant)
    if degree > 0
        term, accum = b, copy(b)
        for _ in 1:degree
            term = -nt_white_b(sc.cone, sc.root, sc.displacement, term, :division_d3)
            accum .+= term
        end
        return sc.alpha * accum
    end
    nt_count!(:cg_calls)
    x, r = zero(b), copy(b)
    nr0 = norm(r)
    iszero(nr0) && return x
    d = copy(r)
    rr = dot(r, r)
    apply(v) = nt_white_A(sc.cone, sc.root, sc.displacement, sc.alpha, v)
    for i in 1:40
        Ad = apply(d)
        den = dot(d, Ad)
        den > 0 && isfinite(den) || nt_breakdown(:cg_curvature)
        step = rr / den
        x .+= step .* d
        r .-= step .* Ad
        nt_count!(:cg_iters)
        NT_COUNTS[:cg_max] = max(get(NT_COUNTS, :cg_max, 0), i)
        if norm(r) <= NT_CG_RTOL * nr0
            # Re-evaluate the residual because polarized products round differently
            # on x than on the individual Krylov directions.
            r = b - apply(x)
            if norm(r) <= NT_CG_RTOL * nr0
                return x
            end
            d = copy(r)
        else
            d = r + (dot(r,r) / rr) * d
        end
        rr = dot(r,r)
    end
    nt_breakdown(:cg_tolerance)
end

function nt_corr(sc::NTFixedBlock, ds, dz)
    R = sc.root
    if !sc.divided
        b = gram_solve(R, nt_Jinv(sc, nt_Jtinv(sc, gram_tsolve(R, dz))))
        return -nt_mixed_q(sc.cone, ds, b, :corr_d3) / (sc.alpha * sc.global_rtmu)
    end
    if sc.variant in (29,30,31)
        # Untransported input arguments shared by the hybrid and its controls.
        a = gram_mul(R,ds) / sc.alpha
        b = nt_Jinv(sc,nt_Jtinv(sc,gram_tsolve(R,dz))) * sc.alpha
    else
        a = nt_J(sc, gram_mul(R, ds)) / sc.alpha
        b = nt_Jtinv(sc, gram_tsolve(R, dz)) * sc.alpha
    end
    mixed = nt_white_b(sc.cone, R, a, b, :corr_d3)
    if sc.variant in (30,31)
        return -gram_tmul(R,mixed) / (sc.alpha * sc.global_rtmu)
    end
    # V28 changes only the numerator transport relative to the scalar ablation.
    if sc.variant == 28
        return -gram_tmul(R, nt_Jt(sc,mixed)) / (sc.alpha * sc.global_rtmu)
    end
    started = NT_PROFILE[] ? time_ns() : UInt64(0)
    quotient = nt_divide(sc,mixed)
    NT_PROFILE[] && (NT_DIV_NS[] += time_ns() - started)
    cov = gram_tmul(R, sc.variant == 29 ? quotient : nt_Jt(sc,quotient)) / sc.alpha
    if nt_poly_degree(sc.variant) > 0
        nt_repair!(cov, sc, dot(ds,dz))
    end
    all(isfinite, cov) || nt_breakdown(:nonfinite_correction)
    # Record the identity with cancellation-safe normalization of the dot products.
    gaperr = abs(dot(sc.p, cov) - dot(ds,dz)) /
        max(one(eltype(ds)), norm(sc.p)*norm(cov), norm(ds)*norm(dz))
    NT_BLOCK_ERR[:gap_identity] = max(get(NT_BLOCK_ERR,:gap_identity,0.0), gaperr)
    return -cov / sc.rtmu
end

function nt_repair!(cov, sc, target)
    cov .+= ((target - dot(sc.p,cov)) / dot(sc.p,sc.q)) .* sc.q
    return cov
end

function nt_cap!(step, R, cap, counter)
    len = norm(gram_mul(R, step))
    isfinite(len) || nt_breakdown(:displacement_norm)
    if len > cap
        step .*= cap / len
        nt_count!(counter)
        return cap / len
    end
    return one(len)
end

function nt_fixed_scaling(c, s, z, mu, variant, width = 0)
    raw = variant in (10,22,23,24,25,26)
    local_gap = !(variant in (10,22,23,24,29,31,32,33,34,35))
    radial = !(variant in (10,22))
    seed_cap = local_gap && variant != 26
    gram(c) = nt_r4_use_structured(variant) ? nt_r4_gram(c) : nt_gram(c)
    NT_STAGE[] = :accepted
    nu = Cones.get_nu(c)
    m = local_gap ? dot(s,z) / nu : mu
    m > 0 || nt_breakdown(:pair_gap)
    rtmu = sqrt(m)
    p, q = s / rtmu, z / rtmu
    nt_load_w!(c,p) || nt_breakdown(:original_point)
    R0 = gram(c)
    g = copy(Cones.grad(c))
    r = q + g
    h = -gram_inv(R0,r)
    seed_scale = seed_cap ? nt_cap!(h, R0, 1/3, :seed_cap) : one(m)
    nt_count!(:setup_d3)
    cterm = gram_inv(R0, Cones.dder3(c,h))
    k = h / 2 + (3/8) * cterm
    if variant in (18,19,21)
        # No p factor crosses the swap. Use homogeneity for H(u)*p - q_target.
        d0 = norm(gram_mul(R0,k))
        d0 < 2/5 || nt_breakdown(:displacement_norm)
        R0 = nothing
        u = p + k
        NT_STAGE[] = :intermediate
        nt_load_w!(c,u) || nt_breakdown(:intermediate_point)
        Ru = gram(c)
        residual = (g - Cones.grad(c)) - seed_scale * r +
            gram_tmul(Ru,gram_mul(Ru,p-u))
        j = gram_inv(Ru,residual) / 2
        extra = j + gram_solve(Ru,nt_white_b(c,Ru,gram_mul(Ru,k),gram_mul(Ru,j),:setup_d3))
        nt_cap!(extra,Ru,(2/5-d0)*(1-d0),:final_cap)
        trial = u + extra
    else
        if variant in (13,14,16)
            trial = p + k
            nt_load_w!(c,trial) || nt_breakdown(:intermediate_point)
            Ru = nt_gram(c)
            # The capped target is -g(p) + seed_scale*(q+g(p)).
            residual = (g - Cones.grad(c)) - seed_scale * r +
                gram_tmul(Ru, gram_mul(Ru, p - trial))
            e = gram_inv(R0, residual)
            k += (5/4)*e - (3/4)*gram_inv(R0, gram_tmul(Ru, gram_mul(Ru,e)))
        end
        nt_cap!(k, R0, 2/5, :final_cap)
        trial = p + k
    end
    NT_STAGE[] = :final
    nt_load_w!(c,trial) || nt_breakdown(:final_point)
    R = gram(c)
    disp = gram_mul(R, p - trial)
    Rp = gram_at(R,trial) + disp
    b = dot(Rp,Rp)
    ell = dot(p,q)
    min(b,ell) > 0 && isfinite(b) || nt_breakdown(:energy)
    alpha = radial ? sqrt(b/ell) : one(m)
    if variant in (32,33,34,35)
        return nt_native_polish(c, trial, p, q, rtmu, alpha, width, variant)
    end
    t, v = Rp / alpha, gram_tsolve(R,q) * alpha
    if variant in (22,23)
        left, right = zero(p), zero(p)
    elseif radial
        # Energy normalization is implemented exactly by homogeneity at trial.
        left, right = t, (v - t) / ell
    else
        left = Rp / sqrt(b)
        right = v / sqrt(ell) - left
    end
    jden = 1 + dot(left,right)
    if !(jden > 0 && isfinite(jden))
        isnothing(NT_FAILURE_OBSERVE[]) || NT_FAILURE_OBSERVE[](:transport, c, jden, (left,right,b,ell,alpha,p,q))
        nt_breakdown(:transport)
    end
    jac = nothing
    if variant in (11,13,15,16,21)
        n = length(p)
        D = Matrix{eltype(p)}(undef,n,n)
        unit = zero(p)
        for j in eachindex(unit)
            unit[j] = 1
            D[:,j] .= nt_white_A(c,R,disp,alpha,unit)
            unit[j] = 0
        end
        jac = cholesky(Symmetric((D+D')/2);check=false)
        issuccess(jac) || nt_breakdown(:division_cholesky)
    end
    block = NTFixedBlock(c,R,alpha,rtmu,left,right,jden,disp,p,!raw,q,sqrt(mu),variant,jac)
    if variant in (15,16,27)
        # Effective gradient for -z + mu*C0 in update_rhs_cent.
        center = gram_tmul(R, nt_Jt(block, nt_divide(block, gram_at(R,trial))))
        variant == 27 && nt_repair!(center, block, alpha*nu)
        NT_CENTER_GRAD[c] = -(sqrt(mu) / rtmu / alpha) * center
    end
    return block
end

# Restricted follow-up after the default dense base lost definiteness on
# geometric-mean examples. The switch is independent of point and division.
const NT_GEO_GRAM = Ref(true)
struct NTGeoGram{T}
    weights::Vector{T}
    phi::T
    slack::T
    stretch::T
end
function nt_gram(c::Cones.HypoGeoMean)
    NT_GEO_GRAM[] || return nt_dense_gram(c)
    return NTGeoGram(c.point[2:end], c.ϕ, c.ζ, sqrt(1 + c.η))
end
function nt_geo_stretch(v, factor)
    avg = sum(v) / length(v)
    return avg .+ factor .* (v .- avg)
end
gram_at(R::NTGeoGram, x) = ones(eltype(x), length(x))
function gram_mul(R::NTGeoGram, x)
    b = x[2:end] ./ R.weights
    return [(R.phi * (sum(b) / length(b)) - x[1]) / R.slack; nt_geo_stretch(b, R.stretch)]
end
function gram_tmul(R::NTGeoGram, x)
    b = nt_geo_stretch(x[2:end], R.stretch)
    b .+= (R.phi / R.slack / length(b)) * x[1]
    return [-x[1] / R.slack; b ./ R.weights]
end
function gram_solve(R::NTGeoGram, x)
    b = nt_geo_stretch(x[2:end], inv(R.stretch))
    return [R.phi * (sum(b) / length(b)) - R.slack * x[1]; R.weights .* b]
end
function gram_tsolve(R::NTGeoGram, x)
    v = R.weights .* x[2:end] .+ (R.phi / length(R.weights)) * x[1]
    return [-R.slack * x[1]; nt_geo_stretch(v, inv(R.stretch))]
end
