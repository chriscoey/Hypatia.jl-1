# Dense primal-oracle experiments for the QRChol spike. Variants 4–8 leave the live
# cone at p. The V9 equivalence replay borrows it after caching the gradient.
const NTMixedCone = Union{Cones.HypoPerLog, Cones.GeneralizedPower, Cones.HypoGeoMean,
    Cones.EpiRelEntropy, Cones.EpiTrRelEntropyTri{Float64,Float64}}

struct NTPrimalMixed{T,C}
    oracle::C
    rtmu::T
end
nt_prod!(prod, arr, sc::NTPrimalMixed) = Cones.hess_prod!(prod, arr, sc.oracle)
nt_sqrt_prod!(prod, arr, sc::NTPrimalMixed) = Cones.sqrt_hess_prod!(prod, arr, sc.oracle)
function nt_corr(sc::NTPrimalMixed, ds, dz)
    b = Cones.inv_hess_prod!(similar(dz), dz, sc.oracle)
    return nt_mixed_q(sc.oracle, ds, b, :corr_d3) / (-sc.rtmu)
end

struct NTMixed{T,C,F,J}
    oracle::C
    W::Symmetric{T,Matrix{T}}
    fact::F
    jac::J
    rtmu::T
end
nt_prod!(prod, arr, sc::NTMixed) = mul!(prod, sc.W, arr)
nt_sqrt_prod!(prod, arr, sc::NTMixed) = mul!(prod, sc.fact.U, arr)

# Q = -D³F/2. Balance the two directions before polarization. Each oracle
# call overwrites its previous output, so the first value needs a copy.
function nt_mixed_q(cone, a, b, counter)
    na, nb = norm(a, Inf), norm(b, Inf)
    (iszero(na) || iszero(nb)) && return zero(a)
    a1, b1 = a / na, b / nb
    nt_count!(counter, 2)
    plus = copy(Cones.dder3(cone, a1 + b1))
    minus = Cones.dder3(cone, a1 - b1)
    return (plus - minus) * (na * nb / 4)
end

function nt_corr(sc::NTMixed, ds, dz)
    b = sc.fact \ dz
    raw = nt_mixed_q(sc.oracle, ds, b, :corr_d3) / (-sc.rtmu)
    isnothing(sc.jac) && return raw
    started = NT_PROFILE[] ? time_ns() : UInt64(0)
    result = sc.W * (sc.jac \ raw)
    NT_PROFILE[] && (NT_DIV_NS[] += time_ns() - started)
    return result
end

function nt_load_w!(oracle, w)
    all(isfinite, w) || return false
    Cones.load_point(oracle, w)
    Cones.reset_data(oracle)
    Cones.is_feas(oracle) || return false
    Cones.grad(oracle)
    return true
end

function nt_hessian(oracle)
    nt_count!(:hess)
    return Symmetric(Matrix(Cones.hess(oracle)))
end

# Factor Q_w[p,.] = H(w) + Q_w[p-w,.]. The same matrix supplies the
# missing inverse Jordan multiplication on symmetric cones.
function nt_jacobian(oracle, H, displacement)
    B = Matrix(H)
    e = zero(displacement)
    for j in eachindex(e)
        e[j] = 1
        B[:, j] .+= nt_mixed_q(oracle, displacement, e, :setup_d3)
        e[j] = 0
    end
    return lu(Symmetric((B + B') / 2); check = false)
end

# Solve H(w)p = q, where p=s/sqrt(mu), q=z/sqrt(mu). Use H(w)w=-g(w)
# to evaluate the residual, and Q_w[w,d]=H(w)d in its Jacobian.
function nt_newton_w!(oracle, p, q)
    w = copy(p)
    nt_count!(:newton_calls)
    for i in 0:20
        d = p - w
        residual = Cones.hess_prod!(similar(p), d, oracle)
        residual .-= Cones.grad(oracle) + q
        err = norm(residual) / norm(q)
        if err <= 1e-10
            nt_count!(:converged_steps, i)
            NT_COUNTS[:max_converged_steps] = max(get(NT_COUNTS, :max_converged_steps, 0), i)
            return true
        end
        i == 20 && break
        fact = nt_jacobian(oracle, nt_hessian(oracle), d)
        issuccess(fact) || break
        step = fact \ (residual / 2)
        nt_count!(:newton_steps)
        accepted = false
        for k in 0:19
            candidate = w + exp2(-k) * step
            if nt_load_w!(oracle, candidate)
                trial = Cones.hess_prod!(similar(p), p - candidate, oracle)
                trial .-= Cones.grad(oracle) + q
                if norm(trial) < norm(residual)
                    w = candidate
                    accepted = true
                    break
                end
            end
            nt_count!(:backtrack)
        end
        accepted || break
    end
    nt_count!(:newton_fail)
    return false
end

function nt_mixed_scaling(cone, s, z, mu, variant)
    rtmu = sqrt(mu)
    # Hypatia already loaded the live barrier at p. Reuse every master product in V4.
    variant == 4 && return NTPrimalMixed(cone, rtmu)
    p, q = s / rtmu, z / rtmu
    oracle = variant == 9 ? cone : deepcopy(cone)
    nt_load_w!(oracle, p) || return nothing
    if variant in (5, 8)
        nt_newton_w!(oracle, p, q) || return nothing
    elseif variant in (6, 9)
        # Homogeneity gives d_N/sqrt(mu) and d_C/sqrt(mu) directly at p.
        dn = p - Cones.inv_hess_prod!(similar(p), q, oracle)
        nt_count!(:setup_d3)
        dc = Cones.inv_hess_prod!(similar(p), copy(Cones.dder3(oracle, dn)), oracle)
        nt_load_w!(oracle, p + dn / 2 + 3 * dc / 8) || return nothing
    end
    W = nt_hessian(oracle)
    if variant in (6, 7, 9)
        # At p, H(p)p = -g(p) can be evaluated without cancellation (V7).
        v = variant == 7 ? -Cones.grad(oracle) : W * p
        denom = variant == 7 ? Cones.get_nu(oracle) : dot(p, v)
        denom > 0 || return nothing
        W = Symmetric(W + q * q' / dot(q, p) - v * v' / denom)
    end
    all(isfinite, W) || return nothing
    fact = cholesky(W; check = false)
    issuccess(fact) || return nothing
    jac = variant == 8 ? nt_jacobian(oracle, W, p - oracle.point) : nothing
    !isnothing(jac) && !issuccess(jac) && return nothing
    return NTMixed(oracle, W, fact, jac, rtmu)
end


# Diagnostic for loss of definiteness or Newton stagnation in the dense
# Float64 blocks. Factor locally with more precision. Keep the global KKT
# factorization and all its triangular solves in the solver's precision.
const NT_REFERENCE_BITS = Ref(0)
struct NTReferenceBlock{S,T}
    block::S
    R::UpperTriangular{T,Matrix{T}}
end
nt_sqrt_prod!(prod, arr, sc::NTReferenceBlock) = mul!(prod, sc.R, arr)
nt_prod!(prod, arr, sc::NTReferenceBlock) = mul!(prod, sc.R', sc.R * arr)
function nt_corr(sc::NTReferenceBlock, ds, dz)
    return setprecision(BigFloat, NT_REFERENCE_BITS[]) do
        eltype(ds).(nt_corr(sc.block, BigFloat.(ds), BigFloat.(dz)))
    end
end

nt_bigcone(c::Cones.HypoPerLog) = Cones.HypoPerLog{BigFloat}(c.dim)
nt_bigcone(c::Cones.GeneralizedPower) = Cones.GeneralizedPower{BigFloat}(BigFloat.(c.α), c.n)
nt_bigcone(c::Cones.HypoGeoMean) = Cones.HypoGeoMean{BigFloat}(c.dim)
nt_bigcone(c::Cones.EpiRelEntropy) = Cones.EpiRelEntropy{BigFloat}(c.dim)
nt_bigcone(c::Cones.EpiTrRelEntropyTri) = Cones.EpiTrRelEntropyTri{BigFloat,BigFloat}(c.dim)

function nt_reference_scaling(cone, s, z, mu, variant)
    return setprecision(BigFloat, NT_REFERENCE_BITS[]) do
        oracle = nt_bigcone(cone)
        Cones.setup_data!(oracle)
        sc = nt_mixed_scaling(oracle, BigFloat.(s), BigFloat.(z), BigFloat(mu), variant)
        isnothing(sc) && return nothing
        R = UpperTriangular(Matrix{eltype(s)}(sc.fact.U))
        return NTReferenceBlock(sc, R)
    end
end
