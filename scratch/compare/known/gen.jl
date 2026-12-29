# Conic models with known answers, for every cone type of Hypatia. A seed gives the same model on every
# Julia version (own random numbers); `finger` of the data shows it.
include(joinpath(@__DIR__, "check.jl"))
import Hypatia
import Hypatia: Cones, PolyUtils
import Random

mutable struct Rng # splitmix64
    s::UInt64
end
function next(r::Rng)
    z = (r.s += 0x9e3779b97f4a7c15)
    z = (z ⊻ (z >> 30)) * 0xbf58476d1ce4e5b9
    z = (z ⊻ (z >> 27)) * 0x94d049bb133111eb
    return z ⊻ (z >> 31)
end
un(r) = (next(r) >> 11) * 2.0^-53 # in [0, 1)
pick(r, a) = a[firstindex(a) + Int(next(r) % UInt64(length(a)))]
nor(r) = sum(un(r) for _ in 1:12) - 6 # nearly normal, exact arithmetic
nors(r, n...) = B[nor(r) for _ in CartesianIndices(n)]

# ---------- the cones ----------
const NAMES = split("nonneg psd dnn psdsparse lmi norminf eucl persquare spectri spectral matpersq genpow powmean " *
    "geomean rootdet perlog perlogdet sepspectral relent trrelent wsos wsospsd wsosl1 wsosl2")
const PS = Dict{Any, Any}()
# real polynomials of degree 2 hd in nv variables on a box, or complex ones on the unit disk
function wsos(nv, hd, c)
    get!(PS, (nv, hd, c)) do
        Random.seed!(1)
        c || return (r = PolyUtils.interpolate(PolyUtils.BoxDomain{Float64}(-ones(nv), ones(nv)), hd); (Ps = [B.(P) for P in r.Ps], pts = r.pts))
        r = PolyUtils.interpolate(ComplexF64, hd, nv, [z -> 1 - sum(abs2, z)], [1])
        return (Ps = [Complex{B}.(P) for P in r.Ps], pts = nothing)
    end
end
function powers(r, m) # positive multiples of 1/16 with sum 1
    a = ones(Int, m)
    for _ in 1:(16 - m)
        a[pick(r, 1:m)] += 1
    end
    return B.(a) / 16
end
function cone(name, r)
    c = pick(r, (false, false, true))
    d = pick(r, 1:4)
    name == "nonneg" && return KD(:nn, false, (pick(r, 1:12),), nothing)
    name == "psd" && return KD(:psd, c, (d,), nothing)
    name == "dnn" && return KD(:dnn, false, (1 + d,), nothing)
    if name == "psdsparse"
        d += 1
        impl = pick(r, (:PSDSparseDense, :PSDSparseCholmod, :PSDSparseChordal))
        IJ = [(i, j) for j in 1:d for i in j:d if i == j || (impl == :PSDSparseChordal ? j == 1 || i == j + 1 : un(r) < 0.5)]
        return KD(:sp, c, (d,), (I = first.(IJ), J = last.(IJ), impl = impl))
    elseif name == "lmi"
        d += 1
        sym() = (M = [c ? complex(pick(r, -4:4), i == j ? 0 : pick(r, -4:4)) : pick(r, -4:4) for i in 1:d, j in 1:d]; M + M')
        n = pick(r, 2:min(6, svlen(c, d)))
        As = [[one(sym())]; [sym() for _ in 2:n]]
        while rank(reduce(hcat, [Float64.(svec(M, c)) for M in As])) < n # else K contains a line
            As[pick(r, 2:n)] = sym()
        end
        return KD(:lmi, c, (d,), [(c ? Complex{B} : B).(M) for M in As])
    end
    name == "norminf" && return KD(:inf, c, (d,), nothing)
    name == "eucl" && return KD(:l2, false, (pick(r, 1:8),), nothing)
    name == "persquare" && return KD(:sq, false, (pick(r, 2:8),), nothing)
    name == "spectri" && return KD(:spt, c, (min(d, 3),), nothing)
    name in ("spectral", "matpersq") && return KD(name == "spectral" ? :spm : :mps, c, minmax(min(d, 2), pick(r, 1:3)), nothing)
    name == "genpow" && return KD(:gp, false, (d,), powers(r, pick(r, 2:4)))
    name == "powmean" && return KD(:pm, false, (d,), powers(r, d))
    name == "geomean" && return KD(:gm, false, (d,), nothing)
    name == "rootdet" && return KD(:rd, c, (min(d, 3),), nothing)
    name == "perlog" && return KD(:lg, false, (d,), nothing)
    name == "perlogdet" && return KD(:ld, c, (min(d, 3),), nothing)
    if name == "sepspectral"
        h = pick(r, ((n = :log, e = 0.0), (n = :ent, e = 0.0), (n = :neg, e = 0.5), (n = :neg, e = 0.7), (n = :pow, e = 1.5), (n = :pow, e = 2.0)))
        mat = pick(r, (false, true))
        return KD(:ss, c && mat, (mat ? min(d, 3) : d,), (; h, mat))
    end
    name == "relent" && return KD(:re, false, (d,), nothing)
    name == "trrelent" && return KD(:tr, c, (c ? min(d, 2) : min(d, 3),), nothing)
    if name == "wsos"
        (nv, hd) = pick(r, c ? ((1, 1), (1, 2), (1, 4), (2, 1)) : ((1, 1), (1, 3), (1, 6), (2, 1), (2, 3), (4, 1)))
        return KD(:wn, c, (nv,), wsos(nv, hd, c).Ps)
    end
    (nv, hd) = pick(r, ((1, 1), (1, 3), (2, 1), (2, 2), (4, 1)))
    U = binomial(nv + 2hd, nv)
    R = pick(r, 2:(U > 14 ? 2 : U > 5 ? 3 : 4))
    return KD(name == "wsospsd" ? :wp : name == "wsosl1" ? :w1 : :w2, false, (R, nv), wsos(nv, hd, false).Ps)
end

# the same cone in Hypatia; s is in K*, not K, if ud
canflip(k) = !(k.t in (:nn, :psd, :l2, :sq))
function hypatia(k::KD, ud::Bool, T = Float64)
    (t, d) = (k.t, k.d)
    R = k.c ? Complex{T} : T
    C = Cones
    f(M) = Matrix{R}(M)
    use_dual = ud
    t == :nn && return C.Nonnegative{T}(d[1])
    t == :psd && return C.PosSemidefTri{T, R}(dim(k))
    t == :dnn && return C.DoublyNonnegativeTri{T}(dim(k); use_dual)
    t == :sp && return C.PosSemidefTriSparse{getfield(C, k.p.impl), T, R}(d[1], k.p.I, k.p.J; use_dual)
    t == :lmi && return C.LinMatrixIneq{T, R}(f.(k.p); use_dual)
    t == :inf && return C.EpiNormInf{T, R}(dim(k); use_dual)
    t == :l2 && return C.EpiNormEucl{T}(d[1])
    t == :sq && return C.EpiPerSquare{T}(d[1])
    t == :spt && return C.EpiNormSpectralTri{T, R}(dim(k); use_dual)
    t == :spm && return C.EpiNormSpectral{T, R}(d...; use_dual)
    t == :mps && return C.MatrixEpiPerSquare{T, R}(d...; use_dual)
    t == :gp && return C.GeneralizedPower{T}(T.(k.p), d[1]; use_dual)
    t == :pm && return C.HypoPowerMean{T}(T.(k.p); use_dual)
    t == :gm && return C.HypoGeoMean{T}(dim(k); use_dual)
    t == :rd && return C.HypoRootdetTri{T, R}(dim(k); use_dual)
    t == :lg && return C.HypoPerLog{T}(dim(k); use_dual)
    t == :ld && return C.HypoPerLogdetTri{T, R}(dim(k); use_dual)
    if t == :ss
        h = k.p.h.n == :log ? C.NegLogSSF() : k.p.h.n == :ent ? C.NegEntropySSF() : k.p.h.n == :pow ? C.Power12SSF(k.p.h.e) :
            k.p.h.e == 0.5 ? C.NegSqrtSSF() : C.NegPower01SSF(k.p.h.e)
        return C.EpiPerSepSpectral{k.p.mat ? C.MatrixCSqr{T, R} : C.VectorCSqr{T}, T}(h, d[1]; use_dual)
    end
    t == :re && return C.EpiRelEntropy{T}(dim(k); use_dual)
    t == :tr && return C.EpiTrRelEntropyTri{T, R}(dim(k); use_dual)
    use_dual = !ud # these cones have the barrier of K, their dual cone
    U = size(k.p[1], 1)
    t == :wn && return C.WSOSInterpNonnegative{T, R}(U, f.(k.p); use_dual)
    t == :wp && return C.WSOSInterpPosSemidefTri{T}(d[1], U, f.(k.p); use_dual)
    t == :w1 && return C.WSOSInterpEpiNormOne{T}(d[1], U, f.(k.p); use_dual)
    return C.WSOSInterpEpiNormEucl{T}(d[1], U, f.(k.p); use_dual)
end

# ---------- barriers F with their parameters nu, written from the definitions ----------
ld(M) = logdet(cholesky(Hermitian(M)))
function barrier(k::KD, x)
    (t, c, d) = (k.t, k.c, k.d)
    if t == :psd || t in LINEAR
        f = -sum(ld, lin(k, x))
        # for the two norm cones, Hypatia counts Lambda_1 less often
        t in (:w1, :w2) && (f += (d[1] - 2) * sum(ld(P' * (x[1:size(P, 1)] .* P)) for P in k.p))
        return f
    end
    t == :nn && return -sum(log, x)
    t == :l2 && return -log((x[1]^2 - sum(abs2, x[2:end])) / 2)
    t == :sq && return -log(x[1] * x[2] - sum(abs2, x[3:end]) / 2)
    t == :inf && return -sum(w -> log(x[1]^2 - abs2(w)), cvec(x[2:end], c)) + (d[1] - 1) * log(x[1])
    t == :spt && return -ld(x[1]^2 * I - smat(x[2:end], c)^2) + (d[1] - 1) * log(x[1])
    t == :spm && return (W = reshape(cvec(x[2:end], c), d); -ld(x[1]^2 * I - W * W') + (d[1] - 1) * log(x[1]))
    if t == :mps
        n = svlen(c, d[1])
        W = reshape(cvec(x[(n + 2):end], c), d)
        return -ld(2x[n + 1] * smat(x[1:n], c) - W * W') + (d[1] - 1) * log(x[n + 1])
    elseif t == :gp
        (u, w) = (x[1:length(k.p)], x[(length(k.p) + 1):end])
        return -log(prod(u .^ (2k.p)) - sum(abs2, w)) - sum((1 .- k.p) .* log.(u))
    end
    (u, w) = (x[1], x[2:end])
    t == :pm && return -log(prod(w .^ k.p) - u) - sum(log, w)
    t == :gm && return -log(prod(w)^(one(B) / d[1]) - u) - sum(log, w)
    t == :rd && return (l = ld(smat(w, c)); -log(exp(l / d[1]) - u) - l)
    if t == :re
        (v, w) = (w[1:d[1]], w[(d[1] + 1):end])
        return -log(u - sum(w .* log.(w ./ v))) - sum(log, v) - sum(log, w)
    elseif t == :tr
        n = svlen(c, d[1])
        (V, W) = (smat(w[1:n], c), smat(w[(n + 1):end], c))
        return -log(u - relent(V, W)) - ld(V) - ld(W)
    end
    (v, w) = (x[2], x[3:end])
    t == :lg && return -log(v * sum(log.(w ./ v)) - u) - log(v) - sum(log, w)
    t == :ld && return (l = ld(smat(w, c)); -log(v * (l - d[1] * log(v)) - u) - log(v) - l)
    λ = k.p.mat ? eigs(smat(w, c)).values : w
    return -log(u - v * sum(hval(k.p.h, a / v) for a in λ)) - log(v) - sum(log, λ)
end
function nu(k::KD)
    (t, d) = (k.t, k.d)
    t == :dnn && return d[1] * (d[1] + 1) ÷ 2
    t in (:nn, :psd, :sp, :lmi) && return d[1]
    t in (:l2, :sq) && return 2
    t in (:inf, :spt, :spm, :mps, :pm, :gm, :rd) && return 1 + d[1]
    t == :gp && return 1 + length(k.p)
    t in (:lg, :ld, :ss) && return 2 + d[1]
    t in (:re, :tr) && return 1 + 2d[1]
    return (t == :wn ? 1 : t == :w2 ? 2 : d[1]) * sum(P -> size(P, 2), k.p)
end
function neggrad(k, x)
    (k.t == :psd || k.t in LINEAR) || return -fdgrad(y -> barrier(k, y), x)
    k.t == :psd && return svec(inv(smat(x, k.c)), k.c)
    g = adj(k, inv.(lin(k, x)))
    if k.t in (:w1, :w2)
        U = size(k.p[1], 1)
        g[1:U] -= (k.d[1] - 2) * adj(KD(:wn, false, (0,), k.p), [inv(P' * (x[1:U] .* P)) for P in k.p])
    end
    return g
end

# ---------- random points on the boundary of K, many of them on small faces ----------
some(r, x) = B[un(r) < 0.4 ? 0 : a for a in x] # set some entries to zero
function lowrank(r, d, c) # Hermitian, singular
    G = nors(r, d, pick(r, min(1, d - 1):(d - 1)))
    c && (G = complex.(G, nors(r, size(G)...)))
    return G * G'
end
function bnd(k::KD, r)
    (t, c, d) = (k.t, k.c, k.d)
    small(n) = B.([10.0^(un(r) < 0.3 ? -pick(r, 1:6) : 0) * (0.1 + un(r)) for _ in 1:n]) # some small entries
    t == :nn && return some(r, small(d[1]))
    t == :psd && return svec(lowrank(r, d[1], c), c)
    t == :dnn && return svec((G = some(r, abs.(nors(r, d[1], pick(r, 1:(d[1] - 1))))); reshape(G, d[1], :) * reshape(G, d[1], :)'), false)
    if t == :sp # sums of rank one matrices on pairs of the pattern
        x = zeros(B, dim(k))
        n = 0
        at = Dict{Any, Int}()
        for (i, j) in zip(k.p.I, k.p.J)
            at[(i, j)] = n + 1
            n += (c && i != j) ? 2 : 1
        end
        for (i, j) in zip(k.p.I, k.p.J)
            (i != j && un(r) < 0.7) || continue
            (a, b, φ) = (nor(r), nor(r), 6 * un(r))
            x[at[(i, i)]] += a^2
            x[at[(j, j)]] += b^2
            x[at[(i, j)]] += rt2 * a * b * (c ? cos(B(φ)) : 1)
            c && (x[at[(i, j)] + 1] += rt2 * a * b * sin(B(φ)))
        end
        return iszero(x) ? B.(1:n .== 1) : x - minimum(eigs(lin(k, x)[1]).values) * ctr(k)
    elseif t == :lmi
        x = [zero(B); nors(r, dim(k) - 1)]
        x[1] = -minimum(eigs(lin(k, x)[1]).values)
        return x
    end
    (w, w2) = (nors(r, dim(k)), nors(r, dim(k)))
    clip(x, u) = un(r) < 0.5 ? max(min(x, u), -u) : x # several entries of the largest size
    if t == :inf
        v = cvec(w[2:end], c)
        u = maximum(abs, v)
        for i in eachindex(v)
            un(r) < 0.4 && (v[i] *= u / abs(v[i]))
        end
        return [u; rvec(v, c)]
    end
    t == :l2 && return (w[1] = norm(w[2:end]); w)
    if t == :sq
        w[1] = small(1)[1]
        w[2] = sum(abs2, w[3:end]) / 2w[1]
        return un(r) < 0.1 ? B.(1:length(w) .== 1) : w
    elseif t in (:spt, :spm)
        W = t == :spt ? smat(w[2:end], c) : reshape(cvec(w[2:end], c), d)
        E = eigs(W * W')
        σ = [un(r) < 0.4 ? one(B) : B(un(r)) for _ in E.values]
        σ[end] = 1
        W = E.vectors * Diagonal(σ ./ sqrt.(abs.(E.values))) * E.vectors' * W # new singular values
        return [one(B); t == :spt ? svec((W + W') / 2, c) : rvec(W, c)]
    elseif t == :mps
        n = svlen(c, d[1])
        W = reshape(cvec(w[(n + 2):end], c), d)
        v = small(1)[1]
        U = W * W' / 2v
        un(r) < 0.5 && (U += lowrank(r, d[1], c))
        return [svec(U, c); v; w[(n + 2):end]]
    elseif t == :gp
        u = small(length(k.p))
        w = w[1:d[1]]
        return [u; w * (prod(u .^ k.p) / norm(w))]
    end
    v = small(d[1])
    c1 = t in (:rd, :ld, :tr) || (t == :ss && k.p.mat)
    # a positive definite matrix with these eigenvalues, or the vector
    rot(v) = c1 ? (E = eigs(lowrank(r, d[1], c) + I); svec(E.vectors * Diagonal(v) * E.vectors', c)) : v
    t == :pm && return un(r) < 0.2 ? [-B(un(r)); some(r, v)] : [prod(v .^ k.p); v]
    t in (:gm, :rd) && return un(r) < 0.2 ? [-B(un(r)); rot(some(r, v))] : [prod(v)^(one(B) / d[1]); rot(v)]
    if t in (:re, :tr)
        (a, b) = (rot(small(d[1])), rot(v))
        return [t == :re ? sum(b .* log.(b ./ a)) : relent(smat(a, c), smat(b, c)); a; b]
    end
    if t in (:lg, :ld, :ss)
        a = small(1)[1]
        return [t == :ss ? a * sum(hval(k.p.h, b / a) for b in v) : a * sum(log.(v ./ a)); a; rot(v)]
    end
    # WSOS: K is the cone of moments; atoms at points of the domain with the values v of extreme points
    U = size(k.p[1], 1)
    x = zeros(B, dim(k))
    for _ in 1:pick(r, 1:max(1, size(k.p[1], 2) - 1))
        at = B.(1:U .== pick(r, 1:U)) .* (0.1 + un(r))
        if t == :wn
            x += at
        elseif t == :wp
            e = nors(r, d[1])
            x += vcat([at * e[a] * e[b] * (a == b ? 1 : rt2) for a in 1:d[1] for b in 1:a]...)
        else
            e = nors(r, d[1] - 1)
            e = t == :w2 ? e / norm(e) : sign.(e)
            x += [at; vcat([at * a for a in e]...)]
        end
    end
    return x
end

# p in K at relative distance del from the boundary, and q = -grad F(p) in K*, scaled so that s has norm 1 to 2 and
# s'z = mu nu. Returns (s, z), with s in K* if ud.
function pair(k, ud, r, del, mu)
    (x, e) = (bnd(k, r), ctr(k))
    iszero(x) && (x = e)
    p = x / norm(x) + del * e / norm(e)
    q = neggrad(k, p)
    return ud ? (q / norm(q), mu * norm(q) * p) : (p, mu * q)
end
dualctr(k) = neggrad(k, ctr(k))

# ---------- models ----------
struct Mod
    c::Vector{Float64}
    A::Matrix{Float64}
    b::Vector{Float64}
    G::Matrix{Float64}
    h::Vector{Float64}
    ks::Vector{KD}
    ud::Vector{Bool}
    ids::Vector{UnitRange{Int}}
    truth::Any  # (kind, x, y, s, z in 256 bits, exact for the rounded data, lo, hi)
    par::Any
end
# a number that differs between models with different data, those of the cones included
function finger(M::Mod)
    parts = [[M.c, M.A, M.b, M.G, M.h]; [Float64.(f.(P)) for k in M.ks if k.p isa Vector{<:Matrix} for P in k.p for f in (real, imag)]]
    return foldl((a, x) -> (a ⊻ reinterpret(UInt64, x + 0.0)) * 0x00000100000001b3, Iterators.flatten(parts); init = 0xcbf29ce484222325)
end
ints(r, d...) = B[pick(r, -4:4) for _ in CartesianIndices(d)]
nonz(v) = (iszero(v[end]) && (v[end] = 1); v)

# all s and z blocks strictly inside, in 256 bits
insideS(k, ud, s, hint) = ud ? inD(k, s, hint) == :in : inK(k, s)
members(ks, ud, ids, s, z; both = true) = all(eachindex(ks)) do i
    (si, zi) = (s === nothing ? nothing : s[ids[i]], z === nothing ? nothing : z[ids[i]])
    (s === nothing || insideS(ks[i], ud[i], si, zi)) && (z === nothing || insideS(ks[i], !ud[i], zi, si))
end
# the smallest change dv, in the weights w, with M (v + dv) = rhs
function correct(M, v, w, rhs)
    res = rhs - M * v
    iszero(res) && return v
    MW = M * Diagonal(w)
    return v + Diagonal(w) * (MW' * ((MW * MW') \ res))
end

function build(name, seed; kind = nothing, del = nothing, near = nothing)
    r = Rng(UInt64(seed) * 1000 + findfirst(==(name), NAMES))
    foreach(_ -> next(r), 1:3)
    knd = pick(r, (:feas, :feas, :feas, :infe, :unbd))
    kind === nothing || (knd = kind)
    k = cone(name, r)
    ks = KD[k]
    more = pick(r, (:one, :one, :same, :mixed))
    dim(k) > 30 && (more = :one)
    more == :same && append!(ks, fill(k, pick(r, 1:2)))
    if more == :mixed
        for _ in 1:pick(r, 1:2)
            k2 = cone(pick(r, NAMES), r)
            dim(k2) <= 15 && push!(ks, k2)
        end
    end
    ud = Bool[canflip(k) && pick(r, (false, true)) for k in ks]
    ends = cumsum(dim.(ks))
    ids = [(e - dim(k) + 1):e for (e, k) in zip(ends, ks)]
    q = ends[end]
    expo = pick(r, 0:10) # distance to the boundary
    del === nothing || (expo = del)
    lmu = pick(r, (true, false)) ? pick(r, 6:12) : expo + pick(r, 0:3)
    (Gt, dep) = (pick(r, (:dense, :dense, :sparse, :id)), pick(r, (0, 0, 0, 10, 20, 30, 99)))
    near === nothing || (dep = near) # equalities dependent up to 2^-near
    (Sc, Sr) = (pick(r, (0, 0, 10, 20)), pick(r, (0, 0, 10, 20)))
    st = r.s
    for ex in expo:-1:0
        r.s = st # only the distance changes
        M = attempt(knd, ks, ud, ids, q, r, B(10)^-ex, B(10)^-lmu, Gt, dep, Sc, Sr)
        M === nothing || return Mod(M..., (; del = ex, mu = lmu, Gt, dep, Sc, Sr, more, asked = expo))
    end
    error("no model for $name $seed")
end

function attempt(knd, ks, ud, ids, q, r, del, mu, Gt, dep, Sc, Sr)
    sz = [pair(k, u, r, del, mu) for (k, u) in zip(ks, ud)]
    (s, z) = (reduce(vcat, first.(sz)), reduce(vcat, last.(sz)))
    ce = reduce(vcat, [u ? dualctr(k) : ctr(k) for (k, u) in zip(ks, ud)]) # inside S
    cz = reduce(vcat, [u ? ctr(k) : dualctr(k) for (k, u) in zip(ks, ud)]) # inside S*
    n = Gt == :id ? q : pick(r, 1:min(q, 12))
    knd == :unbd && n == 1 && (n = min(q, 2))
    p = pick(r, 0:(n - 1))
    knd == :infe && p == 0 && n >= q && (p = 1) # else G'z = 0 has only dependent columns
    G = Gt == :id ? -Matrix{B}(I, q, q) : ints(r, q, n)
    if Gt == :sparse
        for i in 1:q, j in 1:n
            i != j && un(r) < 0.8 && (G[i, j] = 0)
        end
    end
    Gt == :id || foreach(j -> iszero(G[j, j]) && (G[j, j] = 1), 1:n)
    A = ints(r, p, n)
    rank(Float64.(G)) < n && (G[1:n, 1:n] += 50I)
    rank(Float64.(A)) < p && (A[:, 1:p] += 50I)
    (x, y) = (ints(r, n) / 4, ints(r, p) / 4)
    f(v) = B.(Float64.(v))
    if p >= 2 && dep > 0 && (Gt != :id || dep < 99) && knd != :infe # equalities nearly or exactly dependent
        A[p, :] = dep == 99 ? A[1, :] + (p > 2) * A[2, :] : A[1, :] + B(2)^-dep * A[p, :]
    end
    wz = reduce(vcat, [fill(norm(z[i])^2, length(i)) for i in ids])
    wy = fill(1 + norm(z)^2, p)
    kd = pick(r, 1:n)
    (lo, hi) = (B(-Inf), B(Inf))
    if knd == :feas
        Gt == :id && (x = f(s))
        b = f(A * x)
        h = Gt == :id ? zeros(B, q) : f(G * x + s)
        c = f(-A' * y - G' * z)
        # exact points of the rounded model
        x = correct(A, x, ones(B, n), b)
        s = h - G * x
        yz = correct([A' G'], [y; z], [wy; wz], -c)
        (y, z) = (yz[1:p], yz[(p + 1):end])
        (lo, hi) = (-dot(b, y) - dot(h, z), dot(c, x))
        members(ks, ud, ids, s, z) || return nothing
    elseif knd == :infe # A'y + G'z = 0, b'y + h'z < 0
        if p > 0
            nonz(y)
            y[p] = sign(y[p])
            A[p, :] = f(-y[p] * (A[1:(p - 1), :]' * y[1:(p - 1)] + G' * z))
        else
            G = f(G - z * (z' * G) / dot(z, z))
        end
        yz = correct([A' G'], [y; z], [wy; wz], zeros(B, n))
        (y, z) = (yz[1:p], yz[(p + 1):end])
        members(ks, ud, ids, nothing, z) || return nothing
        th = B(10)^-pick(r, 0:5) * (sum(abs, y) + sum(abs, z))
        (b, h) = (ints(r, p) / 4, ints(r, q) / 4)
        h = f(h + ce * ((-th - dot(b, y) - dot(h, z)) / dot(ce, z)))
        -dot(b, y) - dot(h, z) > th / 2 || return nothing
        c = un(r) < 0.5 ? ints(r, n) / 4 : f(-A' * ints(r, p) / 4 - G' * cz)
        (x, s) = (nothing, nothing)
    else # A x = 0, s = -G x in S, c'x < 0
        x[kd] = 1
        if Gt == :id
            x = f(s)
            kd = argmax(abs.(x))
        else
            G[:, kd] = 0 * G[:, kd]
            G[:, kd] = f(-s - G * x)
        end
        A[:, kd] = 0 * A[:, kd]
        A[:, kd] = f(-A * x / x[kd])
        x = correct(A, x, ones(B, n), zeros(B, p))
        s = -G * x
        members(ks, ud, ids, s, nothing) || return nothing
        th = B(10)^-pick(r, 0:5) * sum(abs, x)
        c = ints(r, n) / 4
        c[kd] = 0
        c[kd] = f((-th - dot(c, x)) / x[kd])
        dot(c, x) < -th / 2 || return nothing
        x0 = ints(r, n) / 4
        (b, h) = (f(A * x0), f(G * x0 + ce))
        (y, z) = (nothing, nothing)
    end
    # sizes of the rows and columns, powers of 2, so nothing is rounded
    two(m) = B(2)^pick(r, 0:m)
    Dc = B[two(Sc) for _ in 1:n]
    Db = B[two(Sr) for _ in 1:p]
    Dh = reduce(vcat, [k.t == :nn ? B[two(Sr) for _ in i] : fill(two(Sr), length(i)) for (k, i) in zip(ks, ids)])
    sc(v, D) = v === nothing ? nothing : v .* D
    truth = (kind = knd, x = sc(x, 1 ./ Dc), y = sc(y, 1 ./ Db), s = sc(s, Dh), z = sc(z, 1 ./ Dh), lo, hi)
    (c, b, h, A, G) = (Dc .* c, Db .* b, Dh .* h, Db .* A .* Dc', Dh .* G .* Dc')
    all(v -> v == B.(Float64.(v)), (c, b, h, A, G)) || error("data not exact")
    return (Float64.(c), Float64.(A), Float64.(b), Float64.(G), Float64.(h), ks, ud, ids, truth)
end

# ---------- models at the edge, with small exact data and a proof by hand ----------
# (what, c, A, b, G, h, cone, value, right statuses, statuses that are right only within the tolerances)
const NEG = (n, rows) -> (G = zeros(rows, n); for i in 1:n; G[i, i] = -1; end; G)
function hard(i)
    psd(d) = KD(:psd, false, (d,), nothing)
    O(n) = zeros(0, n)
    # x = svec of a matrix, entries (1,1), (1,2), (2,2), (1,3), (2,3), (3,3)
    i == 1 && return ("min u, 2 u v >= 4: infimum 0 not attained (v = 2 / u)", [1.0, 0], O(2), Float64[], NEG(2, 3), [0, 0, 2.0], KD(:sq, false, (3,), nothing), 0, (:Optimal, :IllPosed), ())
    i == 2 && return ("min u, [u 1; 1 v] >= 0: infimum 0 not attained", [1.0, 0], O(2), Float64[], [-1.0 0; 0 0; 0 -1], [0, 1.0, 0], psd(2), 0, (:Optimal, :IllPosed), ())
    i == 3 && return ("min w, log w >= u: infimum 0 not attained", [0, 1.0], O(2), Float64[], [-1.0 0; 0 0; 0 -1], [0, 1.0, 0], KD(:lg, false, (1,), nothing), 0, (:Optimal, :IllPosed), ())
    i == 4 && return ("min w1, sqrt(w1 w2) >= 1: infimum 0 not attained", [1.0, 0], O(2), Float64[], [0 0; -1.0 0; 0 -1], [1.0, 0, 0], KD(:gm, false, (2,), nothing), 0, (:Optimal, :IllPosed), ())
    i == 5 && return ("min X22 + 2 X33, X11 = 0, X22 + X33 = 1: no interior point, value 1 at X = E22, dual y = (0, -1)", [0, 0, 1.0, 0, 0, 2], [1.0 0 0 0 0 0; 0 0 1 0 0 1], [0, 1.0], NEG(6, 6), zeros(6), psd(3), 1, (:Optimal, :IllPosed), ())
    i == 6 && return ("min x1, x1 = x2 = 1, x1 >= |(x2, x3)|: no interior point, value 1, dual y = (0, -1)", [1.0, 0, 0], [1.0 -1 0; 0 1 0], [0, 1.0], NEG(3, 3), zeros(3), KD(:l2, false, (3,), nothing), 1, (:Optimal, :IllPosed), ())
    i == 7 && return ("[0 1; 1 v] >= 0: infeasible without a certificate", [1.0], O(1), Float64[], reshape([0, 0, -1.0], 3, 1), [0, 1.0, 0], psd(2), NaN, (:IllPosed, :PrimalInfeasible), (:Optimal,))
    i == 8 && return ("min u, u >= -log v: unbounded without a ray that improves c'x", [1.0, 0], O(2), Float64[], [-1.0 0; 0 -1; 0 0], [0, 0, 1.0], KD(:re, false, (1,), nothing), NaN, (:IllPosed, :DualInfeasible), (:Optimal,))
end
function buildhard(seed)
    r = Rng(UInt64(seed) * 1000 + 999)
    foreach(_ -> next(r), 1:3)
    i = mod1(seed, 8)
    (what, c, A, b, G, h, k, v, right, within) = hard(i)
    (Sc, Sr) = (pick(r, (0, 10)), pick(r, (0, 10)))
    (Dc, Db, t) = ([2.0^pick(r, 0:Sc) for _ in c], [2.0^pick(r, 0:Sr) for _ in b], 2.0^pick(r, 0:Sr))
    truth = (kind = :hard, x = nothing, y = nothing, s = nothing, z = nothing, lo = B(v), hi = B(v), what, right, within)
    return Mod(Dc .* c, Db .* A .* Dc', Db .* b, t * G .* Dc', t * h, [k], [false], [1:dim(k)], truth, (; del = i, mu = 0, Gt = :hard, dep = 0, Sc, Sr, more = :one, asked = i))
end
