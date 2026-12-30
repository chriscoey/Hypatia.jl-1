# Independent checker of the claims of a conic solver, in 256 bits.
#   min c'x : A x = b, h - G x = s in S;   dual: c + A'y + G'z = 0, z in S*
# S is K or, if `ud`, K*, where K is the cone with the barrier. No function of Hypatia is used here.
using LinearAlgebra, GenericLinearAlgebra
const B = BigFloat # 256 bits by default
const rt2 = sqrt(B(2))

# a cone K: type t, complex or not, sizes d, data p (powers, matrices, functions)
struct KD
    t::Symbol
    c::Bool
    d::Tuple
    p::Any
end

svlen(c, d) = c ? d^2 : d * (d + 1) ÷ 2
function dim(k::KD)
    (t, c, d) = (k.t, k.c, k.d)
    w = c ? 2 : 1
    t in (:nn, :l2, :sq) && return d[1]
    t in (:psd, :dnn) && return svlen(c, d[1])
    t == :sp && return w * length(k.p.I) - (w - 1) * d[1]
    t == :lmi && return length(k.p)
    t == :inf && return 1 + w * d[1]
    t == :spt && return 1 + svlen(c, d[1])
    t == :spm && return 1 + w * d[1] * d[2]
    t == :mps && return svlen(c, d[1]) + 1 + w * d[1] * d[2]
    t == :gp && return length(k.p) + d[1]
    t in (:pm, :gm) && return 1 + d[1]
    t == :rd && return 1 + svlen(c, d[1])
    t == :lg && return 2 + d[1]
    t == :ld && return 2 + svlen(c, d[1])
    t == :ss && return 2 + (k.p.mat ? svlen(c, d[1]) : d[1])
    t == :re && return 1 + 2d[1]
    t == :tr && return 1 + 2svlen(c, d[1])
    t == :wn && return size(k.p[1], 1)
    t == :wp && return svlen(false, d[1]) * size(k.p[1], 1)
    t in (:w1, :w2) && return d[1] * size(k.p[1], 1)
end

# ---------- vectors to matrices (upper triangle by columns, off-diagonal entries times sqrt 2) ----------
function smat(x, c)
    d = c ? isqrt(length(x)) : (isqrt(8length(x) + 1) - 1) ÷ 2
    M = zeros(c ? Complex{B} : B, d, d)
    i = 0
    for j in 1:d, l in 1:j
        if l == j
            M[j, j] = x[i += 1]
        elseif c
            M[l, j] = complex(x[i + 1], x[i + 2]) / rt2
            M[j, l] = conj(M[l, j])
            i += 2
        else
            M[l, j] = M[j, l] = x[i += 1] / rt2
        end
    end
    return M
end
function svec(M, c)
    x = B[]
    for j in axes(M, 2), l in 1:j
        l == j ? push!(x, real(M[j, j])) : c ? push!(x, rt2 * real(M[l, j]), rt2 * imag(M[l, j])) : push!(x, rt2 * M[l, j])
    end
    return x
end
cvec(x, c) = c ? complex.(x[1:2:end], x[2:2:end]) : x
rvec(x, c) = c ? collect(Iterators.flatten((real(a), imag(a)) for a in x)) : vec(x)
pd(M) = issuccess(cholesky(Hermitian(M); check = false))
eigs(M) = eigen(Hermitian(M))
fun(f, M) = (E = eigs(M); E.vectors * Diagonal(f.(E.values)) * E.vectors')

# ---------- K as a set of linear matrix inequalities, where it is one: the matrices M_j(x) ----------
const LINEAR = (:dnn, :sp, :lmi, :wn, :wp, :w1, :w2)
blk(L, i) = ((i - 1) * L + 1):(i * L)
function lin(k::KD, x)
    (t, c) = (k.t, k.c)
    if t == :psd
        return [smat(x, c)]
    elseif t == :dnn
        M = smat(x, false)
        return [[M]; [fill(M[i, j], 1, 1) for j in axes(M, 2) for i in 1:(j - 1)]]
    elseif t == :sp # rows I, columns J of the lower triangle
        M = zeros(c ? Complex{B} : B, k.d[1], k.d[1])
        n = 0
        for (i, j) in zip(k.p.I, k.p.J)
            if i == j
                M[i, i] = x[n += 1]
            else
                M[i, j] = c ? complex(x[n + 1], x[n + 2]) / rt2 : x[n + 1] / rt2
                M[j, i] = conj(M[i, j])
                n += c ? 2 : 1
            end
        end
        return [M]
    elseif t == :lmi
        return [sum(x[i] * k.p[i] for i in eachindex(x))]
    end
    Λ(P, v) = P' * (v .* P)
    t == :wn && return [Λ(P, x) for P in k.p]
    (R, U) = (k.d[1], size(k.p[1], 1))
    X = [x[blk(U, i)] for i in 1:(length(x) ÷ U)]
    t == :w1 && return [Λ(P, X[1] + σ * X[r]) for P in k.p for r in 2:R for σ in (1, -1)]
    return map(k.p) do P
        L = size(P, 2)
        M = zeros(B, R * L, R * L)
        if t == :w2 # arrow matrix
            for r in 1:R
                M[blk(L, r), blk(L, r)] = Λ(P, X[1])
                r > 1 && (M[blk(L, r), blk(L, 1)] = M[blk(L, 1), blk(L, r)] = Λ(P, X[r]))
            end
        else # :wp, a block matrix
            i = 0
            for a in 1:R, b in 1:a
                Y = Λ(P, X[i += 1]) / (a == b ? 1 : rt2)
                M[blk(L, a), blk(L, b)] = M[blk(L, b), blk(L, a)] = Y
            end
        end
        return M
    end
end
# basis[j][i] = M_j(e_i), so the adjoint is X -> (tr M_j(e_i) X)_i
const BASIS = Dict{Any, Any}()
function basis(k::KD)
    get!(BASIS, (k.t, k.c, k.d, objectid(k.p))) do
        n = dim(k)
        E = [lin(k, B.(1:n .== i)) for i in 1:n]
        return [[E[i][j] for i in 1:n] for j in eachindex(E[1])]
    end
end
ip(X, Y) = real(dot(X, Y))
adj(k, Xs) = sum([ip(Mi, X) for Mi in Mj] for (Mj, X) in zip(basis(k), Xs))

# ---------- the univariate functions h of the spectral cones, and sup_{x > 0} -a x - h(x) ----------
hval(h, x) = h.n == :log ? -log(x) : h.n == :ent ? x * log(x) : h.n == :neg ? -x^B(h.e) : x^B(h.e)
function hconj(h, a)
    h.n == :log && return a > 0 ? -1 - log(a) : B(Inf)
    h.n == :ent && return exp(-a - 1)
    p = B(h.e)
    h.n == :neg && return a > 0 ? (1 - p) * (a / p)^(p / (p - 1)) : B(Inf)
    return a < 0 ? (p - 1) * (-a / p)^(p / (p - 1)) : zero(B)
end

# ---------- x in the interior of K, by the definition of the cone ----------
relent(V, W) = (lW = fun(log, W); real(tr(W * lW)) - real(tr(W * fun(log, V))))
function inK(k::KD, x)
    (t, c, d) = (k.t, k.c, k.d)
    (t == :psd || t in LINEAR) && return all(pd, lin(k, x))
    t == :nn && return all(>(0), x)
    t == :l2 && return x[1] > norm(x[2:end])
    t == :sq && return x[1] > 0 && x[2] > 0 && 2x[1] * x[2] > sum(abs2, x[3:end])
    t == :inf && return x[1] > maximum(abs, cvec(x[2:end], c))
    if t == :spt
        W = smat(x[2:end], c)
        return pd(x[1] * I - W) && pd(x[1] * I + W)
    elseif t == :spm
        W = reshape(cvec(x[2:end], c), d)
        return x[1] > 0 && pd(x[1]^2 * I - W * W')
    elseif t == :mps
        n = svlen(c, d[1])
        W = reshape(cvec(x[(n + 2):end], c), d)
        return x[n + 1] > 0 && pd(2x[n + 1] * smat(x[1:n], c) - W * W')
    elseif t == :gp
        m = length(k.p)
        return all(>(0), x[1:m]) && prod(x[1:m] .^ k.p) > norm(x[(m + 1):end])
    end
    (u, w) = (x[1], x[2:end])
    t == :pm && return all(>(0), w) && prod(w .^ k.p) > u
    t == :gm && return all(>(0), w) && prod(w)^(one(B) / d[1]) > u
    if t == :rd
        W = smat(w, c)
        return pd(W) && real(det(W))^(one(B) / d[1]) > u
    elseif t == :re
        (v, w) = (w[1:d[1]], w[(d[1] + 1):end])
        return all(>(0), v) && all(>(0), w) && u > sum(w .* log.(w ./ v))
    elseif t == :tr
        n = svlen(c, d[1])
        (V, W) = (smat(w[1:n], c), smat(w[(n + 1):end], c))
        return pd(V) && pd(W) && u > relent(V, W)
    end
    (v, w) = (x[2], x[3:end])
    v > 0 || return false
    t == :lg && return all(>(0), w) && v * sum(log.(w ./ v)) > u
    W = (t == :ld || k.p.mat) ? smat(w, c) : nothing
    t == :ld && return pd(W) && v * log(real(det(W / v))) > u
    λ = k.p.mat ? eigs(W).values : w # :ss
    return all(>(0), λ) && u > v * sum(hval(k.p.h, a / v) for a in λ)
end

# ---------- z in the interior of K*: :in, :out or :und (undecided) ----------
# closed forms first; else a proof: for K = {x : M_j(x) >= 0}, z is inside if z = sum_j M_j*(X_j) with all
# X_j > 0, and outside if <z, p> < 0 for some p in K. `hint` is a point of K near the minimizer of
# <z, x> - sum_j log det M_j(x), or nothing.
function inD(k::KD, z, hint = nothing)
    (t, c, d) = (k.t, k.c, k.d)
    t in LINEAR && return lincert(k, z, hint)
    t == :tr && return trcert(k, z, hint)
    return indual(k, z) ? :in : :out
end
function indual(k::KD, z)
    (t, c, d) = (k.t, k.c, k.d)
    t in (:nn, :psd, :l2, :sq) && return inK(k, z) # self-dual
    t == :inf && return z[1] > sum(abs, cvec(z[2:end], c))
    t == :spt && return z[1] > sum(abs, eigs(smat(z[2:end], c)).values)
    if t == :spm # the sum of the singular values, from the eigenvalues +-sigma of [0 W; W' 0]
        W = reshape(cvec(z[2:end], c), d)
        return z[1] > sum(abs, eigs([zeros(B, d[1], d[1]) W; W' zeros(B, d[2], d[2])]).values) / 2
    elseif t == :mps
        n = svlen(c, d[1])
        (Y, W) = (smat(z[1:n], c), reshape(cvec(z[(n + 2):end], c), d))
        return pd(Y) && 2z[n + 1] > real(tr(W' * (Hermitian(Y) \ W)))
    elseif t == :gp
        m = length(k.p)
        return all(>(0), z[1:m]) && prod((z[1:m] ./ k.p) .^ k.p) > norm(z[(m + 1):end])
    end
    (u, w) = (z[1], z[2:end])
    t == :pm && return u < 0 && all(>(0), w) && prod((w ./ k.p) .^ k.p) > -u
    t == :gm && return u < 0 && all(>(0), w) && d[1] * prod(w)^(one(B) / d[1]) > -u
    if t == :rd
        W = smat(w, c)
        return u < 0 && pd(W) && d[1] * real(det(W))^(one(B) / d[1]) > -u
    elseif t == :re
        (v, w) = (w[1:d[1]], w[(d[1] + 1):end])
        return u > 0 && all(>(0), v) && all(u * (1 + log(a / u)) + b > 0 for (a, b) in zip(v, w))
    end
    (v, w) = (z[2], z[3:end])
    t == :lg && return u < 0 && all(>(0), w) && v - u * (d[1] + sum(log.(w ./ -u))) > 0
    W = (t == :ld || k.p.mat) ? smat(w, c) : nothing
    t == :ld && return u < 0 && pd(W) && v - u * (d[1] + log(real(det(W / -u)))) > 0
    λ = k.p.mat ? eigs(W).values : w # :ss
    return u > 0 && v > u * sum(hconj(k.p.h, a / u) for a in λ)
end

# damped Newton with exact values; `stop(x, d)` decides from a point and its Newton step
function newton(val, der, stop, x; itmax = 150)
    for _ in 1:itmax
        (g, H) = der(x)
        F = cholesky(Symmetric(H); check = false)
        issuccess(F) || return :und
        d = -(F \ g)
        r = stop(x, d)
        r === nothing || return r
        λ = sqrt(max(-dot(g, d), 0))
        (t, f) = (λ < 1 / 4 ? one(B) : 1 / (1 + λ), val(x))
        while !(val(x + t * d) < f) # not needed for self-concordant functions
            (t /= 2) < 1e-20 && return :und
        end
        while val(x + 2t * d) < val(x + t * d) && t < 1e30
            t *= 2
        end
        x += t * d
    end
    return :und
end
function lincert(k, z, hint)
    M = basis(k)
    x = (hint === nothing || !inK(k, hint)) ? ctr(k) : B.(hint)
    dot(z, x) > 0 || return :out
    x *= sum(size(m[1], 1) for m in M) / dot(z, x)
    val(x) = (Fs = [cholesky(Hermitian(m); check = false) for m in lin(k, x)]; all(issuccess, Fs) ? dot(z, x) - sum(logdet, Fs) : B(Inf))
    function der(x)
        (g, H) = (copy(z), zeros(B, length(x), length(x)))
        for (Mj, m) in zip(M, lin(k, x))
            L = cholesky(Hermitian(m)).L
            Y = reduce(hcat, [vec(L \ (L \ Mi)') for Mi in Mj]) # M_j(e_i) scaled to M_j(x) = I
            g -= [real(tr(reshape(y, size(L)))) for y in eachcol(Y)]
            H += real(Y' * Y)
        end
        return (g, H)
    end
    function stop(x, d)
        dot(z, x) > 0 || return :out # x is in K
        inK(k, x - d) || return nothing
        # X_j = M_j(x)^-1 M_j(x - d) M_j(x)^-1 > 0, and z is the sum of the adjoints
        Xs = [(F = cholesky(Hermitian(m)); F \ (F \ n)') for (m, n) in zip(lin(k, x), lin(k, x - d))]
        return norm(z - adj(k, Xs)) < 1e-40 * norm(z) ? :in : :und
    end
    return newton(val, der, stop, x)
end
# z = (u, Zv, Zw) is in K* iff psi(V) = <Zv, V> / u - tr exp(log V - I - Zw / u) >= 0 for all V > 0. psi is convex
# (Lieb) and homogeneous, so psi(V) >= <grad psi(V0), V>: grad psi(V0) > 0 at one V0 proves it.
function trcert(k, z, hint)
    n = svlen(k.c, k.d[1])
    (u, zv, H) = (z[1], z[2:(n + 1)], -I - smat(z[(n + 2):end], k.c) / z[1])
    (u > 0 && pd(smat(zv, k.c))) || return :out
    psi(v) = dot(zv, v) / u - real(tr(fun(exp, fun(log, smat(v, k.c)) + H)))
    val(v) = pd(smat(v, k.c)) ? psi(v) - logdet(cholesky(Hermitian(smat(v, k.c)))) : B(Inf)
    v = B.((hint === nothing || !inK(k, hint) ? ctr(k) : hint)[2:(n + 1)])
    stop(v, d) = psi(v) < 0 ? :out : pd(smat(fdgrad(psi, v), k.c)) ? :in : nothing
    psi(v) > 0 && (v *= k.d[1] / psi(v))
    return newton(val, v -> (fdgrad(val, v), fdhess(val, v)), stop, v)
end
# derivatives by central differences, accurate to about 30 digits in 256 bits
step(x) = B(2)^-100 * norm(x)
unit(x, i) = B.(eachindex(x) .== i)
fdgrad(f, x, t = step(x)) = [(f(x + t * unit(x, i)) - f(x - t * unit(x, i))) / 2t for i in eachindex(x)]
function fdhess(f, x, t = B(2)^40 * step(x))
    H = reduce(hcat, [(fdgrad(f, x + t * unit(x, i), t) - fdgrad(f, x - t * unit(x, i), t)) / 2t for i in eachindex(x)])
    return (H + H') / 2
end

# a point well inside K
function ctr(k::KD)
    (t, c, d, n) = (k.t, k.c, k.d, dim(k))
    e(m) = svec(Matrix{B}(I, m, m), c)
    t == :nn && return ones(B, n)
    t == :psd && return e(d[1])
    t == :dnn && return svec(Matrix{B}(I, d[1], d[1]) .+ 1 / B(d[1]), false)
    t == :sp && return vcat([i == j ? B[1] : zeros(B, c ? 2 : 1) for (i, j) in zip(k.p.I, k.p.J)]...)
    t == :lmi && return B.(1:n .== 1)
    t in (:l2, :inf, :spt, :spm) && return B.(1:n .== 1)
    t == :sq && return B.(1:n .<= 2)
    t == :mps && return [e(d[1]); 1; zeros(B, n - 1 - svlen(c, d[1]))]
    t == :gp && return B.(1:n .<= length(k.p))
    t in (:pm, :gm) && return [zero(B); ones(B, d[1])]
    t == :rd && return [zero(B); e(d[1])]
    t == :lg && return [-one(B); ones(B, d[1] + 1)]
    t == :ld && return [-one(B); 1; e(d[1])]
    t == :ss && return [d[1] * max(hval(k.p.h, one(B)), 0) + 1; 1; k.p.mat ? e(d[1]) : ones(B, d[1])]
    t == :re && return ones(B, n)
    t == :tr && return [one(B); e(d[1]); e(d[1])]
    U = size(k.p[1], 1)
    t == :wn && return ones(B, n)
    t == :wp && return vcat([fill(B(a == b), U) for a in 1:d[1] for b in 1:a]...)
    return B.(1:n .<= U)
end

# ---------- the judgement ----------
# A claim: status and point of the solver, plus what defines its tolerances: the scales by which it divided the rows
# and columns, the norms of c, b, h and the constant of the objective in its own scaled and reduced model.
Base.@kwdef struct Claim
    status::Symbol
    x::Vector{<:Real} = Float64[]
    y::Vector{<:Real} = Float64[]
    s::Vector{<:Real} = Float64[]
    z::Vector{<:Real} = Float64[]
    pobj::Real = NaN
    dobj::Real = NaN
    cs::Vector{<:Real} = Float64[] # empty: not scaled
    bs::Vector{<:Real} = Float64[]
    hs::Vector{<:Real} = Float64[]
    norms::NTuple{3, Float64} = (0.0, 0.0, 0.0)
    off::Float64 = 0.0
    its::Vector{<:Real} = Float64[] # the last iterate itself, before it is divided by tau and unscaled
    itz::Vector{<:Real} = Float64[]
end
const TOL = (feas = eps()^0.5, rel = eps()^0.5, abs = eps()^0.75, infeas = eps()^0.75, near = 1000)
const SLACK = 2 # allowed for the rounding with which the solver itself evaluates its tests
# A residual is at rounding level if it is removed by a change of the data, x and y relative to each entry and of s and z
# relative to the largest entry in each cone, by at most ROUND eps times the number of terms of the sums (n + p + q).
# `rel` gives the size of this change in units of eps.
const ROUND = 10
rel(res, terms) = maximum(((r, t),) -> iszero(r) ? 0.0 : Float64(abs(r) / t) / eps(), zip(res, terms); init = 0.0)

# 0 if x is strictly inside, else the smallest power of ten t for which x + t |x| e is inside; NaN if undecided
function outside(test, x, e)
    r = test(x)
    r == :in && return 0.0
    r == :und && return NaN
    for j in -20:0
        test(x + B(10)^j * norm(x) / norm(e) * e) == :in && return 10.0^j
    end
    return Inf
end
yes(t) = t ? :in : :out
function worst(v)
    any(>(0), filter(!isnan, v)) && return maximum(filter(!isnan, v))
    return any(isnan, v) ? NaN : 0.0
end
# how far s (z) is outside, relative to |s| and in units of the rounding allowance dim(k) eps; NaN undecided
function memberships(ks, ud, ids, s, z)
    side(x, hint, dual) = worst(map(eachindex(ks)) do i
        (k, xi, hi) = (ks[i], B.(x[ids[i]]), B.(hint[ids[i]]))
        d = dual[i]
        outside(v -> d ? inD(k, v, hi) : yes(inK(k, v)), xi, d ? dualpoint(k) : ctr(k)) / (dim(k) * eps())
    end)
    return (side(s, z, ud), side(z, s, .!ud))
end
# a point inside K*
function dualpoint(k)
    get!(DUALPOINT, (k.t, k.c, k.d, objectid(k.p))) do
        k.t in LINEAR && return adj(k, [Matrix{eltype(m)}(I, size(m)) for m in lin(k, ctr(k))])
        e = ctr(k) # signs turned where K and K* differ
        k.t in (:pm, :gm, :rd, :lg, :ld) && (e[1] = -one(B) / 2)
        k.t in (:lg, :ld, :ss) && (e[2] = 4k.d[1] + 4)
        k.t == :tr && return [one(B); 4e[2:end]]
        k.t == :re && return [one(B); 4e[2:end]]
        return e
    end
end
const DUALPOINT = Dict{Any, Any}()

# exact solvability of M v = r for Float64 data, by elimination in 256 bits
function solvable(M, r)
    W = B.([M r])
    row = 1
    for j in axes(M, 2)
        row > size(W, 1) && break
        (a, i) = findmax(abs, W[row:end, j])
        a <= 1e-40 * maximum(abs, M; init = 1.0) && continue
        W[[row, row + i - 1], :] = W[[row + i - 1, row], :]
        for l in (row + 1):size(W, 1)
            W[l, :] -= W[l, j] / W[row, j] * W[row, :]
        end
        row += 1
    end
    return all(abs.(W[row:end, end]) .<= 1e-40 * maximum(abs, r; init = 1.0))
end

# M: the model (c, A, b, G, h, ks, ud, ids, truth). Returns (outcome, reasons, numbers) with outcome
#   :right, :wrong, :weaker (nothing wrong is claimed, but less than possible) or :undecided
# the least-norm solution of A x = b and the projection of c onto the span of the rows of A
function shifts(A, b, c)
    x0 = zero(c); Pc = zero(c); Q = Vector{B}[]; rhs = B[]
    for i in axes(A, 1) # Gram-Schmidt, twice
        (q, d, n) = (A[i, :], b[i], norm(A[i, :]))
        for _ in 1:2, (u, e) in zip(Q, rhs); w = dot(u, q); q -= w * u; d -= w * e; end
        norm(q) > 1e-10 * n || continue
        push!(rhs, d / norm(q)); push!(Q, q / norm(q))
    end
    for (u, e) in zip(Q, rhs); x0 += e * u; Pc += dot(u, c) * u; end
    return x0, Pc
end

function judge(M, C::Claim, tol = TOL)
    (c, A, b, G, h) = (B.(M.c), B.(M.A), B.(M.b), B.(M.G), B.(M.h))
    (T, st) = (M.truth, string(C.status))
    near = startswith(st, "Near")
    claim = Symbol(near ? st[5:end] : st)
    why = String[] # what is wrong
    nums = Dict{Symbol, Float64}()
    unproved = false
    says(q, text) = (q || push!(why, text); q)
    hard = T.kind == :hard

    if claim in (:Optimal, :PrimalInfeasible, :DualInfeasible)
        (x, y, s, z) = (B.(C.x), B.(C.y), B.(C.s), B.(C.z))
        o(v, n) = isempty(v) ? ones(B, n) : B.(v)
        (cs, bs, hs) = (o(C.cs, length(c)), o(C.bs, length(b)), o(C.hs, length(h)))
        f = B(near ? tol.near : 1)
        nrm(v) = isempty(v) ? zero(B) : norm(v, Inf)
        root = isempty(b) ? one(B) : sqrt(B(length(c))) # the solver may measure the residual of x in rotated coordinates
        (po, du) = (dot(c, x), -dot(b, y) - dot(h, z))
        (aA, aG) = (abs.(A), abs.(G))
        round = ROUND * (length(c) + length(b) + length(h))
        largest(v) = reduce(vcat, [k.t == :nn ? abs.(v[i]) : fill(norm(v[i], Inf), length(i)) for (k, i) in zip(M.ks, M.ids)])
        (ax, ay, az, as) = (abs.(x), abs.(y), largest(z), largest(s))
        (tp, td) = (dot(abs.(c), ax), dot(abs.(b), ay) + dot(abs.(h), abs.(z))) # sums of the sizes of the terms
        if claim == :Optimal
            (rx, ry, rz) = (c + A' * y + G' * z, A * x - b, G * x + s - h)
            r = (nrm(rx ./ cs) / (1 + max(nrm(c ./ cs), C.norms[1])) / root, nrm(ry ./ bs) / (1 + max(nrm(b ./ bs), C.norms[2])),
                nrm(rz ./ hs) / (1 + max(nrm(h ./ hs), C.norms[3]))) ./ (f * tol.feas)
            nums[:res] = maximum(r)
            size1 = max(1, min(abs(po - C.off), abs(du - C.off)))
            nums[:gap] = abs(po - du) / max(f * tol.abs, f * tol.rel * size1)
            nums[:obj] = max(abs(po - C.pobj), abs(du - C.dobj)) / (f * tol.rel * max(1, abs(po), abs(du)))
            back = maximum(rel.((rx, ry, rz), (abs.(c) + aA' * ay + aG' * az, aA * ax + abs.(b), aG * ax + as + abs.(h))))
            nums[:back] = back
            says(nums[:res] <= SLACK || back <= round, "residual")
            says(nums[:gap] <= SLACK || abs(po - du) <= round * eps() * (tp + td), "gap")
            says(nums[:obj] <= 10 || nums[:obj] * tol.rel * f <= round * eps() * (tp + td), "reported value")
            v = max(T.lo - min(po, du), max(po, du) - T.hi, 0) / max(1, abs(T.lo)) # distance to the known value
            if T.kind == :feas
                nums[:value] = v / (f * tol.rel)
                # weak duality with the planted points: what the residuals of this point can explain
                low = T.lo - dot(T.y, ry) - dot(T.z, rz)
                up = T.hi - dot(T.x, rx)
                room = 1e-30 * (1 + abs(low) + abs(up))
                says(po >= low - room && du <= up + room, "value impossible for points in the cones")
            elseif hard && !isnan(T.lo)
                nums[:value] = v / (f * tol.rel)
                says(nums[:value] <= 1000, "value")
            end
        elseif claim == :PrimalInfeasible
            r = A' * y + G' * z
            nums[:res] = du > 0 ? nrm(r ./ cs) / root / (f * tol.infeas * du) : Inf
            nums[:back] = max(rel(r, aA' * ay + aG' * az), rel(max(-du, 0), td))
            says(nums[:res] <= SLACK || nums[:back] <= round, "certificate")
        else
            nums[:res] = po < 0 ? max(nrm((A * x) ./ bs), nrm((G * x + s) ./ hs)) / (f * tol.infeas * -po) : Inf
            nums[:back] = max(rel(A * x, aA * ax), rel(G * x + s, aG * ax + as), rel(max(po, 0), tp))
            says(nums[:res] <= SLACK || nums[:back] <= round, "certificate")
        end
        (ms, mz) = memberships(M.ks, M.ud, M.ids, s, z)
        (nums[:s], nums[:z]) = (ms, mz)
        for (m, name, used) in ((ms, "s", claim != :PrimalInfeasible), (mz, "z", claim != :DualInfeasible))
            used || continue
            isnan(m) ? (unproved = true) : says(m <= 1, "$name outside")
        end
    elseif claim in (:PrimalIllPosed, :DualIllPosed)
        # the certificate in the scaled model of the solver: exact after a change of each entry of [G h] or [c'; A; G],
        # relative to the largest entry of G in its row (or the rows of the cone) or of [A; G] in its column, or to its own
        # entry of h or c. The solver can add the solution x0 of A x = b to x, and y0 with A'y0 = -c to y, so without them too
        (big1, scl) = (v -> isempty(v) ? zero(B) : norm(v, Inf), (v, n) -> isempty(v) ? ones(B, n) : B.(v))
        (cs, bs, hs) = (scl(C.cs, length(c)), scl(C.bs, length(b)), scl(C.hs, length(h)))
        (x, y, s, z) = (B.(C.x) .* cs, B.(C.y) .* bs, B.(C.s) ./ hs, B.(C.z) .* hs)
        (c1, A1, b1, G1, h1) = (c ./ cs, (A ./ bs) ./ cs', b ./ bs, (G ./ hs) ./ cs', h ./ hs)
        or(u, v) = iszero(u) ? abs(v) : u
        f = B(near ? tol.near : 1) * tol.infeas
        (x0, Pc) = shifts(A1, b1, c1)
        change(res, obj, size, v, sz, own) = (e = dot(max.(sz, abs.(own)), abs.(v)); iszero(size) || iszero(e) ? B(Inf) : max(res / size, obj / e))
        if claim == :PrimalIllPosed
            sz = [big1(G1[i, :]) for i in eachindex(h1)]
            for (k, ix) in zip(M.ks, M.ids)
                sz[ix] .= k.t == :nn ? or.(sz[ix], h1[ix]) : or(maximum(sz[ix]), big1(h1[ix]))
            end
            (r, obj) = (A1' * y + G1' * z, dot(b1, y) + dot(h1, z))
            nums[:res] = minimum(change(big1(r + q), abs(obj + o), dot(sz, abs.(z)), z, sz, h1) for (q, o) in ((zero(Pc), 0), (Pc, dot(x0, c1)))) / f
        else
            sz = [or(max(big1(A1[:, j]), big1(G1[:, j])), c1[j]) for j in eachindex(c1)]
            nums[:res] = minimum(change(max(big1(A1 * v), big1(G1 * v + s)), abs(dot(c1, v)), big1(s), v, sz, c1) for v in (x, x - x0)) / f
        end
        says(nums[:res] <= SLACK, "ill-posed certificate")
        (ms, mz) = memberships(M.ks, M.ud, M.ids, s, z)
        (nums[:s], nums[:z]) = (ms, mz)
        (m, name) = claim == :PrimalIllPosed ? (mz, "z") : (ms, "s")
        isnan(m) ? (unproved = true) : says(m <= 1, "$name outside")
    elseif claim == :PrimalInconsistent
        says(!solvable(A, b), "equalities are consistent")
    elseif claim == :DualInconsistent
        says(!solvable([A' G'], -c), "dual equalities are consistent")
    end
    if !isempty(C.its) # the iterate that the cones accepted
        (nums[:its], nums[:itz]) = memberships(M.ks, M.ud, M.ids, C.its, C.itz)
        claim in (:Optimal, :PrimalInfeasible, :DualInfeasible) && isempty(filter(w -> endswith(w, "outside"), why)) &&
            for (m, name, used) in ((nums[:its], "iterate s", claim != :PrimalInfeasible), (nums[:itz], "iterate z", claim != :DualInfeasible))
                used && !isnan(m) && says(m <= 1, "$name outside")
            end
    end

    # the claim against the planted answer
    best = hard ? T.right : T.kind == :feas ? (:Optimal,) : T.kind == :infe ? (:PrimalInfeasible, :PrimalInconsistent) : (:DualInfeasible, :DualInconsistent)
    # an ill-posed claim needs its certificate and a planted answer that names IllPosed
    claim in (:PrimalIllPosed, :DualIllPosed) && (claim = :IllPosed)
    claims = (:Optimal, :PrimalInfeasible, :DualInfeasible, :IllPosed, :PrimalInconsistent, :DualInconsistent, :NonfiniteData)
    claim in claims || return (:weaker, why, nums)
    hard && claim in T.within && return (isempty(why) ? :undecided : :wrong, why, nums)
    says(claim in best, "the model is $(T.kind)")
    isempty(why) || return (:wrong, why, nums)
    unproved && return (:undecided, ["membership"], nums)
    return (near ? :weaker : :right, why, nums)
end
