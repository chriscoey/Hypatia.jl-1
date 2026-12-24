# the same elimination with pivots: rows of G with a single nonzero D, at most one per column.
# M = [A; G] = [D 0; C F] (rows: pivots P, others R; columns: pivot u, others v), so M'w = r is
# w_P = D^-1 (r_u - C' w_R) and F' w_R = r_v; only F (dense QR) needs a factorization
include("dualchol.jl")
using SparseArrays
mutable struct DualPiv{T <: Real} <: S.SymIndefSystemSolver{T}
    P::Vector{Int}; R::Vector{Int}; u::Vector{Int}; v::Vector{Int}; D::Vector{T}; C::SparseMatrixCSC{T, Int}; F; RF::UpperTriangular{T, Matrix{T}}; NF::Matrix{T}
    Nz::Matrix{T}; HN::Matrix{T}; lhs::Matrix{T}; fact; n::Int; p::Int; q::Int
    rhs_sub::S.Point{T}; sol_sub::S.Point{T}; sol_const::S.Point{T}; rhs_const::S.Point{T}
    DualPiv{T}() where {T <: Real} = new{T}()
end
function S.load(s::DualPiv{T}, solver::S.Solver{T}) where {T <: Real}
    m = solver.model; (n, p, q) = (s.n, s.p, s.q) = (m.n, m.p, m.q); d = p + q - n
    G = sparse(m.G); M = [sparse(m.A); G]; Gt = sparse(G'); colmax = vec(maximum(abs, M, dims = 1))
    piv = zeros(Int, n)
    for i in 1:q
        r = nzrange(Gt, i); length(r) == 1 || continue
        j = rowvals(Gt)[first(r)]; a = abs(nonzeros(Gt)[first(r)])
        a >= 1e-3 * colmax[j] && (piv[j] == 0 || a > abs(G[piv[j], j])) && (piv[j] = i)
    end
    s.u = findall(!iszero, piv); s.v = findall(iszero, piv); s.P = p .+ piv[s.u]; s.R = setdiff(1:(p + q), s.P)
    s.D = [M[i, j] for (i, j) in zip(s.P, s.u)]; s.C = M[s.R, s.u]; k = length(s.u); nv = n - k
    if nv > 0
        s.F = qr!(Matrix(M[s.R, s.v])); s.RF = UpperTriangular(s.F.R); s.NF = lmul!(s.F.Q, [zeros(T, nv, d); Matrix{T}(I, d, d)])
    else
        s.F = nothing; s.NF = Matrix{T}(I, d, d)
    end
    N = zeros(T, p + q, d); N[s.R, :] = s.NF; N[s.P, :] = -(Diagonal(s.D) \ (s.C' * s.NF))
    s.Nz = N[p .+ (1:q), :]; s.HN = zeros(T, q, d); s.lhs = zeros(T, d, d)
    S.setup_point_sub(s, m)
    return s
end
S.update_lhs(s::DualPiv{T}, solver::S.Solver{T}) where {T <: Real} = invoke(S.update_lhs, Tuple{Any, S.Solver{T}}, s, solver)
function S.update_lhs(s, solver::S.Solver{T}) where {T <: Real} # as for DualChol
    m = solver.model; d = size(s.lhs, 1); fill!(s.lhs, 0); rows = 0
    d > 0 && for (cone, idxs) in zip(m.cones, m.cone_idxs)
        arr = view(s.Nz, idxs, :)
        if Cones.use_sqrt_hess_oracles(d, cone)
            prod = view(s.HN, rows .+ (1:length(idxs)), :); rows += length(idxs)
            Cones.use_dual_barrier(cone) ? Cones.sqrt_hess_prod!(prod, arr, cone) : Cones.inv_sqrt_hess_prod!(prod, arr, cone)
        else
            prod = zeros(T, length(idxs), d); Hinv!(prod, arr, cone); mul!(s.lhs, arr', prod, true, true)
        end
    end
    rows > 0 && (V = s.HN[1:rows, :]; T <: LinearAlgebra.BlasReal ? BLAS.syrk!('U', 'T', one(T), V, one(T), s.lhs) : mul!(s.lhs, V', V, true, true))
    d > 0 && (solver.time_upfact += @elapsed s.fact = Hypatia.posdef_fact_copy!(Symmetric(zero(s.lhs), :U), Symmetric(s.lhs, :U)))
    S.solve_subsystem3(s, solver, s.sol_const, s.rhs_const)
    return s
end
function S.solve_subsystem3(s::DualPiv{T}, solver::S.Solver{T}, sol::S.Point{T}, rhs::S.Point{T}) where {T <: Real}
    NUM_SOLVES[] += 1
    m = solver.model; (n, p, q) = (s.n, s.p, s.q); d = p + q - n; zr = p .+ (1:q); nv = length(s.v)
    Hz = zeros(T, q); w = zeros(T, p + q)
    addH!(t, w) = (for (cone, idxs) in zip(m.cones, m.cone_idxs); Hinv!(view(Hz, idxs), w[p .+ idxs], cone); end; @views t[zr] .+= Hz; t)
    ru = rhs.x[s.u]
    lift!(w, wR) = (w[s.R] = wR; w[s.P] = (ru - s.C' * wR) ./ s.D; w)
    wR = nv > 0 ? lmul!(s.F.Q, [s.RF' \ rhs.x[s.v]; zeros(T, d)]) : zeros(T, d)
    t = addH!([rhs.y; rhs.z], lift!(w, wR))
    y = t[s.R] - s.C * (t[s.P] ./ s.D)
    d > 0 && (dv = s.fact \ (s.NF' * y); wR .-= s.NF * dv)
    t = addH!([rhs.y; rhs.z], lift!(w, wR))
    x = zeros(T, n); x[s.u] = t[s.P] ./ s.D
    nv > 0 && (x[s.v] = s.RF \ lmul!(s.F.Q', t[s.R] - s.C * x[s.u])[1:nv])
    sol.vec[1:n] = x; sol.vec[n .+ (1:(p + q))] = w
    return sol
end
