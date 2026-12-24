# system solver that eliminates x: all (y, z) with A'y + G'z = r are w0 + N v, where the
# columns of N span the null space of [A' G'], and v solves N_z' H^-1 N_z v = ... (dimension p + q - n)
# basis = :qr (orthonormal N from QR of [A; G]) or :lu (N = P [-L1' \ L2'; I] from LU with row pivoting)
using LinearAlgebra, Printf
import Hypatia
import Hypatia.Cones
const NUM_SOLVES = Ref(0)
mutable struct DualChol{T <: Real} <: S.SymIndefSystemSolver{T}
    basis::Symbol
    F; R::UpperTriangular{T, Matrix{T}}; Nz::Matrix{T}; N::Matrix{T}; HN::Matrix{T}; lhs::Matrix{T}; fact
    L1; L2::Matrix{T}; perm::Vector{Int}; n::Int; p::Int; q::Int; idxs
    rhs_sub::S.Point{T}; sol_sub::S.Point{T}; sol_const::S.Point{T}; rhs_const::S.Point{T}
    DualChol{T}(basis) where {T <: Real} = (s = new{T}(); s.basis = basis; s)
end
function S.load(s::DualChol{T}, solver::S.Solver{T}) where {T <: Real}
    m = solver.model; (n, p, q) = (s.n, s.p, s.q) = (m.n, m.p, m.q); d = p + q - n
    M = zeros(T, p + q, n); copyto!(view(M, 1:p, :), m.A); copyto!(view(M, p .+ (1:q), :), m.G)
    if s.basis == :qr
        s.F = qr!(M); s.R = UpperTriangular(s.F.R)
        s.N = lmul!(s.F.Q, [zeros(T, n, d); Matrix{T}(I, d, d)])
    else
        s.F = lu!(M); s.R = UpperTriangular(s.F.U); s.perm = s.F.p
        s.L1 = UnitLowerTriangular(s.F.factors[1:n, 1:n]); s.L2 = s.F.factors[(n + 1):end, 1:n]
        s.N = zeros(T, p + q, d); s.N[s.perm, :] = [-(s.L1' \ s.L2'); Matrix{T}(I, d, d)]
    end
    s.Nz = s.N[p .+ (1:q), :]; s.HN = zeros(T, q, d); s.lhs = zeros(T, d, d); s.idxs = m.cone_idxs
    S.setup_point_sub(s, m)
    return s
end
# product with the block that the symmetric indefinite system has for the cone
Hinv!(prod, arr, cone) = Cones.use_dual_barrier(cone) ? Cones.hess_prod!(prod, arr, cone) : Cones.inv_hess_prod!(prod, arr, cone)
function S.update_lhs(s::DualChol{T}, solver::S.Solver{T}) where {T <: Real}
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
function S.solve_subsystem3(s::DualChol{T}, solver::S.Solver{T}, sol::S.Point{T}, rhs::S.Point{T}) where {T <: Real}
    NUM_SOLVES[] += 1
    m = solver.model; (n, p, q) = (s.n, s.p, s.q); d = p + q - n; zr = p .+ (1:q)
    t = [rhs.y; rhs.z]; Hz = zeros(T, q)
    addH!(t, z) = (for (cone, idxs) in zip(m.cones, m.cone_idxs); Hinv!(view(Hz, idxs), z[idxs], cone); end; @views t[zr] .+= Hz; t)
    if s.basis == :qr
        w = lmul!(s.F.Q, [s.R' \ rhs.x; zeros(T, d)])
        addH!(t, w[zr])
        Qt = lmul!(s.F.Q', copy(t)); v = d > 0 ? -(s.fact \ Qt[(n + 1):end]) : zeros(T, 0)
        w .+= s.N * v
        t = [rhs.y; rhs.z]; addH!(t, w[zr])
        x = s.R \ lmul!(s.F.Q', t)[1:n]
    else
        (B, R) = (s.perm[1:n], s.perm[(n + 1):end]); w = zeros(T, p + q)
        w[B] = s.L1' \ (s.R' \ rhs.x); addH!(t, w[zr])
        v = d > 0 ? -(s.fact \ (t[R] - s.L2 * (s.L1 \ t[B]))) : zeros(T, 0)
        w[B] .-= s.L1' \ (s.L2' * v); w[R] = v
        t = [rhs.y; rhs.z]; addH!(t, w[zr])
        x = s.R \ (s.L1 \ t[B])
    end
    sol.vec[1:n] = x; sol.vec[n .+ (1:(p + q))] = w
    return sol
end
