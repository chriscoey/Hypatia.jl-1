#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
preprocessing and initial point finding functions for interior point algorithms
=#

# Q factor of a sparse QR factorization A[prow, pcol] = Q R, with the row permutation
# included so that it is used like the Q factor of a dense A[:, p] = Q R
struct RowPermutedQ{T <: Real, F <: LinearAlgebra.AbstractQ{T}, I <: Integer} <:
       LinearAlgebra.AbstractQ{T}
    Q::F
    prow::Vector{I}
end

Base.size(Q::RowPermutedQ) = size(Q.Q)

function LinearAlgebra.lmul!(Q::RowPermutedQ, x::AbstractVecOrMat)
    x[Q.prow, :] = lmul!(Q.Q, copy(x))
    return x
end

function LinearAlgebra.lmul!(
    Qt::LinearAlgebra.AdjointQ{<:Real, <:RowPermutedQ},
    x::AbstractVecOrMat,
)
    return copyto!(x, lmul!(Qt.Q.Q', x[Qt.Q.prow, :]))
end

# G Q, where the product of a dense G and a sparse Q is slow
mul_G_Q(G, Q) = G * Q
mul_G_Q(G::Matrix, Q::RowPermutedQ) = permutedims(lmul!(Q', permutedims(G)))

# Q factor and column permutation of a pivoted QR factorization
function get_Q_piv(qr_fact::QRPivoted)
    # LAPACK does not set the permutation if the matrix has no rows
    col_piv = (isempty(qr_fact.factors) ? collect(1:size(qr_fact, 2)) : qr_fact.p)
    return (block_reflectors(qr_fact.Q), col_piv)
end

# Q as products I - V W V' of 32 reflectors I - tau v v', where inv(W) is upper triangular with the
# diagonal 1 / tau and the other entries of V'V. LAPACK would compute each W again in each product
block_reflectors(Q) = Q
function block_reflectors(
    Q::LinearAlgebra.QRPackedQ{T, Matrix{T}},
) where {T <: LinearAlgebra.BlasReal}
    W = zeros(T, min(32, length(Q.τ)), length(Q.τ))
    for idxs in Iterators.partition(eachindex(Q.τ), 32)
        V = tril!(Q.factors[idxs[1]:end, idxs])
        V[diagind(V)] .= 1
        W[eachindex(idxs), idxs] =
            inv(UpperTriangular(triu!(V' * V, 1) + Diagonal(inv.(Q.τ[idxs]))))
    end
    return LinearAlgebra.QRCompactWYQ(Q.factors, W)
end
@static if USE_GPL_LIBS
    function get_Q_piv(qr_fact::SparseArrays.SPQR.QRSparse)
        return (RowPermutedQ(qr_fact.Q, qr_fact.prow), qr_fact.pcol)
    end
end

# QR factorization of the independent columns of a matrix M, with M[:, idxs[col_perm]] = Q [R; 0],
# where idxs are their indices in increasing order
struct IndependentQR{T <: Real} <: Factorization{T}
    Q::LinearAlgebra.AbstractQ{T}
    R::UpperTriangular{T, <:AbstractMatrix{T}}
    col_perm::Vector{Int}
end

# least squares solution of M[:, idxs] x = b
function Base.:\(F::IndependentQR{T}, b::AbstractVector{T}) where {T <: Real}
    x = zeros(T, length(F.col_perm))
    x[F.col_perm] = F.R \ lmul!(F.Q', Vector(b))[axes(F.R, 1)]
    return x
end

# solution of M[:, idxs]' v = r with the least norm
function least_norm(F::IndependentQR{T}, r::AbstractVector{T}) where {T <: Real}
    v = zeros(T, size(F.Q, 1))
    v[axes(F.R, 1)] = F.R' \ r[F.col_perm]
    return lmul!(F.Q, v)
end

# pivoted QR factorization, sparse if M is, which may overwrite M
function pivoted_qr!(M::AbstractMatrix{T}, tol::Real) where {T <: Real}
    if USE_GPL_LIBS && T <: Float64
        (issparse(M) || M isa Diagonal) && return qr(sparse(M); tol)
    elseif issparse(M)
        @warn(
            "using dense factorizations of the equalities because sparse factorization for " *
            "number type $T is not supported by SparseArrays (or GPL libs are absent)",
            maxlog = 1
        )
    end
    return qr!((M isa Matrix ? M : Matrix(M)), ColumnNorm())
end

# QR factorization of the independent columns of M, which can be overwritten, and their indices. The
# columns belong to equalities M'w = r of the model. If some of these are dependent and not
# consistent with the others, set the status
function factorize_equalities!(
    solver::Solver{T},
    M::AbstractMatrix{T},
    r::AbstractVector{T},
    is_primal::Bool,
) where {T <: Real}
    num_eqs = size(M, 2)
    qr_fact = pivoted_qr!(M, solver.init_tol_qr)
    rank = get_rank_est(qr_fact, solver.init_tol_qr)
    name = (is_primal ? "primal" : "dual")

    if rank < num_eqs && !solver.preprocess
        message = "some $name equalities appear to be dependent (possibly inconsistent); try "
        solver.syssolver isa QRCholDenseSystemSolver{T} &&
            error(message * "using `preprocess = true` or another `syssolver`")
        @warn(message * "using preprocess = true")
        return (qr_fact, 1:num_eqs)
    end

    (Q, col_piv) = get_Q_piv(qr_fact)
    R = qr_fact.R
    R1 = UpperTriangular(R[1:rank, 1:rank])
    idxs = sort(col_piv[1:rank])
    col_perm = [searchsortedfirst(idxs, j) for j in col_piv[1:rank]]
    indep_fact = IndependentQR{T}(Q, R1, col_perm)
    rank == num_eqs && return (indep_fact, idxs)

    # M[:, col_piv] is Q [R1 R2; 0 0], so the solution Q [R1' \ r1; 0] of the equalities that are
    # kept gives the values R2' (R1' \ r1) for the others
    (r1, r2) = (r[col_piv[1:rank]], r[col_piv[(rank + 1):end]])
    res = R[1:rank, (rank + 1):end]' * (R1' \ r1) - r2
    residual_max = maximum(abs.(res) ./ max.(one(T), abs.(r2)))
    if residual_max > solver.tol_inconsistent
        if solver.verbose
            println(
                "some $name equality constraints are inconsistent " *
                "(relative residual $residual_max, tolerance $(solver.tol_inconsistent))",
            )
        end
        solver.status = (is_primal ? PrimalInconsistent : DualInconsistent)
    elseif solver.verbose
        println("$(num_eqs - rank) of $num_eqs $name equality constraints are dependent")
    end
    solver.kept_equalities = false
    return (indep_fact, idxs)
end

# largest absolute values in the columns (dims = 1) or rows (dims = 2) of a matrix, at least
# minval, in O(nnz + rows + columns) time for a SparseMatrixCSC
function max_abs(M::AbstractMatrix, dims::Int, minval::T) where {T <: Real}
    # keep any wider entry type
    R = promote_type(T, eltype(M))
    r = fill!(Matrix{R}(undef, dims == 1 ? (1, size(M, 2)) : (size(M, 1), 1)), minval)
    return vec(maximum!(abs_float, r, M; init = false))
end

max_abs(M::Diagonal, ::Int, minval::Real) = max.(abs_float.(M.diag), minval)

# float first since abs(typemin(Int)) is negative
abs_float(x::Real) = abs(float(x))

# largest absolute values in the columns and in the rows of [A; G]. Nothing if A or G is a linear
# operator, whose entries are not known
function data_sizes(model::Models.Model{T}) where {T <: Real}
    (; A, G) = model
    (A isa AbstractMatrix && G isa AbstractMatrix) || return nothing
    col_sizes = max.(max_abs(A, 1, zero(T)), max_abs(G, 1, zero(T)))
    return (col_sizes, vcat(max_abs(A, 2, zero(T)), max_abs(G, 2, zero(T))))
end

# whether res = M * v + u becomes zero after a change of each entry of M by at most tol times
# w[i, j], the smaller of the largest absolute values row_sizes[i] in its row and col_sizes[j] in
# its column. A row or column of zeros does not count, and if both are zero, w[i, j] is the largest
# size. Proof: with the sum d[i] of w[i, j] * |v[j]| over j, a change of M[i, j] by
# -sign(v[j]) * w[i, j] * res[i] / d[i] adds -res[i] to entry i of M * v, and it is at most
# tol * w[i, j] if |res[i]| <= tol * d[i]. If d[i] is 0, res[i] must be 0 and nothing changes
function is_zero_nearby(
    res,
    row_sizes,
    col_sizes,
    v::AbstractVector{T},
    tol::T,
) where {T <: Real}
    max_size = max(maximum(row_sizes; init = zero(T)), maximum(col_sizes; init = zero(T)))
    row_sizes = ifelse.(iszero.(row_sizes), max_size, row_sizes)
    col_sizes = ifelse.(iszero.(col_sizes), max_size, col_sizes)

    # with sorted col_sizes, the first k - 1 terms of d[i] have w[i, j] = col_sizes[j], and the
    # others have w[i, j] = row_sizes[i]
    order = sortperm(col_sizes)
    sorted_sizes = col_sizes[order]
    n = length(v)
    (first_sums, last_sums) = (zeros(T, n + 1), zeros(T, n + 1))
    for j in 1:n
        first_sums[j + 1] = first_sums[j] + sorted_sizes[j] * abs(v[order[j]])
    end
    for j in n:-1:1
        last_sums[j] = last_sums[j + 1] + abs(v[order[j]])
    end
    return all(zip(res, row_sizes)) do (res_i, row_size)
        k = searchsortedfirst(sorted_sizes, row_size)
        # a limit that overflows would allow any residual
        return abs(res_i) <= tol * (first_sums[k] + row_size * last_sums[k]) < Inf
    end
end

# rescale the rows and columns of the conic data to get an equivalent conic problem
function rescale_data(solver::Solver{T}) where {T <: Real}
    solver.rescale || return false
    (A, G) = (solver.model.A, solver.model.G)
    if !isa(A, AbstractMatrix) || !isa(G, AbstractMatrix)
        return false
    end
    return rescale_data(solver, A, G)
end

# separate method so that A and G have concrete types
function rescale_data(solver::Solver{T}, A, G) where {T <: Real}
    model = solver.model
    (c, b, h) = (model.c, model.b, model.h)

    minval = sqrt(eps(T))
    maxabsmin(v::AbstractVecOrMat) = mapreduce(abs, max, v; init = minval)
    A_cols = max_abs(A, 1, minval)
    A_rows = max_abs(A, 2, minval)
    G_cols = max_abs(G, 1, minval)
    G_rows = max_abs(G, 2, minval)

    @inbounds solver.c_scale =
        c_scale = T[sqrt(max(abs(c[j]), A_cols[j], G_cols[j])) for j in eachindex(c)]
    @inbounds solver.b_scale =
        b_scale = T[sqrt(max(abs(b[i]), A_rows[i])) for i in eachindex(b)]

    h_scale = solver.h_scale = ones(T, model.q)
    for (k, cone) in enumerate(model.cones)
        idxs = model.cone_idxs[k]
        if cone isa Cones.Nonnegative
            for i in idxs
                @inbounds h_scale[i] = sqrt(max(abs(h[i]), G_rows[i]))
            end
        else
            # TODO store single scale value only?
            @inbounds @views h_scale[idxs] .=
                sqrt(max(maxabsmin(h[idxs]), maxabsmin(G_rows[idxs])))
        end
    end

    # if a scale is not finite, keep the data unchanged, since a division by it would turn
    # entries that are too large for T into zeros, which the check of the data does not find
    all(scale -> all(isfinite, scale), (c_scale, b_scale, h_scale)) || return false

    c_diag = Diagonal(c_scale)
    model.c = c_diag \ c
    model.A = A / c_diag
    model.G = G / c_diag
    b_diag = Diagonal(b_scale)
    model.b = b_diag \ b
    ldiv!(b_diag, model.A)
    h_diag = Diagonal(h_scale)
    model.h = h_diag \ h
    ldiv!(h_diag, model.G)

    return true
end

function handle_dual_eq(::SystemSolver{T}, solver::Solver{T}) where {T <: Real}
    model = solver.model
    (; n, p, A, G) = model
    solver.x_keep_idxs = 1:n
    if iszero(n) ||
       solver.init_use_indirect ||
       !isa(A, AbstractMatrix) ||
       !isa(G, AbstractMatrix)
        return
    end

    # direct method
    AG = (iszero(p) ? copy(G) : vcat(A, G))
    (solver.AG_fact, idxs) = factorize_equalities!(solver, AG, model.c, false)
    length(idxs) == n && return

    # modify model to remove some primal variables x
    model.A = A[:, idxs]
    model.G = G[:, idxs]
    model.n = length(idxs)
    solver.x_keep_idxs = idxs
    return
end

# update data for c from dual equality preprocessing
# and return initial x as least squares solution to Ax = b, Gx = h - s
function update_dual_eq(
    ::SystemSolver{T},
    solver::Solver{T},
    init_s::Vector{T},
) where {T <: Real}
    model = solver.model

    model.c = model.c[solver.x_keep_idxs]
    iszero(model.n) && return zeros(T, 0)

    rhs_x = vcat(model.b, model.h - init_s)

    if solver.init_use_indirect ||
       !isa(model.A, AbstractMatrix) ||
       !isa(model.G, AbstractMatrix)
        # use indirect method TODO pick lsqr or lsmr
        if iszero(model.p)
            AG = model.G
        else
            AG = vcat(LinearMaps.LinearMap(model.A), LinearMaps.LinearMap(model.G))
        end
        return IterativeSolvers.lsqr(AG, rhs_x)
    end

    return solver.AG_fact \ rhs_x
end

function handle_primal_eq(solver::Solver{T}) where {T <: Real}
    model = solver.model
    (; n, p, A) = model
    solver.y_keep_idxs = 1:p
    solver.init_use_indirect && return

    # factorize a copy of A'
    Ap = (iszero(p) ? zeros(T, n, 0) : permutedims(A))
    (solver.Ap_fact, idxs) = factorize_equalities!(solver, Ap, model.b, true)
    length(idxs) == p && return

    # modify model to remove some dual variables y
    model.A = A[idxs, :]
    model.p = length(idxs)
    solver.y_keep_idxs = idxs
    return
end

# update data for b from primal equality preprocessing
# and return initial y as least squares solution to A'y = -c - G'z
function update_primal_eq(solver::Solver{T}, init_z::Vector{T}) where {T <: Real}
    model = solver.model
    model.b = model.b[solver.y_keep_idxs]
    function least_squares(rhs)
        solver.init_use_indirect || return solver.Ap_fact \ rhs
        # use indirect method TODO pick lsqr or lsmr
        return isempty(model.b) ? zeros(T, 0) : IterativeSolvers.lsqr(model.A', rhs)
    end
    solver.y_of_c = least_squares(model.c)
    return least_squares(mul!(copy(model.c), model.G', init_z, -1, -1))
end

# (pivoted) QR factorizations are usually rank-revealing but may be unreliable
# see http://www.math.sjsu.edu/~foster/rankrevealingcode.html
# TODO could replace this with rank(qr_fact) when available for both dense and sparse
@static if USE_GPL_LIBS
    get_rank_est(qr_fact::SparseArrays.SPQR.QRSparse, init_tol_qr::Real) = rank(qr_fact)
end

function get_rank_est(qr_fact::QRPivoted, init_tol_qr::Real)
    factors = qr_fact.factors
    rank_est = 0
    for i in diagind(factors)
        if abs(factors[i]) > init_tol_qr
            rank_est += 1
        end
    end
    return rank_est
end

# postprocess the interior point and save in result point
function postprocess(solver::Solver{T}) where {T <: Real}
    (; point, result, measures) = solver
    tau = point.tau[]

    (tau <= 0 || any(isnan, point.vec)) && return # there is no result

    # a solution is normalized by tau, but a certificate is not
    is_solution = !in(solver.status, certificate_statuses)
    scale = (is_solution ? tau : one(T))
    @. result.s = point.s / scale
    @. result.z = point.z / scale

    # undo the preprocessing of x and y
    result.x .= 0
    result.y .= 0
    @views @. result.x[solver.x_keep_idxs] = point.x / scale
    y = (is_solution ? point.y : certificate_y(solver)) / scale
    result.y[solver.y_keep_idxs] = y

    if solver.used_rescaling
        # unscale result
        result.s .*= solver.h_scale
        result.z ./= solver.h_scale
        result.y ./= solver.b_scale
        result.x ./= solver.c_scale
    end

    (; b, h) = solver.model
    primal_obj = (is_solution ? measures.primal_obj : measures.primal_obj_t)
    dual_obj = (is_solution ? measures.dual_obj : -dot(b, y) - dot(h, point.z))

    # the values can overflow, and then they do not prove the status
    is_claim = !in(solver.status, check_near_statuses)
    is_finite = isfinite(primal_obj) && isfinite(dual_obj) && all(isfinite, result.vec)
    is_claim && !is_finite && return

    (solver.primal_obj, solver.dual_obj) = (primal_obj, dual_obj)
    solver.has_result = true

    return
end
