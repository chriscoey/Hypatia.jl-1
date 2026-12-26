#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
rescaling, preprocessing and postprocessing of the model
=#

# Q factor of a sparse QR factorization A[prow, pcol] = Q R, with the row permutation
# included so that it is used like the Q factor of a dense A[:, p] = Q R
struct RowPermutedQ{T <: Real, F <: LinearAlgebra.AbstractQ{T}, I <: Integer} <:
       LinearAlgebra.AbstractQ{T}
    Q::F
    prow::Vector{I}
end

Base.size(Q::RowPermutedQ) = size(Q.Q)

function LinearAlgebra.lmul!(Q::RowPermutedQ, x::AbstractVector)
    x[Q.prow] = lmul!(Q.Q, copy(x))
    return x
end

function LinearAlgebra.lmul!(
    Qt::LinearAlgebra.AdjointQ{<:Real, <:RowPermutedQ},
    x::AbstractVector,
)
    return copyto!(x, lmul!(Qt.Q.Q', x[Qt.Q.prow]))
end

# Q factor and column permutation of a pivoted QR factorization
get_Q_piv(qr_fact::QRPivoted) = (qr_fact.Q, qr_fact.p)
@static if USE_GPL_LIBS
    function get_Q_piv(qr_fact::SparseArrays.SPQR.QRSparse)
        return (RowPermutedQ(qr_fact.Q, qr_fact.prow), qr_fact.pcol)
    end
end

# QR factorization of the independent columns of a matrix M, with M[:, idxs] = Q [R; 0]
struct IndependentQR{T <: Real} <: Factorization{T}
    Q::LinearAlgebra.AbstractQ{T}
    R::UpperTriangular{T, <:AbstractMatrix{T}}
end

# from a pivoted QR factorization of M and its rank, also returning the column indices
function independent_qr(qr_fact::Factorization{T}, rank::Integer) where {T <: Real}
    (Q, col_piv) = get_Q_piv(qr_fact)
    R = UpperTriangular(qr_fact.R[1:rank, 1:rank])
    return (IndependentQR{T}(Q, R), col_piv[1:rank])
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
    # absolute maxima of the columns (dims = 1) or rows (dims = 2), at least minval;
    # O(nnz + rows + columns) time for a SparseMatrixCSC
    # float first since abs(typemin(Int)) is negative
    absfloat(x) = abs(float(x))
    maxabsmin(v::Diagonal, ::Int, ::Int) = max.(absfloat.(v.diag), minval)
    function maxabsmin(v::AbstractMatrix, dims::Int, len::Int)
        # keep any wider entry type until the square root
        R = promote_type(T, eltype(v))
        r = fill!(Matrix{R}(undef, dims == 1 ? (1, len) : (len, 1)), minval)
        return vec(maximum!(absfloat, r, v; init = false))
    end
    A_cols = maxabsmin(A, 1, model.n)
    A_rows = maxabsmin(A, 2, model.p)
    G_cols = maxabsmin(G, 1, model.n)
    G_rows = maxabsmin(G, 2, model.q)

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

# remove dependent equalities, or set the status if some of them are inconsistent
function preprocess_equalities(solver::Solver{T}) where {T <: Real}
    model = solver.model
    (; c, A, b, G) = model

    # both checks are for the full model
    solver.time_initx = @elapsed x_idxs =
        independent_equalities(solver, (A, G), c, "dual", DualInconsistent)
    solver.status == SolveCalled || return
    solver.time_inity = @elapsed y_idxs =
        independent_equalities(solver, (A',), b, "primal", PrimalInconsistent)
    solver.status == SolveCalled || return

    if length(y_idxs) < model.p
        (model.A, model.b, model.p) = (A[y_idxs, :], b[y_idxs], length(y_idxs))
        solver.y_keep_idxs = y_idxs
    end
    if length(x_idxs) < model.n
        (model.A, model.G) = (model.A[:, x_idxs], G[:, x_idxs])
        (model.c, model.n) = (c[x_idxs], length(x_idxs))
        solver.x_keep_idxs = x_idxs
    end
    return
end

# indices of independent equalities M' v = rhs, where M = vcat(Ms...), if they imply the others
# up to `tol_inconsistent`; if not, set the status to `inconsistent_status`
function independent_equalities(
    solver::Solver{T},
    Ms::Tuple,
    rhs::Vector{T},
    kind::String,
    inconsistent_status::Status,
) where {T <: Real}
    has_independent_columns(Ms...) && return eachindex(rhs)
    M = vcat(Ms...)
    fact = pivoted_qr(M, solver.init_tol_qr)
    (num, rank) = (length(rhs), get_rank_est(fact, solver.init_tol_qr))
    rank == num && return eachindex(rhs)
    (fact, indep_idxs) = independent_qr(fact, rank)

    # the smallest solution v = Q [R' \ rhs; 0] of the independent equalities
    v = zeros(T, size(M, 1))
    v[1:rank] = ldiv!(fact.R', rhs[indep_idxs])
    lmul!(fact.Q, v)
    # largest residual of the other equalities, each relative to the magnitude of its own
    # right-hand side if that exceeds 1
    residual = M' * v - rhs
    dep_idxs = setdiff(eachindex(rhs), indep_idxs)
    residual_max = maximum(abs(residual[j]) / max(one(T), abs(rhs[j])) for j in dep_idxs)
    if residual_max > solver.tol_inconsistent
        solver.verbose && println(
            "some $kind equality constraints are inconsistent " *
            "(relative residual $residual_max, tolerance $(solver.tol_inconsistent))",
        )
        solver.status = inconsistent_status
    elseif solver.verbose
        println("$(num - rank) of $num $kind equality constraints are dependent")
    end
    return indep_idxs
end

# Whether the columns of M = vcat(Ms...) are clearly independent. Let D be the diagonal of M'M.
# Then M'M - δD is positive definite if and only if the singular values of M D^(-1/2), whose columns
# have length 1, are above √δ. Here δ is larger than the usual rounding errors. The Cholesky
# factorization is much faster than a pivoted QR factorization of M, which is needed only if some
# columns are nearly dependent.
function has_independent_columns(Ms::AbstractMatrix{T}...) where {T <: Real}
    (m, n) = (sum(size(M, 1) for M in Ms), size(first(Ms), 2))
    iszero(n) && return true
    m < n && return false
    MtM = Models.compact_matrix(T, sum(M' * M for M in Ms))
    scale = 1 - (m + n) * eps(T)
    for j in 1:n
        MtM[j, j] *= scale
    end
    if issparse(MtM) && !(USE_GPL_LIBS && T <: Float64)
        MtM = Matrix(MtM)
    end
    return issuccess(cholesky(Symmetric(MtM); check = false))
end

# linear operators are not preprocessed
has_independent_columns(Ms...) = true

# pivoted QR factorization, sparse if M is sparse and there is one for its type
function pivoted_qr(M::AbstractMatrix{T}, tol::T) where {T <: Real}
    is_sparse = issparse(M) && USE_GPL_LIBS && T <: Float64
    return is_sparse ? qr(sparse(M); tol) : qr(convert(Matrix{T}, M), ColumnNorm())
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

    if tau <= 0 || any(isnan, point.vec)
        result.vec .= NaN
        return
    end

    # a solution is normalized by tau, but a certificate is not
    is_solution = !in(solver.status, infeas_statuses)
    solver.primal_obj = (is_solution ? measures.primal_obj : measures.primal_obj_t)
    solver.dual_obj = (is_solution ? measures.dual_obj : measures.dual_obj_t)
    scale = (is_solution ? tau : one(T))
    @. result.s = point.s / scale
    @. result.z = point.z / scale

    # undo the preprocessing of x and y
    result.x .= 0
    result.y .= 0
    @views @. result.x[solver.x_keep_idxs] = point.x / scale
    @views @. result.y[solver.y_keep_idxs] = point.y / scale

    if solver.used_rescaling
        # unscale result
        result.s .*= solver.h_scale
        result.z ./= solver.h_scale
        result.y ./= solver.b_scale
        result.x ./= solver.c_scale
    end
    solver.has_result = true

    return
end
