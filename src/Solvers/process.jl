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

# QR factorization of the independent columns of a matrix M, with M[:, idxs[col_perm]] = Q [R; 0],
# where idxs are their indices in increasing order
struct IndependentQR{T <: Real} <: Factorization{T}
    Q::LinearAlgebra.AbstractQ{T}
    R::UpperTriangular{T, <:AbstractMatrix{T}}
    col_perm::Vector{Int}
end

# from a pivoted QR factorization of M and its rank, also returning idxs
function independent_qr(qr_fact::Factorization{T}, rank::Integer) where {T <: Real}
    (Q, col_piv) = get_Q_piv(qr_fact)
    idxs = sort(col_piv[1:rank])
    col_perm = [searchsortedfirst(idxs, j) for j in col_piv[1:rank]]
    R = UpperTriangular(qr_fact.R[1:rank, 1:rank])
    return (IndependentQR{T}(Q, R, col_perm), idxs)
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

# largest residual of the equalities Σₖ Mₖ xₖ = rhs, each relative to the magnitude of its
# own right-hand side if that exceeds 1, for checking the consistency of the equalities. Those
# in indep_idxs are independent, so they are always consistent and not included
function max_rel_residual(
    Ms::Tuple,
    xs::Tuple,
    rhs::Vector{T},
    indep_idxs::AbstractVector{<:Integer},
) where {T <: Real}
    lhs = zero(rhs)
    for (M, x) in zip(Ms, xs)
        mul!(lhs, M, x, true, true)
    end
    dep_idxs = setdiff(eachindex(rhs), indep_idxs)
    return maximum(abs(lhs[j] - rhs[j]) / max(one(T), abs(rhs[j])) for j in dep_idxs)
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

function handle_dual_eq(solver::Solver{T}) where {T <: Real}
    model = solver.model
    n = model.n
    solver.x_keep_idxs = 1:n
    iszero(n) && return

    A = model.A
    G = model.G
    if solver.init_use_indirect || !isa(A, AbstractMatrix) || !isa(G, AbstractMatrix)
        return
    end

    # direct method
    AG = (iszero(model.p) ? copy(G) : vcat(A, G))
    AG_fact = solver.AG_fact = pivoted_qr!(AG, solver.init_tol_qr)
    AG_rank = get_rank_est(AG_fact, solver.init_tol_qr)

    if !solver.preprocess && AG_rank < n
        @warn(
            "some dual equalities appear to be dependent " *
            "(possibly inconsistent); try using preprocess = true"
        )
        return
    end

    (AG_fact, x_keep_idxs) = independent_qr(AG_fact, AG_rank)
    solver.AG_fact = AG_fact
    AG_rank == n && return

    # preprocess
    yz_sub = least_norm(AG_fact, model.c[x_keep_idxs])
    @views (y_sub, z_sub) = (yz_sub[1:(model.p)], yz_sub[(model.p + 1):end])
    residual_max = max_rel_residual((A', G'), (y_sub, z_sub), model.c, x_keep_idxs)
    if residual_max > solver.tol_inconsistent
        if solver.verbose
            println(
                "some dual equality constraints are inconsistent " *
                "(relative residual $residual_max, tolerance $(solver.tol_inconsistent))",
            )
        end
        solver.status = DualInconsistent
        return
    end
    if solver.verbose
        println("$(n - AG_rank) of $n dual equality constraints are dependent")
    end

    # modify model to remove some primal variables x
    model.A = A[:, x_keep_idxs]
    model.G = G[:, x_keep_idxs]
    model.n = AG_rank
    solver.x_keep_idxs = x_keep_idxs
    return
end

# update data for c from dual equality preprocessing
# and return initial x as least squares solution to Ax = b, Gx = h - s
function update_dual_eq(solver::Solver{T}, init_s::Vector{T}) where {T <: Real}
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
    p = model.p
    solver.y_keep_idxs = 1:p
    (iszero(p) || solver.init_use_indirect) && return

    # factorize A'
    A = model.A
    Ap_fact = solver.Ap_fact = pivoted_qr!(A', solver.init_tol_qr)
    Ap_rank = get_rank_est(Ap_fact, solver.init_tol_qr)

    if !solver.preprocess && Ap_rank < p
        @warn(
            "some primal equalities appear to be dependent " *
            "(possibly inconsistent); try using preprocess = true"
        )
        return
    end

    (Ap_fact, y_keep_idxs) = independent_qr(Ap_fact, Ap_rank)
    solver.Ap_fact = Ap_fact
    Ap_rank == p && return

    # preprocess, and check if the dependent primal equalities are consistent
    x_sub = least_norm(Ap_fact, model.b[y_keep_idxs])
    residual_max = max_rel_residual((A,), (x_sub,), model.b, y_keep_idxs)
    if residual_max > solver.tol_inconsistent
        if solver.verbose
            println(
                "some primal equality constraints are inconsistent " *
                "(relative residual $residual_max, tolerance $(solver.tol_inconsistent))",
            )
        end
        solver.status = PrimalInconsistent
        return
    end
    if solver.verbose
        println("$(p - Ap_rank) of $p primal equality constraints are dependent")
    end

    # modify model to remove some dual variables y
    model.A = A[y_keep_idxs, :]
    model.p = Ap_rank
    solver.y_keep_idxs = y_keep_idxs
    solver.AG_fact = nothing # it has the rows of A that are removed
    return
end

# update data for b from primal equality preprocessing
# and return initial y as least squares solution to A'y = -c - G'z
function update_primal_eq(solver::Solver{T}, init_z::Vector{T}) where {T <: Real}
    model = solver.model
    model.b = model.b[solver.y_keep_idxs]
    function least_squares(rhs)
        isempty(model.b) && return zeros(T, 0)
        # use indirect method TODO pick lsqr or lsmr
        solver.init_use_indirect && return IterativeSolvers.lsqr(model.A', rhs)
        return solver.Ap_fact \ rhs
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
    is_claim && !all(isfinite, vcat(primal_obj, dual_obj, result.vec)) && return

    (solver.primal_obj, solver.dual_obj) = (primal_obj, dual_obj)
    solver.has_result = true

    return
end
