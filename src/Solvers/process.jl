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

# G Q, where a very inefficient method is used for sparse G and sparse QR
# see https://github.com/JuliaLang/julia/issues/31124#issuecomment-501540818
mul_G_Q(G, Q) = G * Q
mul_G_Q(G::AbstractMatrix, Q::RowPermutedQ) = G[:, Q.prow] * Q.Q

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

# least squares solution
function Base.:\(F::IndependentQR{T}, b::Vector{T}) where {T <: Real}
    Qb = lmul!(F.Q', copy(b))
    return ldiv!(F.R, Qb[axes(F.R, 1)])
end

# pivoted QR factorization and rank of M, whose columns are the primal or dual equalities. A
# dense M is overwritten
function factorize_eq(solver::Solver{T}, M::AbstractMatrix, name::String) where {T <: Real}
    qr_fact = if !issparse(M)
        qr!(M, ColumnNorm())
    elseif USE_GPL_LIBS && T <: Float64
        qr(M, tol = solver.init_tol_qr)
    else
        @warn(
            "using dense factorizations of the equalities in preprocessing and initial " *
            "point finding because sparse factorization for number type $T is not " *
            "supported by SparseArrays (or GPL libs are absent)",
            maxlog = 1
        )
        qr!(Matrix(M), ColumnNorm())
    end
    rank = get_rank_est(qr_fact, solver.init_tol_qr)
    if !solver.preprocess && rank < size(M, 2)
        @warn(
            "some $name equalities appear to be dependent " *
            "(possibly inconsistent); try using preprocess = true"
        )
    end
    return (qr_fact, rank)
end

# from the pivoted QR factorization and rank of M = [M₁; M₂; ...], for the equalities
# M₁' x₁ + M₂' x₂ + ... = rhs, get the QR factorization and the indices of independent
# equalities, and whether the others are consistent with them
function independent_eq(
    solver::Solver{T},
    qr_fact::Factorization{T},
    rank::Integer,
    M_adjs::Tuple,
    rhs::Vector{T},
    name::String,
) where {T <: Real}
    (Q, col_piv) = get_Q_piv(qr_fact)
    fact = IndependentQR{T}(Q, UpperTriangular(qr_fact.R[1:rank, 1:rank]))
    keep_idxs = col_piv[1:rank]
    # LAPACK does not set the column permutation of a matrix without rows
    dep_idxs = setdiff(eachindex(rhs), keep_idxs)
    isempty(dep_idxs) && return (fact, keep_idxs, true)

    # solution x = Q [R' \ rhs[keep_idxs]; 0] of the independent equalities
    x = zeros(T, size(Q, 1))
    x_sub = view(x, 1:rank)
    ldiv!(fact.R', copyto!(x_sub, rhs[keep_idxs]))
    lmul!(Q, x)
    lhs = zero(rhs)
    offset = 0
    for M_adj in M_adjs
        @views mul!(lhs, M_adj, x[offset .+ axes(M_adj, 2)], true, true)
        offset += size(M_adj, 2)
    end

    # each residual is relative to the magnitude of its own right-hand side if that exceeds 1
    residual = maximum(abs(lhs[j] - rhs[j]) / max(one(T), abs(rhs[j])) for j in dep_idxs)
    if residual > solver.tol_inconsistent
        solver.verbose && println(
            "some $name equality constraints are inconsistent " *
            "(relative residual $residual, tolerance $(solver.tol_inconsistent))",
        )
        return (fact, keep_idxs, false)
    end
    solver.verbose && println(
        "$(length(dep_idxs)) of $(length(rhs)) $name equality constraints are dependent",
    )
    return (fact, keep_idxs, true)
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
    AG = if iszero(model.p)
        # A is empty
        if issparse(G)
            G
        elseif G isa Diagonal && USE_GPL_LIBS && T <: Float64
            sparse(G)
        elseif G isa Matrix{T}
            copy(G)
        else
            Matrix(G)
        end
    else
        vcat(A, G)
    end
    (AG_fact, AG_rank) = factorize_eq(solver, AG, "dual")
    solver.AG_fact = AG_fact
    (!solver.preprocess || AG_rank == n) && return

    # preprocess
    (solver.AG_fact, x_keep_idxs, is_consistent) =
        independent_eq(solver, AG_fact, AG_rank, (A', G'), model.c, "dual")
    if !is_consistent
        solver.status = DualInconsistent
        return
    end

    # modify model to remove/reorder some primal variables x
    model.A = A[:, x_keep_idxs]
    model.G = G[:, x_keep_idxs]
    model.n = AG_rank
    solver.x_keep_idxs = x_keep_idxs
    return
end

# update data for b, c, h from dual equality preprocessing/reduction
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
    (Ap_fact, Ap_rank) =
        factorize_eq(solver, issparse(A) ? sparse(A') : Matrix(A'), "primal")
    solver.Ap_fact = Ap_fact
    solver.preprocess || return

    # preprocess
    (Ap_fact, y_keep_idxs, is_consistent) =
        independent_eq(solver, Ap_fact, Ap_rank, (A,), model.b, "primal")
    solver.Ap_fact = Ap_fact
    if !is_consistent
        solver.status = PrimalInconsistent
        return
    end
    solver.y_keep_idxs = y_keep_idxs

    if !solver.config.reduce
        # not reducing
        # modify model to remove/reorder some dual variables y
        model.A = A[y_keep_idxs, :]
        model.p = Ap_rank
        return
    end

    # reduce
    model.n -= Ap_rank

    # [GQ1 GQ2] = G0 * Q
    GQ = mul_G_Q(convert(Matrix{T}, model.G), Ap_fact.Q)
    solver.reduction = Reduction{T}(GQ[:, 1:Ap_rank], zeros(T, Ap_rank), zeros(T, Ap_rank))
    # G = GQ2
    model.G = GQ[:, (Ap_rank + 1):end]

    # A is empty; b is needed until `update_primal_eq` empties it
    model.p = 0
    model.A = zeros(T, 0, model.n)
    return
end

# update data for b, c, h from primal equality preprocessing/reduction
# and return initial y as least squares solution to A'y = -c - G'z
function update_primal_eq(solver::Solver{T}, init_z::Vector{T}) where {T <: Real}
    model = solver.model
    isempty(model.b) && return zeros(T, 0) # model.p may already be zero

    if isnothing(solver.reduction)
        # not reducing
        model.b = model.b[solver.y_keep_idxs]

        rhs_y = mul!(copy(model.c), model.G', init_z, -1, -1)
        if solver.init_use_indirect
            # use indirect method TODO pick lsqr or lsmr
            return IterativeSolvers.lsqr(model.A', rhs_y)
        end
        return solver.Ap_fact \ rhs_y
    end

    # reduce
    # [cQ1 cQ2] = c0' * Q
    # c = cQ2
    (; GQ1, cQ1, Rpib0) = solver.reduction
    Ap_rank = length(Rpib0)
    cQ = lmul!(solver.Ap_fact.Q', copy(model.c))
    @views copyto!(cQ1, cQ[1:Ap_rank])
    model.c = cQ[(Ap_rank + 1):end]

    @views copyto!(Rpib0, model.b[solver.y_keep_idxs])
    ldiv!(solver.Ap_fact.R', Rpib0)
    # offset = offset0 + cQ1 * (R' \ b0)
    model.obj_offset += dot(cQ1, Rpib0)

    model.b = zeros(T, 0)

    # h = h0 - GQ1 * (R' \ b0)
    model.h = mul!(copy(model.h), GQ1, Rpib0, -1, true)

    return zeros(T, 0)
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
    point = solver.point
    result = solver.result
    tau = point.tau[]
    if tau <= 0 || any(isnan, point.vec)
        result.vec .= NaN
        return
    end

    # a solution is normalized by tau, but a certificate is not
    is_solution = !in(solver.status, infeas_statuses)
    scale = (is_solution ? tau : one(T))
    @. result.s = point.s / scale
    @. result.z = point.z / scale

    # undo the preprocessing of x and y
    result.x .= 0
    result.y .= 0
    if isnothing(solver.reduction)
        @views @. result.x[solver.x_keep_idxs] = point.x / scale
        @views @. result.y[solver.y_keep_idxs] = point.y / scale
    else
        unreduce!(result, solver, scale, is_solution)
    end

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

# recover x and y from the variables of the reduced model and z in result
function unreduce!(result::Point, solver::Solver, scale::Real, is_solution::Bool)
    (; GQ1, cQ1, Rpib0) = solver.reduction

    # x = Q * [(R' \ b0), x]
    Ap_rank = length(Rpib0)
    is_solution && @views copyto!(result.x[1:Ap_rank], Rpib0)
    @views @. result.x[(Ap_rank + 1):end][solver.x_keep_idxs] = solver.point.x / scale
    lmul!(solver.Ap_fact.Q, result.x)

    # y = R \ (-cQ1' - GQ1' * z)
    y = GQ1' * result.z
    is_solution && (y .+= cQ1)
    ldiv!(solver.Ap_fact.R, y)
    @views @. result.y[solver.y_keep_idxs] = -y
    return
end
