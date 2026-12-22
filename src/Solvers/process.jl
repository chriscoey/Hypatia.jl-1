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

# from a pivoted QR factorization of M and its rank, also returning the column indices
function independent_qr(qr_fact::Factorization{T}, rank::Integer) where {T <: Real}
    (Q, col_piv) = get_Q_piv(qr_fact)
    R = UpperTriangular(qr_fact.R[1:rank, 1:rank])
    return (IndependentQR{T}(Q, R), col_piv[1:rank])
end

# least squares solution
function Base.:\(F::IndependentQR{T}, b::Vector{T}) where {T <: Real}
    Qb = lmul!(F.Q', copy(b))
    return ldiv!(F.R, Qb[axes(F.R, 1)])
end

# check whether the dependent equalities among lhs * x = rhs, those not in idxs, are consistent,
# given the residual for an x computed from the independent ones. If a residual is large
# relative to its entry of rhs, this can be due to rounding errors of larger terms. Then the
# combination of the equalities that has zero coefficients is compared to all of its terms:
# `combination(j)` gives its multiples of the equalities before any elimination, for which
# `original()` gives the residuals and the sums of the magnitudes of the terms
function is_consistent(
    solver::Solver{T},
    residual::Vector{T},
    rhs::Vector{T},
    max_residual::T,
    idxs::AbstractVector{Int},
    original::Function,
    combination::Function,
) where {T <: Real}
    tol = solver.tol_inconsistent
    is_large = [abs(r) > tol * max(one(T), abs(b)) for (r, b) in zip(residual, rhs)]
    any(is_large) || return true
    maximum(abs, residual[is_large]) > max_residual && return false
    (residual0, magnitudes) = original()
    return all(setdiff(findall(is_large), idxs)) do j
        v = combination(j)
        return abs(dot(v, residual0)) <= T(parse(Float64, get(ENV, "KFAC", "100"))) * eps(T) * dot(abs.(v), magnitudes)
    end
end

# residual rhs - Σₖ Mₖ xₖ, and the sums of the magnitudes of its terms
function residual_and_magnitudes(rhs::Vector{T}, Ms::Tuple, xs::Tuple) where {T <: Real}
    residual = copy(rhs)
    magnitudes = abs.(rhs)
    for (M, x) in zip(Ms, xs)
        mul!(residual, M, x, -1, true)
        mul!(magnitudes, abs.(M), abs.(x), true, true)
    end
    return (residual, magnitudes)
end

# v with v[j] = 1 and M * v near zero, where F is the factorization of M[:, idxs]
function dependency(F::IndependentQR{T}, idxs, Mj::AbstractVector, j::Int, n::Int) where {T}
    v = zeros(T, n)
    v[idxs] = -(F \ Vector{T}(Mj))
    v[j] = 1
    return v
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

# A0, G0, and c0 are the data before any elimination of the primal equalities
function handle_dual_eq(solver::Solver{T}, A0, G0, c0::Vector{T}) where {T <: Real}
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
    use_sparse_fact = (USE_GPL_LIBS && T <: Float64)
    AG = if iszero(model.p)
        # A is empty
        if issparse(G)
            G
        elseif G isa Diagonal && use_sparse_fact
            sparse(G)
        elseif G isa Matrix{T}
            copy(G)
        else
            Matrix(G)
        end
    else
        vcat(A, G)
    end
    AG_fact =
        solver.AG_fact = if issparse(AG)
            if !use_sparse_fact
                @warn(
                    "using dense factorization of [A; G] in preprocessing and " *
                    "initial point finding because sparse factorization for number " *
                    "type $T is not supported by SparseArrays (or GPL libs are absent)",
                    maxlog = 1
                )
                qr!(Matrix(AG), ColumnNorm())
            else
                qr(AG, tol = solver.init_tol_qr)
            end
        else
            qr!(AG, ColumnNorm())
        end
    AG_rank = get_rank_est(AG_fact, solver.init_tol_qr)

    if !solver.preprocess || (AG_rank == n)
        if AG_rank < n
            @warn(
                "some dual equalities appear to be dependent " *
                "(possibly inconsistent); try using preprocess = true"
            )
        end
        return
    end

    # preprocess
    (AG_fact, x_keep_idxs) = independent_qr(AG_fact, AG_rank)
    solver.AG_fact = AG_fact

    # yz_sub = Q * vcat((R' \ c_sub), zeros(p + q - AG_rank))
    p = model.p
    yz_sub = zeros(T, p + model.q)
    yz_sub1 = view(yz_sub, 1:AG_rank)
    @views copyto!(yz_sub1, model.c[x_keep_idxs])
    ldiv!(AG_fact.R', yz_sub1)
    lmul!(AG_fact.Q, yz_sub)

    @views (y_sub, z_sub) = (yz_sub[1:p], yz_sub[(p + 1):end])
    (residual, _) = residual_and_magnitudes(model.c, (A', G'), (y_sub, z_sub))
    function original()
        y0 = y_sub
        if !isnothing(solver.reduction)
            # y for the equalities before the elimination
            (; GQ1, cQ1) = solver.reduction
            y0 = zeros(T, size(A0, 1))
            y0[solver.y_keep_idxs] = solver.Ap_fact.R \ (cQ1 - GQ1' * z_sub)
        end
        return residual_and_magnitudes(c0, (A0', G0'), (y0, z_sub))
    end
    function combination(j)
        v = dependency(solver.AG_fact, x_keep_idxs, vcat(A[:, j], G[:, j]), j, n)
        isnothing(solver.reduction) && return v
        return lmul!(solver.Ap_fact.Q, vcat(zeros(T, length(c0) - n), v))
    end
    max_residual = solver.tol_feas * (1 + norm(c0, Inf))
    if !is_consistent(
        solver,
        residual,
        model.c,
        max_residual,
        x_keep_idxs,
        original,
        combination,
    )
        if solver.verbose
            println(
                "some dual equality constraints are inconsistent " *
                "(residual norm $(norm(residual, Inf)))",
            )
        end
        solver.status = DualInconsistent
        return
    end
    if solver.verbose
        println("$(n - AG_rank) of $n dual equality constraints are dependent")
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
    Ap_fact =
        solver.Ap_fact = if issparse(A)
            if !(USE_GPL_LIBS && T <: Float64)
                @warn(
                    "using dense factorization of A' in preprocessing and initial " *
                    "point finding because sparse factorization for number type $T " *
                    "is not supported by SparseArrays (or GPL libs are absent)",
                    maxlog = 1
                )
                qr!(Matrix(A'), ColumnNorm())
            else
                qr(sparse(A'), tol = solver.init_tol_qr)
            end
        else
            qr!(Matrix(A'), ColumnNorm())
        end
    Ap_rank = get_rank_est(Ap_fact, solver.init_tol_qr)

    if !solver.preprocess
        if Ap_rank < p
            @warn(
                "some primal equalities appear to be dependent " *
                "(possibly inconsistent); try using preprocess = true"
            )
        end
        return
    end

    # preprocess
    (Ap_fact, y_keep_idxs) = independent_qr(Ap_fact, Ap_rank)
    solver.Ap_fact = Ap_fact

    if Ap_rank < p
        # some dependent primal equalities, so check if they are consistent
        # x_sub = Q * vcat((R' \ b_sub), zeros(n - Ap_rank))
        x_sub = zeros(T, model.n)
        @views x_sub1 = x_sub[1:Ap_rank]
        @views copyto!(x_sub1, model.b[y_keep_idxs])
        ldiv!(Ap_fact.R', x_sub1)
        lmul!(Ap_fact.Q, x_sub)
        b = model.b
        (residual, magnitudes) = residual_and_magnitudes(b, (A,), (x_sub,))
        original() = (residual, magnitudes)
        combination(j) = dependency(solver.Ap_fact, y_keep_idxs, A[j, :], j, p)
        max_residual = solver.tol_feas * (1 + norm(b, Inf))
        if !is_consistent(
            solver,
            residual,
            b,
            max_residual,
            y_keep_idxs,
            original,
            combination,
        )
            if solver.verbose
                println(
                    "some primal equality constraints are inconsistent " *
                    "(residual norm $(norm(residual, Inf)))",
                )
            end
            solver.status = PrimalInconsistent
            return
        end
        if solver.verbose
            println("$(p - Ap_rank) of $p primal equality constraints " * "are dependent")
        end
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
