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

# least squares solution
function Base.:\(F::IndependentQR{T}, b::Vector{T}) where {T <: Real}
    Qb = lmul!(F.Q', copy(b))
    return ldiv!(F.R, Qb[axes(F.R, 1)])
end

#=
rescale the rows and columns of the conic data and the initial tau

The homogeneous embedding has the symmetric scaling problem
    [0 A' G' c; A 0 0 b; G 0 0 h; c' b' h' 0],
with one positive scale for each column, equality, cone (or inequality) and for tau. They are
chosen so that the nonzeros in each row of the scaled matrix have root mean square 1. The
squares of the scales minimize a convex function, sum over nonzeros of e^t - t where t is the
logarithm of the square of the scaled entry, so the scaled matrix always exists and is unique.
Hence it does not depend on the units of the columns, equalities, cones, objective or
right-hand side.
=#
const MAX_SCALE_SWEEPS = 100

# separate method so that A and G have concrete types
function rescale_data(solver::Solver{T}, A, G) where {T <: Real}
    model = solver.model
    (c, b, h) = (model.c, model.b, model.h)
    q = model.q

    # the rows of G in the same group share a scale
    group = collect(1:q)
    num_groups = 0
    for (idxs, cone) in zip(model.cone_idxs, model.cones)
        if cone isa Cones.Nonnegative
            group[idxs] = num_groups .+ (1:length(idxs))
            num_groups += length(idxs)
        else
            num_groups += 1
            group[idxs] .= num_groups
        end
    end

    # numbers of nonzeros and sums of squares, which can overflow in a type narrower than Float64
    S = promote_type(T, Float64)
    add_groups = sparse(group, 1:q, ones(S, q), num_groups, q)
    squares(v) = abs2.(convert(AbstractArray{S}, v))
    (A2, G2) = (squares(A), add_groups * squares(G))
    (c2, b2, h2) = (squares(c), squares(b), add_groups * squares(h))
    (A_row_num, A_col_num) = count_nonzeros(A)
    (G_row_num, G_col_num) = count_nonzeros(G)
    num_AG = sum(A_col_num) + sum(G_col_num)
    (num_c, num_bh) = (count(!iszero, c), count(!iszero, b) + count(!iszero, h))
    x_num = A_col_num + G_col_num + (!iszero).(c)
    y_num = A_row_num + (!iszero).(b)
    z_num = add_groups * (G_row_num + (!iszero).(h))

    # squares of the scales
    (x, y, z) = (one.(c2), one.(b2), one.(h2))
    t = one(S)
    (x_sum, y_sum, z_sum) = (zero(x), zero(y), zero(z))
    AG2yz = A2' * y + G2' * z
    for sweep in 1:MAX_SCALE_SWEEPS
        # overall sizes of [A; G], c and [b; h]
        r_AG = iszero(num_AG) ? one(S) : num_AG / dot(x, AG2yz)
        (x_factor, yz_factor) = (sqrt(r_AG), sqrt(r_AG))
        r_c = num_c / (t * dot(c2, x))
        r_bh = num_bh / (t * (dot(b2, y) + dot(h2, z)))
        if num_c > 0 && num_bh > 0
            x_factor *= sqrt(r_c / r_bh)
            yz_factor *= sqrt(r_bh / r_c)
            t *= sqrt(r_c * r_bh / r_AG)
        elseif num_c + num_bh > 0
            t *= (num_c > 0 ? r_c : r_bh) / sqrt(r_AG)
        end
        x .*= x_factor
        y .*= yz_factor
        z .*= yz_factor

        # columns, then rows
        @. x_sum = yz_factor * AG2yz + c2 * t
        change = balance!(x, x_num, x_sum)
        mul!(y_sum, A2, x)
        mul!(z_sum, G2, x)
        change = max(change, balance!(y, y_num, @. y_sum += b2 * t))
        change = max(change, balance!(z, z_num, @. z_sum += h2 * t))
        change < 0.1 && break
        mul!(AG2yz, A2', y)
        mul!(AG2yz, G2', z, true, true)
    end

    (c_scale, b_scale, h_scale) = map(v -> T.(inv.(sqrt.(v))), (x, y, z[group]))
    (solver.c_scale, solver.b_scale, solver.h_scale) = (c_scale, b_scale, h_scale)
    solver.tau_scale = T(sqrt(t))
    rescale_vectors!(solver)
    model.A = ldiv!(Diagonal(b_scale), A / Diagonal(c_scale))
    model.G = ldiv!(Diagonal(h_scale), G / Diagonal(c_scale))
    return true
end

# numbers of nonzeros in the rows and in the columns
function count_nonzeros(M::AbstractMatrix)
    return (vec(sum(!iszero, M, dims = 2)), vec(sum(!iszero, M, dims = 1)))
end

# set the square of each scale so that the nonzeros in its row have mean square 1, where row_sum is
# the sum of their squares without this scale. Return the largest change of a logarithm
function balance!(scale2::Vector{T}, row_num, row_sum::Vector{T}) where {T <: Real}
    change = zero(T)
    for (i, num) in enumerate(row_num)
        num > 0 || continue
        new_scale2 = num / row_sum[i]
        change = max(change, abs(log(new_scale2 / scale2[i])))
        scale2[i] = new_scale2
    end
    return change
end

# replace c, b and h by scaled copies
function rescale_vectors!(solver::Solver)
    (; model, tau_scale) = solver
    model.c = @. model.c / solver.c_scale * tau_scale
    model.b = @. model.b / solver.b_scale * tau_scale
    model.h = @. model.h / solver.h_scale * tau_scale
    return
end

function rescale_data(solver::Solver{T}) where {T <: Real}
    solver.rescale || return false
    (A, G) = (solver.model.A, solver.model.G)
    if !isa(A, AbstractMatrix) || !isa(G, AbstractMatrix)
        return false
    end
    return rescale_data(solver, A, G)
end

# remove dependent equalities, or find a certificate that some are inconsistent
function preprocess_equalities(solver::Solver{T}) where {T <: Real}
    model = solver.model
    (; c, A, b, G) = model

    # both checks are for the full model
    solver.time_initx = @elapsed begin
        (x_idxs, x) = independent_equalities(solver, (A, G), c)
        isnothing(x) || return check_inconsistent(solver; x)
    end
    solver.time_inity = @elapsed begin
        (y_idxs, y) = independent_equalities(solver, (A',), b)
        isnothing(y) || return check_inconsistent(solver; y)
    end

    if length(y_idxs) < model.p
        solver.verbose && println(
            "$(model.p - length(y_idxs)) of $(model.p) primal equality constraints are dependent",
        )
        (model.A, model.b, model.p) = (A[y_idxs, :], b[y_idxs], length(y_idxs))
        solver.y_keep_idxs = y_idxs
    end
    if length(x_idxs) < model.n
        solver.verbose && println(
            "$(model.n - length(x_idxs)) of $(model.n) dual equality constraints are dependent",
        )
        (model.A, model.G) = (model.A[:, x_idxs], G[:, x_idxs])
        (model.c, model.n) = (c[x_idxs], length(x_idxs))
        solver.x_keep_idxs = x_idxs
    end
    return
end

# Indices of independent equalities M' v = rhs, where M = vcat(Ms...), and nothing if they imply
# the others up to `tol_feas`, as for an optimal solution. If not, instead of nothing a vector w with
# rhs' w < 0 and M w = 0 up to rounding errors, to prove that the equalities are inconsistent
function independent_equalities(
    solver::Solver{T},
    Ms::Tuple,
    rhs::Vector{T},
) where {T <: Real}
    has_independent_columns(Ms...) && return (eachindex(rhs), nothing)
    M = vcat(Ms...)
    fact = pivoted_qr(M, solver.init_tol_qr)
    rank = get_rank_est(fact, solver.init_tol_qr)
    rank == length(rhs) && return (eachindex(rhs), nothing)
    (fact, indep_idxs) = independent_qr(fact, rank)

    # the smallest solution v = Q [R' \ rhs; 0] of the independent equalities
    v = zeros(T, size(M, 1))
    v[1:rank] = ldiv!(fact.R', rhs[indep_idxs])
    lmul!(fact.Q, v)
    residual = M' * v - rhs
    residual[indep_idxs] .= 0
    max_residual = norm(residual, Inf)
    max_residual <= solver.tol_feas * (1 + norm(rhs, Inf)) && return (indep_idxs, nothing)

    # subtract the combination of the independent columns of M that is equal to M w, which gives
    # rhs' w = -‖residual‖² / max_residual
    w = residual / max_residual
    w[indep_idxs] = -(fact \ (M * w))
    return (indep_idxs, w)
end

# set the status given x or y from independent_equalities. If it is not a certificate, the equalities
# depend on each other too closely to decide whether they are consistent
function check_inconsistent(solver::Solver; x = nothing, y = nothing)
    point = new_point(solver)
    isnothing(x) || copyto!(point.x, x)
    isnothing(y) || copyto!(point.y, y)
    calc_mu(solver)
    calc_measures(solver, feas_scales(solver))
    status = convergence_status(solver)
    kind = (isnothing(x) ? "primal" : "dual")
    if isnothing(status)
        solver.status = NumericalFailure
        solver.verbose && println("some $kind equality constraints are nearly dependent")
    else
        solver.status = (isnothing(x) ? PrimalInconsistent : DualInconsistent)
        solver.verbose && println("some $kind equality constraints are inconsistent")
    end
    return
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

    is_solution = !in(solver.status, certificate_statuses)
    if any(isnan, point.vec) || (is_solution && tau <= 0)
        result.vec .= NaN
        return
    end

    # a solution is normalized by tau, but a certificate is not
    solver.primal_obj =
        (is_solution ? measures.primal_obj : measures.primal_obj_t / solver.tau_scale)
    solver.dual_obj =
        (is_solution ? measures.dual_obj : measures.dual_obj_t / solver.tau_scale)
    scale = (is_solution ? tau * solver.tau_scale : one(T))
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
