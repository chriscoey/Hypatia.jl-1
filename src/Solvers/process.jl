#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
preprocessing of the equalities, and postprocessing of the final point
=#

# remove dependent equalities A x = b, or set the status if some of them are inconsistent.
# Equalities given by a linear operator are not checked, here and for the dual
function preprocess_primal(solver::Solver{T}) where {T <: Real}
    model = solver.model
    model.A isa AbstractMatrix || return
    Ms = (model.A',)
    (idxs, solver.A_fact) =
        independent_equalities(solver, Ms, model.b, "primal", PrimalInconsistent)
    if length(idxs) < model.p
        (model.A, model.b, model.p) = (model.A[idxs, :], model.b[idxs], length(idxs))
        solver.y_keep_idxs = solver.y_keep_idxs[idxs]
        solver.A_fact = independent_cholesky((model.A',), solver.init_tol_qr)
    end
    return
end

# the same for the dual equalities A' y + G' z = -c
function preprocess_dual(solver::Solver{T}) where {T <: Real}
    model = solver.model
    (model.A isa AbstractMatrix && model.G isa AbstractMatrix) || return
    Ms = nonempty_A_G(model)
    (idxs, solver.AG_fact) =
        independent_equalities(solver, Ms, model.c, "dual", DualInconsistent)
    if length(idxs) < model.n
        (model.A, model.G) = (model.A[:, idxs], model.G[:, idxs])
        (model.c, model.n) = (model.c[idxs], length(idxs))
        solver.x_keep_idxs = idxs
        # without columns that are dependent up to the tolerance, rows of A can become dependent too
        preprocess_primal(solver)
        solver.AG_fact = independent_cholesky(nonempty_A_G(model), solver.init_tol_qr)
    end
    return
end

nonempty_A_G(model::Models.Model) = (iszero(model.p) ? (model.G,) : (model.A, model.G))

# indices of independent equalities M' v = rhs, where M = vcat(Ms...), of which the others are linear
# combinations, and the factorization if `independent_cholesky` shows that all are independent. If the
# combinations do not give the right-hand sides, set the status to `inconsistent_status`
function independent_equalities(
    solver::Solver{T},
    Ms::Tuple,
    rhs::Vector{T},
    kind::String,
    inconsistent_status::Status,
) where {T <: Real}
    num = length(rhs)
    tol = solver.init_tol_qr
    fact = independent_cholesky(Ms, tol)
    isnothing(fact) || return (1:num, fact)

    M = qr_matrix(vcat(Ms...))
    (col_piv, rank) = pivoted_columns(M, tol)
    rank == num && return (1:num, nothing)
    (idxs, dep_idxs) = (col_piv[1:rank], col_piv[(rank + 1):end])

    v = copy(M[:, idxs]') \ rhs[idxs] # solution of the independent equalities
    residuals = M[:, dep_idxs]' * v - rhs[dep_idxs]
    # each relative to the magnitude of its own right-hand side if that exceeds 1
    residual_max = maximum(abs.(residuals) ./ max.(one(T), abs.(rhs[dep_idxs])))
    if residual_max > solver.tol_inconsistent
        solver.verbose && println(
            "some $kind equality constraints are inconsistent " *
            "(relative residual $residual_max, tolerance $(solver.tol_inconsistent))",
        )
        solver.status = inconsistent_status
    elseif solver.verbose
        println("$(num - rank) of $num $kind equality constraints are dependent")
    end
    sort!(idxs)
    return (idxs, nothing)
end

# Cholesky factorization of M'M for M = vcat(Ms...) if a slightly smaller matrix shows that the
# columns of M are independent, otherwise nothing. This is much faster than a pivoted QR
# factorization, which is needed only to decide the other cases. For M with m rows and k columns, and
# D the diagonal of M'M, rounding changes M'M and its factorization by at most δD with
# δ = k (m + k) ε (see Rump, Verification of positive definiteness, 2006). So if the factorization of
# M'M - δD - tol² I succeeds, all singular values of M are above tol, hence also the absolute values
# of the diagonal of R in a QR factorization, which would give the same answer
function independent_cholesky(Ms::Tuple, tol::T) where {T <: Real}
    # a product of sparse matrices takes less work than one of dense matrices only if they have few
    # nonzeros, however they are stored
    MtM = sum(Ms) do M
        M isa Matrix && 10 * count(!iszero, M) > length(M) && return M' * M
        Mt = dropzeros!(convert(SparseMatrixCSC{T, Int}, copy(sparse(M)')))
        10 * nnz(Mt) > length(Mt) && (Mt = Matrix(Mt))
        return Mt * Mt'
    end
    if issparse(MtM) && !(USE_GPL_LIBS && T <: Float64)
        MtM = Matrix(MtM)
    end
    k = size(MtM, 1)
    delta = k * (sum(M -> size(M, 1), Ms) + k) * eps(T)
    smaller = MtM - Diagonal(delta * diag(MtM) .+ abs2(tol))
    issuccess(cholesky(Hermitian(smaller); check = false)) || return nothing
    return cholesky(Hermitian(MtM))
end

# least squares solution of Mₖ x = rₖ for all k from a Cholesky factorization of Σₖ Mₖ' Mₖ, or by an
# iterative method if there is no factorization
function least_squares(fact::Factorization{T}, Ms::Tuple, rs::Tuple) where {T <: Real}
    rhs = zeros(T, size(fact, 1))
    for (M, r) in zip(Ms, rs)
        mul!(rhs, M', r, true, true)
    end
    return fact \ rhs
end
function least_squares(::Nothing, Ms::Tuple, rs::Tuple)
    return IterativeSolvers.lsqr(reduce(vcat, LinearMaps.LinearMap.(Ms)), reduce(vcat, rs))
end

# add to x the solution of A v = r with the least norm, from a Cholesky factorization of A A' or by an
# iterative method
function add_least_norm!(x::AbstractVector, fact::Factorization, A, r::Vector)
    return mul!(x, A', fact \ r, true, true)
end
function add_least_norm!(x::AbstractVector, ::Nothing, A, r::Vector)
    return x .+= IterativeSolvers.lsqr(LinearMaps.LinearMap(A), r)
end

# M in a type with a pivoted QR factorization, which for sparse matrices is only Float64
function qr_matrix(M::AbstractMatrix{T}) where {T <: Real}
    can_use_sparse = (issparse(M) && USE_GPL_LIBS && T <: Float64)
    return convert(can_use_sparse ? SparseMatrixCSC{T, Int} : Matrix{T}, M)
end

# permutation of the columns of M with the independent columns first, and the rank, from a pivoted QR
# factorization, which is usually rank-revealing but may be unreliable, see
# http://www.math.sjsu.edu/~foster/rankrevealingcode.html
# TODO use rank(fact) when available for both dense and sparse
function pivoted_columns(M::SparseMatrixCSC{T, Int}, tol::T) where {T <: Real}
    fact = qr(M; tol)
    return (fact.pcol, rank(fact))
end
function pivoted_columns(M::Matrix{T}, tol::T) where {T <: Real}
    fact = qr(M, ColumnNorm())
    # LAPACK does not set the permutation if M has no rows
    col_piv = (iszero(size(M, 1)) ? axes(M, 2) : fact.p)
    return (col_piv, count(>(tol) ∘ abs, diag(fact.R)))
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

    # undo the removal of dependent equalities and the scaling
    result.x .= 0
    result.y .= 0
    result.x[solver.x_keep_idxs] = point.x / scale
    result.y[solver.y_keep_idxs] = point.y / scale
    isnothing(solver.scaling) || unscale!(result, solver.scaling)
    solver.has_result = true

    return
end
