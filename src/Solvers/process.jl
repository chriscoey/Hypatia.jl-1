#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
preprocessing and elimination of the equalities, and postprocessing of the final point
=#

# remove dependent equalities A x = b, or set the status if some of them are inconsistent.
# Equalities given by a linear operator are not checked, here and for the dual
function preprocess_primal(solver::Solver{T}) where {T <: Real}
    model = solver.model
    model.A isa AbstractMatrix || return
    Ms = (hcat(model.A'),) # a matrix even if A is the adjoint of a vector
    (idxs, solver.A_fact) =
        independent_equalities(solver, Ms, model.b, "primal", PrimalInconsistent)
    if idxs != 1:model.p
        (model.A, model.b, model.p) = (model.A[idxs, :], model.b[idxs], length(idxs))
        solver.y_keep_idxs = idxs
    end
    return
end

# the same for the dual equalities A' y + G' z = -c
function preprocess_dual(solver::Solver{T}) where {T <: Real}
    model = solver.model
    (model.A isa AbstractMatrix && model.G isa AbstractMatrix) || return
    Ms = (iszero(model.p) ? (model.G,) : (model.A, model.G))
    (idxs, solver.AG_fact) =
        independent_equalities(solver, Ms, model.c, "dual", DualInconsistent)
    if idxs != 1:model.n
        (model.A, model.G) = (model.A[:, idxs], model.G[:, idxs])
        (model.c, model.n) = (model.c[idxs], length(idxs))
        solver.x_keep_idxs = idxs
    end
    return
end

# indices of independent equalities M' v = rhs, where M = vcat(Ms...), of which the others are linear
# combinations, and a Cholesky factorization of M'M for these columns of M in this order. If the
# combinations do not give the right-hand sides, set the status to `inconsistent_status`
function independent_equalities(
    solver::Solver{T},
    Ms::Tuple,
    rhs::Vector{T},
    kind::String,
    inconsistent_status::Status,
) where {T <: Real}
    num = length(rhs)
    fact = independent_cholesky(Ms, solver.init_tol_qr)
    issuccess(fact) && return (1:num, fact)

    # with M[:, col_piv] = Q [R₁ R₂], M[:, dep_idxs] = M[:, idxs] (R₁ \ R₂)
    (R, col_piv, rank) = pivoted_qr(vcat(Ms...), solver.init_tol_qr)
    (idxs, dep_idxs) = (col_piv[1:rank], col_piv[(rank + 1):end])
    R1 = UpperTriangular(Matrix(R[1:rank, 1:rank]))
    fact = Cholesky(R1)
    isempty(dep_idxs) && return (idxs, fact)

    residual = R[1:rank, (rank + 1):end]' * (R1' \ rhs[idxs]) - rhs[dep_idxs]
    # each relative to the magnitude of its own right-hand side if that exceeds 1
    residual_max = maximum(abs.(residual) ./ max.(one(T), abs.(rhs[dep_idxs])))
    if residual_max > solver.tol_inconsistent
        solver.verbose && println(
            "some $kind equality constraints are inconsistent " *
            "(relative residual $residual_max, tolerance $(solver.tol_inconsistent))",
        )
        solver.status = inconsistent_status
    elseif solver.verbose
        println("$(num - rank) of $num $kind equality constraints are dependent")
    end
    return (idxs, fact)
end

# Cholesky factorization of M'M for M = vcat(Ms...), which succeeds only if the columns of M are
# independent. This is much faster than a pivoted QR factorization, which is needed only if it
# fails. Let D be the diagonal of M'M. If M'M - δD - tol² I is positive definite, which a first
# factorization shows, all singular values of M are above tol, hence also the absolute values of the
# diagonal of R in a QR factorization, which would give the same answer. The term δD, with δ a bit
# larger than the usual rounding errors, is for the rounding.
function independent_cholesky(Ms::Tuple, tol::T) where {T <: Real}
    MtM = sum(M' * M for M in Ms)
    dim = sum(size(M, 1) for M in Ms) + size(MtM, 1)
    if issparse(MtM) && !(USE_GPL_LIBS && T <: Float64)
        MtM = Matrix(MtM)
    end
    reduced = MtM - Diagonal(dim * eps(T) * diag(MtM) .+ abs2(tol))
    fact = cholesky(Hermitian(reduced); check = false)
    issuccess(fact) || return fact
    return cholesky(Hermitian(MtM); check = false)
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

# R, the column permutation and the rank from a pivoted QR factorization of M, which is usually
# rank-revealing but may be unreliable, see
# http://www.math.sjsu.edu/~foster/rankrevealingcode.html
# TODO use rank(fact) when available for both dense and sparse
function pivoted_qr(M::AbstractMatrix{T}, tol::T) where {T <: Real}
    if issparse(M) && USE_GPL_LIBS && T <: Float64
        fact = qr(convert(SparseMatrixCSC{T, Int}, M); tol)
        return (fact.R, fact.pcol, rank(fact))
    end
    fact = qr(convert(Matrix{T}, M), ColumnNorm())
    # LAPACK does not set the permutation if M has no rows
    col_piv = (iszero(size(M, 1)) ? axes(M, 2) : fact.p)
    return (fact.R, col_piv, count(>(tol) ∘ abs, diag(fact.R)))
end

# eliminate the equalities, which are independent, from the matrices of the model
function eliminate_equalities!(model::Models.Model{T}) where {T <: Real}
    p = model.p
    (Q, R) = qr!(Matrix(model.A'))
    GQ = convert(Matrix{T}, model.G) * Q
    model.n -= p
    model.p = 0
    model.A = zeros(T, 0, model.n)
    model.G = GQ[:, (p + 1):end]
    return Reduction{T}(Q, UpperTriangular(R), GQ[:, 1:p], zeros(T, p), zeros(T, p))
end

# eliminate the equalities from the vectors and the objective offset of the model
function reduce_vectors!(model::Models.Model{T}, reduction::Reduction{T}) where {T <: Real}
    (; Q, R, GQ1, cQ1, Rpib0) = reduction
    p = length(Rpib0)
    ldiv!(R', copyto!(Rpib0, model.b))
    cQ = lmul!(Q', copy(model.c))
    @views copyto!(cQ1, cQ[1:p])
    model.c = cQ[(p + 1):end]
    model.b = zeros(T, 0)
    model.h = model.h - GQ1 * Rpib0
    model.obj_offset += dot(cQ1, Rpib0)
    return
end

# x and y of the model before the elimination from those of a solution, or of a certificate, which
# is for zero b and c
function unreduce(
    reduction::Reduction,
    x2::AbstractVector,
    z::AbstractVector,
    is_solution::Bool,
)
    (; Q, R, GQ1, cQ1, Rpib0) = reduction
    # x = Q [R' \ b; x₂]
    x = lmul!(Q, vcat(is_solution * Rpib0, x2))
    # y = -R \ (GQ₁' z + cQ₁)
    y = ldiv!(R, -(GQ1' * z) - is_solution * cQ1)
    return (x, y)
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

    # undo the removal of dependent equalities, the elimination and the scaling
    (; reduction, x_keep_idxs, y_keep_idxs) = solver
    if isnothing(reduction)
        result.x .= 0
        result.x[x_keep_idxs] = point.x / scale
        y = point.y / scale
    else
        x2 = zeros(T, length(result.x) - length(y_keep_idxs))
        x2[x_keep_idxs] = point.x / scale
        (result.x[:], y) = unreduce(reduction, x2, result.z, is_solution)
    end
    result.y .= 0
    result.y[y_keep_idxs] = y
    isnothing(solver.scaling) || unscale!(result, solver.scaling)
    solver.has_result = true

    return
end
