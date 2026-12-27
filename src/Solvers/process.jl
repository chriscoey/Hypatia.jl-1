#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
factorization and removal of equalities, and postprocessing of the final point
=#

# factorize the equalities, and with the option `preprocess` also remove dependent ones, or set the status
# if some of them are inconsistent. Independence is up to a tolerance, so rows of A can become dependent
# when columns are removed, and columns of [A; G] when rows are. So repeat until nothing is removed
function factorize_equalities(solver::Solver)
    (; model) = solver
    model.A isa AbstractMatrix && preprocess_primal(solver)
    (model.A isa AbstractMatrix && model.G isa AbstractMatrix) || return
    while solver.status == SolveCalled && preprocess_dual(solver)
        preprocess_primal(solver) || break
    end
    return
end

# remove dependent equalities A x = b if they are consistent, and return whether any were removed
function preprocess_primal(solver::Solver)
    model = solver.model
    solver.time_inity += @elapsed (idxs, solver.A_fact) = independent_equalities(
        solver,
        (model.A',),
        model.b,
        "primal",
        PrimalInconsistent,
    )
    (length(idxs) == model.p || solver.status != SolveCalled) && return false
    (model.A, model.b, model.p) = (model.A[idxs, :], model.b[idxs], length(idxs))
    solver.y_keep_idxs = solver.y_keep_idxs[idxs]
    return true
end

# the same for the dual equalities A' y + G' z = -c
function preprocess_dual(solver::Solver)
    model = solver.model
    Ms = (model.A, model.G)
    solver.time_initx += @elapsed (idxs, solver.AG_fact) =
        independent_equalities(solver, Ms, model.c, "dual", DualInconsistent)
    (length(idxs) == model.n || solver.status != SolveCalled) && return false
    (model.A, model.G) = (model.A[:, idxs], model.G[:, idxs])
    (model.c, model.n) = (model.c[idxs], length(idxs))
    solver.x_keep_idxs = solver.x_keep_idxs[idxs]
    return true
end

# indices of independent equalities M' v = rhs, where M = vcat(Ms...), of which the others are linear
# combinations, and a factorization of these columns of M. If the combinations do not give the
# right-hand sides, set the status to `inconsistent_status`. Without preprocessing, keep all equalities
function independent_equalities(
    solver::Solver{T},
    Ms::Tuple,
    rhs::Vector{T},
    kind::String,
    inconsistent_status::Status,
) where {T <: Real}
    num = length(rhs)
    tol = solver.init_tol_qr
    is_sparse =
        USE_GPL_LIBS &&
        T <: Float64 &&
        uses_sparse(solver.used_syssolver) &&
        any(M -> !isempty(M) && (issparse(M) || M isa Diagonal), Ms)
    # a sparse M'M, or its factor, can have far more nonzeros than M and its QR factorization
    if !is_sparse
        fact = independent_cholesky(Ms, tol)
        isnothing(fact) || return (1:num, fact)
    end

    M = (is_sparse ? reduce(vcat, sparse.(Ms)) : Matrix{T}(reduce(vcat, Ms)))
    (idxs, fact) = independent_qr(M, tol; keep_all = !solver.preprocess)
    if length(idxs) == num
        # without preprocessing, equalities are kept although they are dependent
        size(fact.R, 1) < num && @warn(
            "some $kind equalities appear to be dependent (possibly inconsistent); " *
            "try using `preprocess = true`"
        )
        return (idxs, fact)
    end

    # a v with M' v = rhs has rhs' e = v' M e for all e. Take the v of the kept equalities, and an e with
    # entries r / w for the others, where r is the violation by v relative to w, and with M e = 0 up to
    # rounding errors. Then rhs' e is about the sum of r², and what |M e|, with a bound on the rounding
    # errors in computing it, does not explain is a violation, relative to the terms of rhs' e
    kept = (view(M, :, idxs),)
    v = least_norm(fact, kept, rhs[idxs])
    w = max.(one(T), abs.(rhs))
    e = (rhs - M' * v) ./ w ./ w
    e[idxs] .= 0 # these are only rounding errors, but can be larger than the violations of the others
    e ./= max(norm(e, 1), floatmin(T)) # the scale of e is arbitrary
    e[idxs] -= least_squares(fact, kept, M * e)
    e[idxs] -= least_squares(fact, kept, M * e) # a correction, as rows of M can differ in magnitude
    explained = dot(abs.(v), abs.(M * e) + abs.(M) * (num * eps(T) * abs.(e)))
    terms = dot(abs.(rhs), abs.(e))
    violation = (abs(dot(rhs, e)) - explained) / max(one(T), terms)
    if !(isfinite(explained) && isfinite(terms))
        solver.verbose && println(
            "the check of the $kind equality constraints for consistency overflowed",
        )
        solver.status = NumericalFailure
    elseif violation <= solver.tol_inconsistent
        solver.verbose && println(
            "$(num - length(idxs)) of $num $kind equality constraints are dependent",
        )
    else
        solver.verbose && println(
            "some $kind equality constraints are inconsistent " *
            "(relative violation $violation, tolerance $(solver.tol_inconsistent))",
        )
        solver.status = inconsistent_status
    end
    return (idxs, fact)
end

# Dense Cholesky factorization of M'M for M = vcat(Ms...), if a smaller matrix shows that the columns of
# M are independent, otherwise nothing. This is much faster than a pivoted QR factorization, which then
# has to decide. For M with m rows and k columns, and D the diagonal of M'M, rounding changes M'M and its
# factorization by at most δD with δ = k (m + k) ε, without overflow and underflow (see Rump,
# Verification of positive definiteness, 2006). So if the factorization of M'M - δD - tol² I succeeds,
# all singular values of M are above tol, hence also the absolute values of the diagonal of R in a QR
# factorization, which would give the same answer. With δ at least √ε, the condition number of M with
# columns scaled to norm 1 is also small enough to use this factorization for solutions
function independent_cholesky(Ms::Tuple, tol::T) where {T <: Real}
    (m, k) = (sum(M -> size(M, 1), Ms), size(Ms[1], 2))
    m < k && return nothing
    delta = max(T(k) * (m + k) * eps(T), sqrt(eps(T)))
    delta < 1 || return nothing
    MtM = sum(dense_gram, Ms)
    D = diag(MtM)
    # avoid overflow and underflow, also in solves
    all(d -> sqrt(floatmin(T)) < d < sqrt(floatmax(T)), D) || return nothing
    smaller = Hermitian(MtM - Diagonal(delta * D .+ abs2(tol)))
    issuccess(cholesky!(smaller; check = false)) || return nothing
    return cholesky!(Hermitian(MtM))
end

# M'M as a dense matrix. A product of sparse matrices takes less work than one of dense matrices only if
# they have few nonzeros, however they are stored
function dense_gram(M::AbstractMatrix{T}) where {T <: Real}
    if Models.has_few_nonzeros(M isa Adjoint ? M' : M)
        M = sparse(M)
    elseif issparse(M)
        M = Matrix(M)
    end
    return Matrix{T}(M' * M)
end

# QR factorization of independent columns of a matrix M, with M[row_perm, idxs[col_perm]] = Q * [R; 0],
# where idxs are the columns that are kept
struct IndependentQR{T <: Real} <: Factorization{T}
    Q::LinearAlgebra.AbstractQ{T}
    R::UpperTriangular{T, <:AbstractMatrix{T}}
    row_perm::AbstractVector{Int}
    col_perm::Vector{Int}
end

# indices of the columns of M to keep in increasing order, the independent ones unless keep_all, and the
# factorization of the independent ones, from a pivoted QR factorization, which is usually rank-revealing
# but may be unreliable, see http://www.math.sjsu.edu/~foster/rankrevealingcode.html
# TODO use rank(fact) when available for both dense and sparse
function independent_qr(
    M::SparseMatrixCSC{T, Int},
    tol::T;
    keep_all::Bool = false,
) where {T <: Real}
    fact = qr(M; tol)
    return independent_qr(fact.Q, fact.R, fact.prow, fact.pcol, rank(fact), keep_all)
end
function independent_qr(M::Matrix{T}, tol::T; keep_all::Bool = false) where {T <: Real}
    (m, k) = size(M)
    fact = qr(M, ColumnNorm())
    # LAPACK does not set the permutation if M has no rows
    col_piv = (iszero(m) ? (1:k) : fact.p)
    R_diag = abs.(diag(fact.R))
    if keep_all # only solutions need the rank, so use the numerical rank as LAPACK does for them
        tol = min(m, k) * eps(T) * maximum(R_diag; init = zero(T))
    end
    rank = count(>(tol), R_diag)
    return independent_qr(fact.Q, fact.R, 1:m, col_piv, rank, keep_all)
end
function independent_qr(
    Q,
    R::AbstractMatrix{T},
    row_perm,
    col_piv,
    rank::Int,
    keep_all::Bool,
) where {T}
    idxs = (keep_all ? (1:length(col_piv)) : sort(col_piv[1:rank]))
    col_perm = Int[searchsortedfirst(idxs, j) for j in col_piv[1:rank]]
    R = UpperTriangular(R[1:rank, 1:rank])
    return (idxs, IndependentQR{T}(Q, R, row_perm, col_perm))
end

# solutions from a factorization of the independent columns of M = vcat(Ms...), or by an iterative method
# without one: x with the smallest residual of M x = r, and v with the smallest norm that satisfies
# M' v = r. Dependent columns that are kept get zeros in x, and their equalities in M' v = r are ignored
function least_squares(fact::IndependentQR{T}, Ms::Tuple, r::Vector{T}) where {T <: Real}
    x = zeros(T, size(Ms[1], 2))
    x[fact.col_perm] = fact.R \ (fact.Q' * r[fact.row_perm])[axes(fact.R, 1)]
    return x
end
function least_squares(fact::Factorization, Ms::Tuple, r::Vector)
    scale = power_of_2(r)
    return scale * (fact \ transpose_product(Ms, r / scale))
end
least_squares(::Nothing, Ms::Tuple, r::Vector) = IterativeSolvers.lsqr(linear_map(Ms), r)

function least_norm(fact::IndependentQR{T}, ::Tuple, r::Vector{T}) where {T <: Real}
    v = zeros(T, length(fact.row_perm))
    v[axes(fact.R, 1)] = fact.R' \ r[fact.col_perm]
    v[fact.row_perm] = fact.Q * v
    return v
end
function least_norm(fact::Factorization, Ms::Tuple, r::Vector)
    scale = power_of_2(r)
    return scale * product(Ms, fact \ (r / scale))
end
least_norm(::Nothing, Ms::Tuple, r::Vector) = IterativeSolvers.lsqr(linear_map(Ms)', r)

# the power of 2 below the largest absolute value in r. The solutions divide r by it, because products
# with M and M'M can overflow or underflow if all of r is very large or small. This has no rounding errors
function power_of_2(r::Vector{T}) where {T <: Real}
    r_max = max(norm(r, Inf), floatmin(T))
    return r_max / significand(r_max)
end

linear_map(Ms::Tuple) = reduce(vcat, LinearMaps.LinearMap.(Ms))

# M x and M' v for M = vcat(Ms...)
product(Ms::Tuple, x::Vector) = reduce(vcat, [M * x for M in Ms])

function transpose_product(Ms::Tuple, v::Vector{T}) where {T <: Real}
    prod = zeros(T, size(Ms[1], 2))
    offset = 0
    for M in Ms
        @views mul!(prod, M', v[offset .+ axes(M, 1)], true, true)
        offset += size(M, 1)
    end
    return prod
end

# postprocess the interior point and save in result point
function postprocess(solver::Solver{T}) where {T <: Real}
    (; point, result, measures) = solver
    tau = point.tau[]

    (tau <= 0 || any(isnan, point.vec)) && return # there is no result

    # a solution is normalized by tau, but a certificate is not
    is_solution = !in(solver.status, infeas_statuses)
    scale = (is_solution ? tau : one(T))
    @. result.s = point.s / scale
    @. result.z = point.z / scale

    # undo the removal of dependent equalities and the scaling
    result.x .= 0
    result.y .= 0
    result.x[solver.x_keep_idxs] = point.x / scale
    result.y[solver.y_keep_idxs] = point.y / scale
    isnothing(solver.scaling) || unscale!(result, solver.scaling)
    solver.primal_obj = (is_solution ? measures.primal_obj : measures.primal_obj_t)
    solver.dual_obj = (is_solution ? measures.dual_obj : measures.dual_obj_t)
    solver.has_result = true

    return
end
