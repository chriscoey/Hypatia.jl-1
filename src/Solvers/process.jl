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

# residual Σₖ Mₖ xₖ - rhs of the equalities, for checking their consistency. Those in
# indep_idxs are independent, so they are always consistent and their residual is set to zero
function dependent_residual(
    Ms::Tuple,
    xs::Tuple,
    rhs::Vector{T},
    indep_idxs::AbstractVector{<:Integer},
) where {T <: Real}
    residual = zero(rhs)
    for (M, x) in zip(Ms, xs)
        mul!(residual, M, x, true, true)
    end
    residual .-= rhs
    residual[indep_idxs] .= 0
    return residual
end

# whether the current point, with tau = 0, is a certificate of infeasibility. Otherwise the residual
# of the dependent equalities is due to rounding, or too small to prove anything
function is_certificate(solver::Solver)
    calc_mu(solver)
    calc_measures(solver, feas_scales(solver))
    return !isnothing(convergence_status(solver))
end

# largest residual, each relative to the magnitude of its own right-hand side if that exceeds 1
function max_rel_residual(residual::Vector{T}, rhs::Vector{T}) where {T <: Real}
    return maximum(abs(r) / max(one(T), abs(v)) for (r, v) in zip(residual, rhs))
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
    (n, p, q) = (model.n, model.p, model.q)

    # rows of [A; G] that share a scale
    group = collect(1:(p + q))
    num_groups = p
    for (k, cone) in enumerate(model.cones)
        idxs = p .+ model.cone_idxs[k]
        if cone isa Cones.Nonnegative
            group[idxs] = num_groups .+ (1:length(idxs))
            num_groups += length(idxs)
        else
            num_groups += 1
            group[idxs] .= num_groups
        end
    end

    # sums of squares, which can overflow in a type narrower than Float64, and numbers of nonzeros
    S = promote_type(T, Float64)
    (W, col_num, row_num) = group_squares(S, A, G, group, num_groups)
    c2 = abs2.(S.(c))
    bh2 = zeros(S, num_groups)
    bh_num = zeros(Int, num_groups)
    for (i, bh_i) in enumerate(Iterators.flatten((b, h)))
        bh2[group[i]] += abs2(S(bh_i))
        bh_num[group[i]] += !iszero(bh_i)
    end
    num_AG = sum(col_num)
    num_c = count(!iszero, c2)
    num_bh = sum(bh_num)
    col_num .+= (!iszero).(c2)
    row_num .+= bh_num

    # squares of the scales
    x = ones(S, n)
    z = ones(S, num_groups)
    t = one(S)
    Wz = W' * z
    Wx = similar(z)
    for sweep in 1:MAX_SCALE_SWEEPS
        # overall sizes of [A; G], c and [b; h]
        r_AG = iszero(num_AG) ? one(S) : num_AG / dot(x, Wz)
        r_c = num_c / (t * dot(c2, x))
        r_bh = num_bh / (t * dot(bh2, z))
        if num_c > 0 && num_bh > 0
            x .*= sqrt(r_AG * r_c / r_bh)
            z .*= sqrt(r_AG * r_bh / r_c)
            t *= sqrt(r_c * r_bh / r_AG)
        else
            x .*= sqrt(r_AG)
            z .*= sqrt(r_AG)
            num_c > 0 && (t *= r_c / sqrt(r_AG))
            num_bh > 0 && (t *= r_bh / sqrt(r_AG))
        end

        # columns, then rows
        worst = zero(S)
        mul!(Wz, W', z)
        for j in 1:n
            col_num[j] > 0 || continue
            f = col_num[j] / (x[j] * (Wz[j] + c2[j] * t))
            x[j] *= f
            worst = max(worst, abs(log(f)))
        end
        mul!(Wx, W, x)
        for i in 1:num_groups
            row_num[i] > 0 || continue
            f = row_num[i] / (z[i] * (Wx[i] + bh2[i] * t))
            z[i] *= f
            worst = max(worst, abs(log(f)))
        end
        mul!(Wz, W', z)
        worst < 0.1 && break
    end

    c_scale = solver.c_scale = T.(inv.(sqrt.(x)))
    row_scale = T.(inv.(sqrt.(z[group])))
    b_scale = solver.b_scale = row_scale[1:p]
    h_scale = solver.h_scale = row_scale[(p + 1):end]
    solver.tau_scale = T(sqrt(t))
    rescale_vectors!(solver)

    c_diag = Diagonal(c_scale)
    model.A = A / c_diag
    model.G = G / c_diag
    b_diag = Diagonal(b_scale)
    ldiv!(b_diag, model.A)
    h_diag = Diagonal(h_scale)
    ldiv!(h_diag, model.G)

    return true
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

# sums of squares of the entries of [A; G] in each column and group of rows, and the numbers of
# nonzeros in each column and in each group
function group_squares(::Type{T}, A, G, group, num_groups) where {T <: Real}
    (p, n) = size(A)
    col_num = zeros(Int, n)
    row_num = zeros(Int, num_groups)
    if G isa Matrix
        W = zeros(T, num_groups, n)
        for (M, offset) in ((A, 0), (G, p))
            for j in 1:n, i in axes(M, 1)
                iszero(M[i, j]) && continue
                k = group[offset + i]
                W[k, j] += abs2(T(M[i, j]))
                col_num[j] += 1
                row_num[k] += 1
            end
        end
        return (W, col_num, row_num)
    end
    (Is, Js, Vs) = (Int[], Int[], T[])
    for (M, offset) in ((A, 0), (G, p))
        (I_M, J_M, V_M) = findnz(sparse(M))
        for (i, j, v) in zip(I_M, J_M, V_M)
            iszero(v) && continue
            k = group[offset + i]
            push!(Is, k)
            push!(Js, j)
            push!(Vs, abs2(T(v)))
            col_num[j] += 1
            row_num[k] += 1
        end
    end
    return (sparse(Is, Js, Vs, num_groups, n), col_num, row_num)
end

# remove dependent equalities, or find a certificate that some are inconsistent
function preprocess_equalities(solver::Solver{T}) where {T <: Real}
    if solver.syssolver isa QRCholSystemSolver{T} && !iszero(solver.model.p)
        # this system solver needs the Q factor of A' and G Q anyway, and [A; G] has independent
        # columns if and only if G has on the null space of A
        solver.time_inity = @elapsed handle_primal_eq(solver)
        solver.status == PrimalInconsistent && return
        solver.time_initx = @elapsed has_independent = has_independent_columns(solver)
        has_independent && return
        solver.GQ = nothing # the columns of A and G change
    end
    solver.time_initx += @elapsed handle_dual_eq(solver)
    solver.status == DualInconsistent && return
    y_keep_idxs = solver.y_keep_idxs
    solver.time_inity += @elapsed handle_primal_eq(solver)
    solver.y_keep_idxs = y_keep_idxs[solver.y_keep_idxs]
    return
end

function handle_dual_eq(solver::Solver{T}) where {T <: Real}
    model = solver.model
    n = model.n
    solver.x_keep_idxs = 1:n
    iszero(n) && return

    A = model.A
    G = model.G
    isa(A, AbstractMatrix) && isa(G, AbstractMatrix) || return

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
    AG_fact = solver.AG_fact = if issparse(AG)
        if !use_sparse_fact
            qr!(Matrix(AG), ColumnNorm())
        else
            qr(AG, tol = solver.init_tol_qr)
        end
    else
        qr!(AG, ColumnNorm())
    end
    AG_rank = get_rank_est(AG_fact, solver.init_tol_qr)

    AG_rank == n && return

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
    residual = dependent_residual((A', G'), (y_sub, z_sub), model.c, x_keep_idxs)
    residual_max = max_rel_residual(residual, model.c)
    if residual_max > solver.tol_inconsistent
        # add a combination of the independent equalities so that A x = 0 and G x = 0, which
        # gives c'x = -‖residual‖² times the same factor
        x = new_point(solver).x
        x .= residual ./ norm(residual, Inf)
        x[x_keep_idxs] = -(AG_fact \ vcat(A * x, G * x))
        if is_certificate(solver)
            solver.verbose && println("some dual equality constraints are inconsistent")
            solver.status = DualInconsistent
            return
        end
    end
    if solver.verbose
        println("$(n - AG_rank) of $n dual equality constraints are dependent")
    end

    # modify model to remove/reorder some primal variables x
    model.A = A[:, x_keep_idxs]
    model.G = G[:, x_keep_idxs]
    model.c = model.c[x_keep_idxs]
    model.n = AG_rank
    solver.x_keep_idxs = x_keep_idxs
    return
end

# whether G has independent columns on the null space of A, from the QR factorization of A'
function has_independent_columns(solver::Solver{T}) where {T <: Real}
    (; n, p, G) = solver.model
    GQ = solver.GQ = mul_G_Q(convert(Matrix{T}, G), solver.Ap_fact.Q)
    n == p && return true
    size(GQ, 1) < n - p && return false
    return get_rank_est(qr!(GQ[:, (p + 1):end], ColumnNorm()), solver.init_tol_qr) == n - p
end

function handle_primal_eq(solver::Solver{T}) where {T <: Real}
    model = solver.model
    p = model.p
    solver.y_keep_idxs = 1:p
    A = model.A
    (iszero(p) || !isa(A, AbstractMatrix)) && return

    # factorize A'
    Ap_fact =
        solver.Ap_fact =
            if issparse(A) &&
               USE_GPL_LIBS &&
               T <: Float64 &&
               !isa(solver.syssolver, QRCholDenseSystemSolver{T})
                qr(sparse(A'), tol = solver.init_tol_qr)
            else
                qr!(Matrix(A'), ColumnNorm())
            end
    Ap_rank = get_rank_est(Ap_fact, solver.init_tol_qr)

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
        residual = dependent_residual((A,), (x_sub,), model.b, y_keep_idxs)
        residual_max = max_rel_residual(residual, model.b)
        if residual_max > solver.tol_inconsistent
            # add a combination of the independent equalities so that A'y = 0, which gives
            # b'y = -‖residual‖² times the same factor
            y = new_point(solver).y
            y .= residual ./ norm(residual, Inf)
            y[y_keep_idxs] = -(Ap_fact \ (A' * y))
            if is_certificate(solver)
                solver.verbose &&
                    println("some primal equality constraints are inconsistent")
                solver.status = PrimalInconsistent
                return
            end
        end
        if solver.verbose
            p = model.p
            println("$(p - Ap_rank) of $p primal equality constraints " * "are dependent")
        end
    end

    solver.y_keep_idxs = y_keep_idxs

    # modify model to remove/reorder some dual variables y
    model.A = A[y_keep_idxs, :]
    model.b = model.b[y_keep_idxs]
    model.p = Ap_rank
    return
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
