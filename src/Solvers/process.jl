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
right-hand side. A scale for tau is the same as the initial point tau = 1 / kap = scale.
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

    # sums of squares and numbers of nonzeros
    (W, col_num, row_num) = group_squares(T, A, G, group, num_groups)
    c2 = T.(abs2.(c))
    bh2 = zeros(T, num_groups)
    bh_num = zeros(Int, num_groups)
    for (i, bh_i) in enumerate(Iterators.flatten((b, h)))
        bh2[group[i]] += abs2(T(bh_i))
        bh_num[group[i]] += !iszero(bh_i)
    end
    num_AG = sum(col_num)
    num_c = count(!iszero, c2)
    num_bh = sum(bh_num)
    col_num .+= (!iszero).(c2)
    row_num .+= bh_num

    # squares of the scales
    x = ones(T, n)
    z = ones(T, num_groups)
    t = one(T)
    Wz = W' * z
    Wx = similar(z)
    for sweep in 1:MAX_SCALE_SWEEPS
        # overall sizes of [A; G], c and [b; h]
        r_AG = iszero(num_AG) ? one(T) : num_AG / dot(x, Wz)
        r_c = num_c / (t * dot(c2, x))
        r_bh = num_bh / (t * dot(bh2, z))
        if num_c > 0 && num_bh > 0
            x .*= sqrt(r_AG * r_c / r_bh)
            z .*= sqrt(r_AG * r_bh / r_c)
            t *= sqrt(r_c * r_bh / r_AG)
        else
            x .*= r_AG
            num_c > 0 && (t *= r_c / r_AG)
            num_bh > 0 && (t *= r_bh)
        end

        # columns, then rows
        worst = zero(T)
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
        worst < T(0.1) && break
    end

    c_scale = solver.c_scale = inv.(sqrt.(x))
    row_scale = inv.(sqrt.(z[group]))
    b_scale = solver.b_scale = row_scale[1:p]
    h_scale = solver.h_scale = row_scale[(p + 1):end]
    solver.init_tau = sqrt(t)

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
    residual = dependent_residual((A', G'), (y_sub, z_sub), model.c, x_keep_idxs)
    residual_max = max_rel_residual(residual, model.c)
    if residual_max > solver.tol_inconsistent
        # add a combination of the independent equalities so that A x = 0 and G x = 0, which
        # gives c'x = -‖residual‖² times the same factor
        x = new_point(solver).x
        x .= residual ./ norm(residual, Inf)
        x[x_keep_idxs] = -(AG_fact \ vcat(A * x, G * x))
        if solver.verbose
            println(
                "some dual equality constraints appear to be inconsistent " *
                "(relative residual $residual_max, tolerance $(solver.tol_inconsistent))",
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

    rhs_x = vcat(model.b * solver.init_tau, model.h * solver.init_tau - init_s)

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
        residual = dependent_residual((A,), (x_sub,), model.b, y_keep_idxs)
        residual_max = max_rel_residual(residual, model.b)
        if residual_max > solver.tol_inconsistent
            # add a combination of the independent equalities so that A'y = 0, which gives
            # b'y = -‖residual‖² times the same factor
            y = new_point(solver).y
            y .= residual ./ norm(residual, Inf)
            y[y_keep_idxs] = -(Ap_fact \ (A' * y))
            if solver.verbose
                println(
                    "some primal equality constraints appear to be inconsistent " *
                    "(relative residual $residual_max, tolerance $(solver.tol_inconsistent))",
                )
            end
            solver.status = PrimalInconsistent
            return
        end
        if solver.verbose
            p = model.p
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

        rhs_y = mul!(copy(model.c), model.G', init_z, -1, -solver.init_tau)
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
    (; point, result, measures) = solver
    tau = point.tau[]

    is_solution = !in(solver.status, certificate_statuses)
    if any(isnan, point.vec) || (is_solution && tau <= 0)
        result.vec .= NaN
        return
    end

    # a solution is normalized by tau, but a certificate is not
    solver.primal_obj = (is_solution ? measures.primal_obj : measures.primal_obj_t)
    solver.dual_obj = (is_solution ? measures.dual_obj : measures.dual_obj_t)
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
