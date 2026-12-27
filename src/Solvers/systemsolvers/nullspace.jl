#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
solutions of C'*w = r, for a matrix C with independent columns: w0 + N*v for all v, where the columns
of N are a basis of the null space of C'

the multipliers l are the solution of C*l = g for g orthogonal to this null space. If g has an error,
l has the smallest residual, in the Euclidean norm, in the given rows of C, with none in the others,
which must be independent. We get this from any solution method if we first subtract N_r*(N'*g) from
these rows of g, where N_r has these rows of N and N_r'*N_r = I. If no rows are given, l can have any
small residual

a row of C with only one nonzero gives an equation for one entry of l. If D has such rows, for
different columns, then after permutations C = [D 0; E F], and only F needs a QR factorization. With a
basis N_F of the null space of F', the columns of [-D\(E'*N_F); N_F] are a basis of the null space of
C'. As in LU factorizations with threshold pivoting, D has no nonzeros that are small in their column
of C, which bounds the entries of D\E'
=#

struct NullSpace{T <: Real}
    rows::Union{Nothing, UnitRange{Int}} # with a residual for the multipliers, if given
    d_rows::Vector{Int}
    d_cols::Vector{Int}
    f_rows::Vector{Int}
    f_cols::Vector{Int}
    d::Vector{T}
    E::AbstractMatrix{T}
    Q::LinearAlgebra.AbstractQ{T} # F = Q*[R; 0]
    R::UpperTriangular{T, Matrix{T}}
    N::AbstractMatrix{T}
end

function NullSpace(
    C::AbstractMatrix{T},
    rows::Union{Nothing, UnitRange{Int}} = nothing;
    check::Bool = true,
) where {T <: Real}
    (d_rows, d_cols, d) = single_nonzeros(C)
    f_rows = setdiff(axes(C, 1), d_rows)
    f_cols = setdiff(axes(C, 2), d_cols)
    E = C[f_rows, d_cols]
    (Q, R) = qr_independent!(Matrix{T}(C[f_rows, f_cols]), check)

    dim = size(C, 1) - size(C, 2)
    if iszero(size(C, 2))
        N = Diagonal(ones(T, dim))
    else
        N_F = zeros(T, length(f_rows), dim)
        N_F[diagind(N_F, -length(f_cols))] .= 1
        lmul!(Q, N_F)
        if isempty(d_rows)
            N = N_F
        else
            N = zeros(T, size(C, 1), dim)
            N[f_rows, :] = N_F
            N[d_rows, :] = -(E' * N_F) ./ d
        end
    end
    if !isnothing(rows)
        # if a combination of the columns of N is zero in these rows, then the other rows of C are
        # dependent
        rdiv!(N, UpperTriangular(qr_independent!(N[rows, :], check).R))
    end
    return NullSpace{T}(
        rows,
        d_rows,
        d_cols,
        f_rows,
        f_cols,
        d,
        E,
        Q,
        UpperTriangular(R),
        N,
    )
end

# QR factorization of M, or an error if its columns are dependent up to rounding errors. This is not
# checked after preprocessing, which has removed dependent equalities with a tolerance of its own
function qr_independent!(M::Matrix{T}, check::Bool) where {T <: Real}
    check || return qr!(M)
    norms = norm.(eachcol(M))
    fact = (size(M, 1) < size(M, 2) ? nothing : qr!(M))
    if isnothing(fact) || is_dependent(fact.R, norms)
        error(
            "some equality constraints are dependent, up to rounding errors; use " *
            "`preprocess = true` or a `syssolver` other than `QRCholDenseSystemSolver`",
        )
    end
    return fact
end

# whether the columns of Q*R, which have the given norms, are dependent up to rounding errors. If they
# are scaled to norm 1, then a change of size 1/|R⁻¹| makes them dependent. The entries on the
# diagonal of R can all be much larger than this, because the QR factorization has no pivoting
function is_dependent(R::Matrix{T}, norms::Vector{T}) where {T <: Real}
    isempty(norms) && return false
    any(iszero, diag(R)) && return true
    R_scaled = UpperTriangular(R ./ norms')
    return opnorm(R_scaled, 1) <= 10 * eps(T) * cond(R_scaled, 1)
end

# rows with only one nonzero that is not small in its column, at most one for each column
function single_nonzeros(C::AbstractMatrix{T}) where {T <: Real}
    singles = findall(==(1), vec(sum(!iszero, C; dims = 2)))
    col_max = vec(maximum(abs, C; dims = 1, init = zero(T)))
    (rows, d) = (zeros(Int, size(C, 2)), zeros(T, size(C, 2)))
    for (i, j, v) in zip(findnz(sparse(C[singles, :]))...)
        if abs(v) > abs(d[j]) && 10 * abs(v) >= col_max[j]
            (rows[j], d[j]) = (singles[i], v)
        end
    end
    cols = findall(!iszero, rows)
    return (rows[cols], cols, d[cols])
end

# set w to a solution of C'*w = r
function particular!(
    w::AbstractVector{T},
    space::NullSpace{T},
    r::AbstractVector{T},
) where {T}
    (; d_rows, d_cols, f_rows, f_cols, d, E, Q, R) = space
    iszero(r) && return fill!(w, 0)
    w_f = zeros(T, length(f_rows))
    @views w_f[1:length(f_cols)] = r[f_cols]
    @views ldiv!(R', w_f[1:length(f_cols)])
    lmul!(Q, w_f)
    w[f_rows] = w_f
    w[d_rows] = (r[d_cols] - E' * w_f) ./ d
    return w
end

# set l to the solution of C*l = g, with the smallest residual in the given rows
function multiplier!(
    l::AbstractVector{T},
    space::NullSpace{T},
    g::AbstractVector{T},
) where {T}
    (; rows, d_rows, d_cols, f_rows, f_cols, d, E, Q, R, N) = space
    isempty(l) && return l
    if !isnothing(rows)
        g = copy(g)
        @views mul!(g[rows], N[rows, :], N' * g, -1, true)
    end
    l_d = g[d_rows] ./ d
    g_f = lmul!(Q', g[f_rows] - E * l_d)
    l[d_cols] = l_d
    @views l[f_cols] = ldiv!(R, g_f[1:length(f_cols)])
    return l
end
