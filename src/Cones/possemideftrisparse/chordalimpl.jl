#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
closed-form oracles for a chordal sparsity pattern, following
"Logarithmic barriers for sparse matrix cones" (2013) by Andersen, Dahl & Vandenberghe

The maximal cliques of the pattern form a tree (or a forest). A clique J is split into its
separator a, the vertices it shares with its parent, and its new vertices n, and each vertex
is new in exactly one clique. A sparse Hermitian matrix is stored as one block column, with
rows J and columns n, per clique. With children eliminated before parents, X = L Lᴴ has no
fill, and its block columns are [L_n; L_a]. Let S = X⁻¹ and S_aa = Rᴴ R for a lower triangular
R. Then S_JJ = Wᴴ W for the lower triangular matrix

    W = [L_n⁻¹, 0; -R L_a L_n⁻¹, R],  with W⁻¹ = V = [L_n, 0; L_a, R⁻¹]

All the oracles are products with these blocks. Their condition numbers are at most the square
root of that of X, since R is a triangular factor of the columns a of the parent's W.

The barrier's conjugate at the elements of S in the pattern is, up to a constant, the sum
over cliques of logdet(S_aa) - logdet(S_JJ). Its Hessian is H⁻¹, for the Hessian H at X, so
for a sparse T

    ⟨T, H⁻¹ T⟩ = Σ (‖Vᴴ T_JJ V‖² - ‖R⁻ᴴ T_aa R⁻¹‖²)

The subtracted term is the squared norm of the (a, a) block of Vᴴ T_JJ V, so the map from T
to the block columns N = (Vᴴ T_JJ V)[:, n] is a square root of H⁻¹, for the inner product of
sparse Hermitian matrices, in which N_a counts twice. If H = Aᴴ A, this map is A⁻ᴴ. The four
functions below apply A and Aᴴ, whose products with sparse matrices give H, and their inverses,
each in one pass over the tree. They skip the cliques where all of the matrices are zero.
=#

"""
$(TYPEDEF)

Implementation for the sparse positive semidefinite cone [`PosSemidefTriSparse`](@ref) with
a chordal sparsity pattern: one for which, after some reordering of the rows and columns, the
Cholesky factorization of a matrix with the pattern has no other nonzeros. With other patterns,
the cone throws an error; see [`chordal_extension`](@ref).
"""
struct PSDSparseChordal <: PSDSparseImpl end

# a maximal clique, with its new vertices first and then its separator
mutable struct PSDSparseClique{R <: RealOrComplex}
    const parent::Int # zero for a root
    const sep_idxs::Vector{Int} # rows of the parent clique that hold the separator
    # index in the svec, row and column in the block column, and whether conjugated, for each
    # element of the pattern
    const entries::Vector{Tuple{Int, Int, Int, Bool}}
    const V::Matrix{R}
    const W::Matrix{R}
    const front::Vector{R} # see `blocks`
    # workspace with the rows of the parent clique and the columns of the separator
    const Q::Matrix{R}
    cols::UInt8 # bit c is set if the front holds column c of the block, see `front_idx`
end

mutable struct PSDSparseChordalCache{T <: Real, R <: RealOrComplex{T}} <:
               PSDSparseCache{T, R}
    cliques::Vector{PSDSparseClique{R}} # each after its parent
    clique_rows::Vector{Vector{Int}} # J, as positions in the elimination order
    position::Vector{Int} # of each vertex in the elimination order
    work::Vector{R} # shared workspace, large enough for any clique's Q and block column
    PSDSparseChordalCache{T, R}() where {T <: Real, R <: RealOrComplex{T}} = new{T, R}()
end

# number of columns to which the maps are applied together, at most the bits of a clique's
# `cols`. For small cliques, most of the time is the overhead of the calls to BLAS, so 8 columns
# take about as long as 2, and more columns gain little
const PSD_SPARSE_BLOCK = 8

# the position of column c among those that a front holds, or zero if it does not hold it
front_idx(cols::UInt8, c::Int) = (isodd(cols >> (c - 1)) ? count_ones(cols << (8 - c)) : 0)

# the cone's cache field has an abstract type
function get_cache(cone::PosSemidefTriSparse{PSDSparseChordal, T, R}) where {T, R}
    return cone.cache::PSDSparseChordalCache{T, R}
end

# maximum cardinality search ("An introduction to chordal graphs and clique trees" (1993) by
# Blair & Peyton): number the vertices from last to first, choosing a vertex with the most
# numbered neighbors. For a chordal pattern, these neighbors are all of the latest clique,
# which gains the vertex, or a part of an earlier clique, the parent of a new clique.
# Returns each vertex's position in the elimination order, the clique in which each position is
# new, and for each maximal clique its sorted positions, its parent, and the rows of the parent
# that hold its separator
function clique_tree(side::Int, row_idxs::Vector{Int}, col_idxs::Vector{Int})
    neighbors = [Int[] for _ in 1:side]
    for (i, j) in zip(row_idxs, col_idxs)
        i == j && continue
        push!(neighbors[i], j)
        push!(neighbors[j], i)
    end

    position = zeros(Int, side)
    owner = zeros(Int, side) # clique in which each position is new
    cliques = Vector{Int}[]
    parents = Int[]
    separators = Vector{Int}[]
    counts = zeros(Int, side) # numbered neighbors of each vertex, or negative if numbered
    for pos in side:-1:1
        v = argmax(counts)
        counts[v] = -side
        counts[neighbors[v]] .+= 1

        sep = sort!([position[w] for w in neighbors[v] if !iszero(position[w])])
        if !isempty(cliques) && sep == cliques[end]
            pushfirst!(cliques[end], pos)
        else
            parent = (isempty(sep) ? 0 : owner[first(sep)])
            sep_idxs = (iszero(parent) ? Int[] : indexin(sep, cliques[parent]))
            k = findfirst(isnothing, sep_idxs)
            if !isnothing(k)
                # two neighbors of v that are not neighbors of each other
                (j, i) = minmax(indexin((first(sep), sep[k]), position)...)
                throw(
                    ArgumentError(
                        "PSDSparseChordal needs a chordal sparsity pattern, but the element " *
                        "($i, $j) is missing, for example, although $i and $j both have " *
                        "elements with $v. `Cones.chordal_extension` gives the elements to " *
                        "add, and its docstring how to set them. Other implementations, such " *
                        "as PSDSparseDense, accept any pattern",
                    ),
                )
            end
            push!(cliques, pushfirst!(sep, pos))
            push!(parents, parent)
            push!(separators, sep_idxs)
        end

        position[v] = pos
        owner[pos] = length(cliques)
    end
    return (position, owner, cliques, parents, separators)
end

function setup_extra_data!(
    cone::PosSemidefTriSparse{PSDSparseChordal, T, R},
) where {T <: Real, R <: RealOrComplex{T}}
    (position, owner, clique_rows, parents, separators) =
        clique_tree(cone.side, cone.row_idxs, cone.col_idxs)

    cone.cache = cache = PSDSparseChordalCache{T, R}()
    cache.position = position
    cache.clique_rows = clique_rows
    cache.cliques = map(clique_rows, parents, separators) do J, parent, sep_idxs
        s = length(J)
        a = length(sep_idxs)
        s_par = (iszero(parent) ? 0 : length(clique_rows[parent]))
        return PSDSparseClique{R}(
            parent,
            sep_idxs,
            Tuple{Int, Int, Int, Bool}[],
            zeros(R, s, s), # V
            zeros(R, s, s), # W
            zeros(R, s^2 * PSD_SPARSE_BLOCK), # front
            zeros(R, s_par, a), # Q
            0x01, # cols
        )
    end

    block_size =
        maximum(clique -> prod(num_rows_cols(clique)), cache.cliques) * PSD_SPARSE_BLOCK
    cache.work =
        zeros(R, max(block_size, maximum(clique -> length(clique.Q), cache.cliques)))

    idx = 1
    for (i, j) in zip(cone.row_idxs, cone.col_idxs)
        # the vertex that is eliminated first gives the block column
        (col, row) = minmax(position[i], position[j])
        J = clique_rows[owner[col]]
        entry = (idx, searchsortedfirst(J, row), col - J[1] + 1, position[i] < position[j])
        push!(cache.cliques[owner[col]].entries, entry)
        idx += (i == j || R <: Real ? 1 : 2)
    end

    return cone
end

use_sqrt_hess_oracles(::Int, ::PosSemidefTriSparse{PSDSparseChordal}) = true

# numbers of rows J and columns n of the block column
function num_rows_cols(clique::PSDSparseClique)
    s = size(clique.V, 1)
    return (s, s - length(clique.sep_idxs))
end

# L_n, L_a and R
function factors(clique::PSDSparseClique)
    (s, n) = num_rows_cols(clique)
    return @views (
        LowerTriangular(clique.V[1:n, 1:n]),
        clique.V[(n + 1):s, 1:n],
        LowerTriangular(clique.W[(n + 1):s, (n + 1):s]),
    )
end

# the front holds a matrix indexed by J for each of k columns, as an array F[i, q, j] for the
# element (i, j) of the q-th column in it, so a product with all of them is one matrix
# product: from the left with s x (k s), from the right with (s k) x s. Returns F, its block
# column B for the right, B_n and B_a for the left, and the rest U of F for the right
function blocks(clique::PSDSparseClique)
    (s, n) = num_rows_cols(clique)
    k = count_ones(clique.cols)
    F = reshape(view(clique.front, 1:(s * k * s)), s, k, s)
    B = reshape(view(clique.front, 1:(s * k * n)), s * k, n)
    U = reshape(view(clique.front, (s * k * n + 1):(s * k * s)), s * k, s - n)
    B_left = reshape(B, s, k * n)
    return @views (F, B, B_left[1:n, :], B_left[(n + 1):s, :], U)
end

# the front of one column as a matrix, or for q = 2 a workspace of the same size after it
function front_matrix(clique::PSDSparseClique, q::Int = 1)
    s = size(clique.V, 1)
    return reshape(view(clique.front, ((q - 1) * s ^ 2 + 1):(q * s ^ 2)), s, s)
end

# a workspace of the size of the block columns, for the right and for the left
function block_work(work::Vector, clique::PSDSparseClique)
    (s, n) = num_rows_cols(clique)
    k = count_ones(clique.cols)
    P = reshape(view(work, 1:(s * k * n)), s * k, n)
    return (P, reshape(P, s, k * n))
end

# set the cliques' `cols` to the columns of an array of svecs for which the block column has
# nonzeros, or to all the columns
function find_cols!(
    cone::PosSemidefTriSparse{PSDSparseChordal, T, R},
    arr::AbstractVecOrMat{T},
    cols::UnitRange{Int},
    skip::Bool,
) where {T <: Real, R <: RealOrComplex{T}}
    @assert size(arr, 1) == cone.dim
    cliques = get_cache(cone).cliques
    for clique in cliques
        clique.cols = 0
        for (c, col) in enumerate(cols)
            vec = view(arr, :, col)
            nonzero(entry) = @inbounds begin
                !iszero(get_svec(R, vec, entry[1], entry[2] == entry[3], cone.rt2)[1])
            end
            (!skip || any(nonzero, clique.entries)) && (clique.cols |= 0x01 << (c - 1))
        end
    end
    return cliques
end

# set the blocks (J, n) and (n, J) of a front from columns of an array of svecs
function load_block!(
    clique::PSDSparseClique{R},
    arr::AbstractVecOrMat{T},
    cols::UnitRange{Int},
    rt2::T,
) where {T <: Real, R <: RealOrComplex{T}}
    F = blocks(clique)[1]
    @inbounds for (c, col) in enumerate(cols)
        q = front_idx(clique.cols, c)
        iszero(q) && continue
        vec = view(arr, :, col)
        for (idx, i, j, conjugated) in clique.entries
            (x, _) = get_svec(R, vec, idx, i == j, rt2)
            x = (conjugated ? conj(x) : x)
            F[i, q, j] = x
            F[j, q, i] = conj(x)
        end
    end
    return
end

# for a pass over the children first: set the block columns, and the updates to zero. With
# `skip`, a front holds only the columns with nonzeros in its block column or a descendant's
function load_upward!(
    cone::PosSemidefTriSparse{PSDSparseChordal, T},
    arr::AbstractVecOrMat{T},
    cols::UnitRange{Int} = 1:1;
    skip::Bool = false,
) where {T <: Real}
    cliques = find_cols!(cone, arr, cols, skip)
    for clique in Iterators.reverse(cliques)
        iszero(clique.parent) || (cliques[clique.parent].cols |= clique.cols)
        fill!(blocks(clique)[5], 0)
        load_block!(clique, arr, cols, cone.rt2)
    end
    return cliques
end

# set the fronts to the cliques' submatrices of sparse matrices. With `skip`, a front holds only
# the columns for which the submatrix has nonzeros
function load_submatrices!(
    cone::PosSemidefTriSparse{PSDSparseChordal, T},
    arr::AbstractVecOrMat{T},
    cols::UnitRange{Int} = 1:1;
    skip::Bool = false,
) where {T <: Real}
    cliques = find_cols!(cone, arr, cols, skip)
    for clique in cliques
        if skip && !iszero(clique.parent)
            parent = cliques[clique.parent]
            F_par = blocks(parent)[1]
            idxs = clique.sep_idxs
            for c in 1:PSD_SPARSE_BLOCK
                q = front_idx(parent.cols, c)
                (iszero(q) || front_idx(clique.cols, c) > 0) && continue
                nonzero = any(!iszero(F_par[i, q, j]) for j in idxs for i in idxs if i >= j)
                nonzero && (clique.cols |= 0x01 << (c - 1))
            end
        end
        load_block!(clique, arr, cols, cone.rt2)
        copy_from_parent!(cliques, clique)
    end
    return cliques
end

# set columns of an array of svecs from the block columns
function store_blocks!(
    arr::AbstractVecOrMat{T},
    cone::PosSemidefTriSparse{PSDSparseChordal, T, R},
    cols::UnitRange{Int} = 1:1,
) where {T <: Real, R <: RealOrComplex{T}}
    @assert size(arr, 1) == cone.dim
    for clique in get_cache(cone).cliques
        F = blocks(clique)[1]
        @inbounds for (c, col) in enumerate(cols)
            vec = view(arr, :, col)
            q = front_idx(clique.cols, c)
            for (idx, i, j, conjugated) in clique.entries
                x = (iszero(q) ? zero(R) : F[i, q, j])
                set_svec!(vec, conjugated ? conj(x) : x, idx, i == j, cone.rt2)
            end
        end
    end
    return arr
end

# add F_aa + F_aaᴴ, for the front F of a clique, to its parent's front, which keeps the same
# form in its own block (a, a). The parent has all of the clique's columns
function add_to_parent!(cliques::Vector{<:PSDSparseClique}, clique::PSDSparseClique)
    iszero(clique.parent) && return
    parent = cliques[clique.parent]
    F = blocks(clique)[1]
    F_par = blocks(parent)[1]
    (n, n_par) = (num_rows_cols(clique)[2], num_rows_cols(parent)[2])
    idxs = clique.sep_idxs
    @inbounds for c in 1:PSD_SPARSE_BLOCK
        q = front_idx(clique.cols, c)
        iszero(q) && continue
        q_par = front_idx(parent.cols, c)
        for (j, j_par) in enumerate(idxs)
            if j_par <= n_par
                for (i, i_par) in enumerate(idxs)
                    F_par[i_par, q_par, j_par] +=
                        F[n + i, q, n + j] + conj(F[n + j, q, n + i])
                end
            else
                for (i, i_par) in enumerate(idxs)
                    F_par[i_par, q_par, j_par] += F[n + i, q, n + j]
                end
            end
        end
    end
    return
end

# set the block (a, a) of a clique's front from its parent's front, where it is zero for the
# columns that the parent does not have
function copy_from_parent!(cliques::Vector{<:PSDSparseClique}, clique::PSDSparseClique)
    iszero(clique.parent) && return
    parent = cliques[clique.parent]
    F = blocks(clique)[1]
    F_par = blocks(parent)[1]
    n = num_rows_cols(clique)[2]
    idxs = clique.sep_idxs
    @inbounds for c in 1:PSD_SPARSE_BLOCK
        q = front_idx(clique.cols, c)
        iszero(q) && continue
        q_par = front_idx(parent.cols, c)
        for (j, j_par) in enumerate(idxs), i in j:length(idxs)
            x = (iszero(q_par) ? zero(eltype(F)) : F_par[idxs[i], q_par, j_par])
            F[n + i, q, n + j] = x
            F[n + j, q, n + i] = conj(x)
        end
    end
    return
end

# add to the first rows of the block column the adjoint of the block row, and scale
function add_adjoint!(clique::PSDSparseClique, num_rows::Int, scale::Real)
    F = blocks(clique)[1]
    @inbounds for j in 1:num_rows_cols(clique)[2], q in axes(F, 2), i in j:num_rows
        x = (F[i, q, j] + conj(F[j, q, i])) * scale
        F[i, q, j] = x
        F[j, q, i] = conj(x)
    end
    return
end

function update_feas(cone::PosSemidefTriSparse{PSDSparseChordal, T}) where {T <: Real}
    @assert !cone.feas_updated
    cone.feas_updated = true
    cone.is_feas = false

    cliques = load_upward!(cone, cone.point)
    for clique in Iterators.reverse(cliques)
        (L_n, L_a, _) = factors(clique)
        (_, B, _, _, U) = blocks(clique)
        copyto!(view(clique.V, :, axes(B, 2)), B)
        isposdef(cholesky!(Hermitian(parent(L_n), :L), check = false)) || return false
        tril!(parent(L_n))
        rdiv!(L_a, L_n')
        @views mul!(U[(end - size(L_a, 1) + 1):end, :], L_a, L_a', -inv(T(2)), true)
        add_to_parent!(cliques, clique)
    end

    cone.is_feas = true
    return true
end

# the dual cone's matrices have a positive definite completion if and only if their clique
# submatrices are positive definite
function is_dual_feas(cone::PosSemidefTriSparse{PSDSparseChordal})
    return all(load_submatrices!(cone, cone.dual_point)) do clique
        return isposdef(cholesky!(Hermitian(front_matrix(clique), :L), check = false))
    end
end

# for Q, the columns idxs of a lower triangular matrix, apply Householder reflections so that
# the last rows are lower triangular and the others are zero. The reflection for column k, from
# the last to the first, zeros the rows from idxs[k] to the pivot, which are few if a separator
# is most of the parent clique
function reduce_to_lower!(Q::Matrix, idxs::Vector{Int})
    (s, a) = size(Q)
    @inbounds for k in a:-1:1
        rows = idxs[k]:(s - a + k)
        length(rows) == 1 && continue
        v = view(Q, rows, k)
        (x, v_norm) = (v[end], norm(v))
        pivot = (iszero(x) ? one(x) : x / abs(x)) * v_norm
        v[end] += pivot
        for j in 1:(k - 1)
            c = zero(x)
            @simd for i in rows
                c += conj(Q[i, k]) * Q[i, j]
            end
            c /= v_norm * abs(v[end])
            @simd for i in rows
                Q[i, j] -= c * Q[i, k]
            end
        end
        fill!(v, 0)
        v[end] = -pivot
    end
    return
end

function update_grad(cone::PosSemidefTriSparse{PSDSparseChordal})
    @assert is_feas(cone)
    cliques = get_cache(cone).cliques

    for clique in cliques
        (; V, W, Q) = clique
        (L_n, L_a, R) = factors(clique)
        (s, n) = num_rows_cols(clique)
        @views (W_n, W_a, R_inv) = (W[1:n, 1:n], W[(n + 1):s, 1:n], V[(n + 1):s, (n + 1):s])
        copyto!(W_n, I)
        ldiv!(L_n, W_n)
        if !iszero(clique.parent)
            # S_aa is a submatrix of the parent's S_JJ = Wᴴ W
            copyto!(Q, view(cliques[clique.parent].W, :, clique.sep_idxs))
            reduce_to_lower!(Q, clique.sep_idxs)
            copyto!(parent(R), LowerTriangular(@view Q[(end - s + n + 1):end, :]))
            copyto!(R_inv, I)
            ldiv!(R, R_inv)
            mul!(W_a, L_a, W_n, -1, false)
            lmul!(R, W_a)
        end
        clique.cols = 0x01
        mul!(blocks(clique)[2], W', view(W, :, 1:n))
    end

    store_blocks!(cone.grad, cone)
    cone.grad .*= -1

    cone.grad_updated = true
    return cone.grad
end

# the dense inverse S, from S_xn = -S_xa L_a L_n⁻¹ for all vertices x in earlier cliques
function inv_matrix(cone::PosSemidefTriSparse{PSDSparseChordal, T, R}) where {T, R}
    @assert cone.grad_updated
    cache = get_cache(cone)
    S = zeros(R, cone.side, cone.side)
    for (clique, J) in zip(cache.cliques, cache.clique_rows)
        (L_n, L_a, _) = factors(clique)
        n = size(L_n, 1)
        (new, sep, prev) = (J[1:n], J[(n + 1):end], (J[n] + 1):(cone.side))
        W_new = view(clique.W, :, 1:n)
        S[new, new] = W_new' * W_new
        S[prev, new] = -S[prev, sep] * L_a / L_n
        S[new, prev] = S[prev, new]'
    end
    return S[cache.position, cache.position]
end

function update_inv_hess(cone::PosSemidefTriSparse{PSDSparseChordal})
    return update_inv_hess_from_prod(cone)
end

function hess_prod!(
    prod::AbstractVecOrMat,
    arr::AbstractVecOrMat,
    cone::PosSemidefTriSparse{PSDSparseChordal},
)
    return apply_maps!(prod, arr, cone) do cols
        cliques = load_upward!(cone, arr, cols)
        _hess_root!(cliques, get_cache(cone).work)
        return _hess_root_adj!(cliques, get_cache(cone).work)
    end
end

function inv_hess_prod!(
    prod::AbstractVecOrMat,
    arr::AbstractVecOrMat,
    cone::PosSemidefTriSparse{PSDSparseChordal},
)
    return apply_maps!(prod, arr, cone) do cols
        cliques = load_submatrices!(cone, arr, cols)
        _inv_hess_root!(cliques, get_cache(cone).work)
        return _inv_hess_root_adj!(cliques, get_cache(cone).work)
    end
end

function sqrt_hess_prod!(
    prod::AbstractVecOrMat,
    arr::AbstractVecOrMat,
    cone::PosSemidefTriSparse{PSDSparseChordal},
)
    return apply_maps!(prod, arr, cone) do cols
        return _hess_root!(load_upward!(cone, arr, cols; skip = true), get_cache(cone).work)
    end
end

function inv_sqrt_hess_prod!(
    prod::AbstractVecOrMat,
    arr::AbstractVecOrMat,
    cone::PosSemidefTriSparse{PSDSparseChordal},
)
    return apply_maps!(prod, arr, cone) do cols
        return _inv_hess_root!(
            load_submatrices!(cone, arr, cols; skip = true),
            get_cache(cone).work,
        )
    end
end

# load and apply maps to a few columns at a time
function apply_maps!(
    maps!::Function,
    prod::AbstractVecOrMat,
    arr::AbstractVecOrMat,
    cone::PosSemidefTriSparse{PSDSparseChordal},
)
    cone.grad_updated || update_grad(cone)
    for start in 1:PSD_SPARSE_BLOCK:size(arr, 2)
        cols = start:min(start + PSD_SPARSE_BLOCK - 1, size(arr, 2))
        maps!(cols)
        store_blocks!(prod, cone, cols)
    end
    return prod
end

# the squared norm of the root's product is never negative and takes one pass
function get_proxsqr(
    cone::PosSemidefTriSparse{PSDSparseChordal, T},
    irtmu::T,
    ::Bool,
) where {T <: Real}
    g = grad(cone)
    @. cone.vec1 = irtmu * cone.dual_point + g
    return sum(abs2, inv_sqrt_hess_prod!(cone.vec2, cone.vec1, cone))
end

# A, from D to N, children first. With D including the updates U of the children,
#     N_n = L_n⁻¹ D_n L_n⁻ᴴ,  N_a = R (E - L_a N_n / 2),  U = -E L_aᴴ - L_a Eᴴ
# for E = D_a L_n⁻ᴴ - L_a N_n / 2. The front keeps -E L_aᴴ
function _hess_root!(cliques::Vector{<:PSDSparseClique{R}}, work::Vector{R}) where {R}
    half = inv(real(R)(2))
    for clique in Iterators.reverse(cliques)
        iszero(clique.cols) && continue
        (L_n, L_a, R_a) = factors(clique)
        (_, B, B_n, B_a, U) = blocks(clique)
        rdiv!(B, L_n')
        ldiv!(L_n, B_n)
        add_adjoint!(clique, size(L_n, 1), half)
        P_a = view(block_work(work, clique)[2], axes(B_a)...)
        mul!(P_a, L_a, B_n, half, false)
        B_a .-= P_a
        mul!(U, B, L_a', -1, true)
        B_a .-= P_a
        lmul!(R_a, B_a)
        add_to_parent!(cliques, clique)
    end
    return
end

# Aᴴ, from N to T, parents first. With T_aa from the parent,
#     T_a = (E - T_aa L_a / 2) L_n⁻¹,  T_n = L_n⁻ᴴ (N_n - L_aᴴ E - Eᴴ L_a) L_n⁻¹
# for E = Rᴴ N_a - T_aa L_a / 2
function _hess_root_adj!(cliques::Vector{<:PSDSparseClique{R}}, work::Vector{R}) where {R}
    half = inv(real(R)(2))
    for clique in cliques
        (L_n, L_a, R_a) = factors(clique)
        (_, B, B_n, B_a, U) = blocks(clique)
        fill!(U, 0)
        copy_from_parent!(cliques, clique)
        lmul!(R_a', B_a)
        P = block_work(work, clique)[1]
        mul!(P, U, L_a, half, false)
        B .-= P
        mul!(B_n, L_a', B_a, -2, true) # its Hermitian part is taken below
        B .-= P
        ldiv!(L_n', B_n)
        rdiv!(B, L_n)
        add_adjoint!(clique, size(L_n, 1), half)
    end
    return
end

# A⁻ᴴ, from the submatrices T_JJ to N = Vᴴ (T_JJ V)[:, n]
function _inv_hess_root!(cliques::Vector{<:PSDSparseClique{R}}, work::Vector{R}) where {R}
    for clique in cliques
        iszero(clique.cols) && continue
        (s, n) = num_rows_cols(clique)
        (F, B, _, _, _) = blocks(clique)
        (P, P_left) = block_work(work, clique)
        mul!(P, reshape(F, :, s), view(clique.V, :, 1:n))
        mul!(reshape(B, s, :), clique.V', P_left)
        add_adjoint!(clique, n, inv(real(R)(2)))
    end
    return
end

# A⁻¹, from N to D, which is the sum over the cliques of E Lᴴ + L Eᴴ, padded by zeros, for
# E = V [N_n / 2; N_a] and L = V[:, n]. The fronts keep E Lᴴ
function _inv_hess_root_adj!(
    cliques::Vector{<:PSDSparseClique{R}},
    work::Vector{R},
) where {R}
    for clique in cliques
        (s, n) = num_rows_cols(clique)
        (F, B, B_n, _, _) = blocks(clique)
        (E, E_left) = block_work(work, clique)
        B_n ./= 2
        mul!(E_left, clique.V, reshape(B, s, :))
        mul!(reshape(F, :, s), E, view(clique.V, :, 1:n)')
        add_adjoint!(clique, s, true)
    end
    for clique in Iterators.reverse(cliques)
        add_to_parent!(cliques, clique)
    end
    return
end

# U, the elements of S D S D S in the pattern, for a direction D. Let N = _hess_root!(D),
# T = H D and Z = Vᴴ T_JJ V = [N_n N_aᴴ; N_a Z_aa], with Z_aa = R⁻ᴴ T_aa R⁻¹. The elements of S
# in the pattern determine X = Σ (S_JJ⁻¹ - S_aa⁻¹), over cliques, with each term padded by zeros.
# For X + t D, these elements are S - t T + t² U up to O(t³), so the terms in t² of this sum
# cancel:
#
#     H⁻¹ U = Σ (V Z² Vᴴ - R⁻¹ Z_aa² R⁻ᴴ)
#
# The separator term cancels Z_aa² in the block (a, a) of Z², which leaves N_a N_aᴴ there.
# This block moves to the parent: for the parent's V and W, Q = W[:, a] R⁻¹ has orthonormal
# columns, and R⁻¹ F R⁻ᴴ, padded by zeros, is V Q F Qᴴ Vᴴ for any F. So
# U = _hess_root_adj!((Z² + M)[:, n]), where M sums Q (N_a N_aᴴ + M_aa) Qᴴ over the children, for
# the child's N_a and M_aa. Also Z_aa = Qᴴ Z Q for the parent's Z.
#
# Passing these matrices by Q avoids R⁻¹ N_a N_aᴴ R⁻ᴴ and T_aa, in the original coordinates,
# where the conditioning of X amplifies the rounding errors. It costs of the order of |J|² |a|
# per child, for the parent's J, also for sparse directions
function dder3(cone::PosSemidefTriSparse{PSDSparseChordal}, dir::AbstractVector)
    cone.grad_updated || update_grad(cone)

    cliques = load_upward!(cone, dir)
    work = get_cache(cone).work
    _hess_root!(cliques, work)

    foreach(clique -> fill!(front_matrix(clique, 2), 0), cliques)
    for clique in Iterators.reverse(cliques)
        iszero(clique.parent) && continue
        parent = cliques[clique.parent]
        (s, n) = num_rows_cols(clique)
        N_a = view(front_matrix(clique), (n + 1):s, 1:n)
        M_aa = view(front_matrix(clique, 2), (n + 1):s, (n + 1):s)
        mul!(M_aa, N_a, N_a', true, true)
        Q = copyto!(clique.Q, view(parent.W, :, clique.sep_idxs))
        rdiv!(Q, factors(clique)[3])
        QM = mul!(reshape(view(work, 1:length(Q)), size(Q)), Q, M_aa)
        mul!(front_matrix(parent, 2), QM, Q', true, true)
    end

    # the fronts become Z, and the first columns of M become (Z² + M)[:, n]
    for clique in cliques
        (; Q) = clique
        (s, n) = num_rows_cols(clique)
        Z = front_matrix(clique)
        @views if !iszero(clique.parent)
            adjoint!(Z[1:n, (n + 1):end], Z[(n + 1):end, 1:n])
            ZQ = reshape(work[1:length(Q)], size(Q))
            mul!(ZQ, front_matrix(cliques[clique.parent]), Q)
            mul!(Z[(n + 1):end, (n + 1):end], Q', ZQ)
        end
        mul!(view(front_matrix(clique, 2), :, 1:n), Z, view(Z, :, 1:n), true, true)
    end
    foreach(cliques) do clique
        (s, n) = num_rows_cols(clique)
        return copyto!(clique.front, 1, clique.front, s^2 + 1, s * n)
    end
    _hess_root_adj!(cliques, work)
    return store_blocks!(cone.dder3, cone)
end
