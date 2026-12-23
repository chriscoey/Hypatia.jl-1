#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
NOTE the sparsity pattern need not be chordal here, so the inverse Hessian has no closed form

TODO
- improve efficiency of hessian calculations using structure
- use inbounds
- improve efficiency of frontal matrix scattering etc
- maybe allow passing more options to CHOLMOD
=#

import SparseArrays.CHOLMOD

"""
$(TYPEDEF)

CHOLMOD sparse Cholesky-based implementation for the sparse positive semidefinite
cone [`PosSemidefTriSparse`](@ref). Note only BLAS floating point types are
supported.
"""
struct PSDSparseCholmod <: PSDSparseImpl end

mutable struct PSDSparseCholmodCache{T <: BlasReal, R <: RealOrComplex{T}} <:
               PSDSparseCache{T, R}
    sparse_point::CHOLMOD.Sparse{R, Int}
    sparse_point_map::Vector{Int}
    symb_mat::CHOLMOD.Factor{R, Int}
    parents::Vector{Int}
    num_cols::Vector{Int}
    num_rows::Vector{Int}
    L_idxs::Vector{UnitRange{Int}}
    F_blocks::Vector{Matrix{R}}
    L_blocks::Vector{Matrix{R}}
    S_blocks::Vector{Matrix{R}}
    L_pr_blocks::Vector{Matrix{R}}
    S_pr_blocks::Vector{Matrix{R}}
    L_pr_pr_blocks::Vector{Matrix{R}}
    map_blocks::Vector{Tuple{Int, Int, Int, Bool, Bool}}
    temp_blocks::Vector{Matrix{R}}
    rel_idxs::Vector{Vector{Tuple{Int, Int}}}
    hess_root::Matrix{T} # see update_hess_fact
    PSDSparseCholmodCache{T, R}() where {T <: BlasReal, R <: RealOrComplex{T}} = new{T, R}()
end

# the cone's cache field has an abstract type
function get_cache(cone::PosSemidefTriSparse{PSDSparseCholmod, T, R}) where {T, R}
    return cone.cache::PSDSparseCholmodCache{T, R}
end

_unsafe_load(::Type{T}, ptr::Ptr, i) where {T} = unsafe_load(convert(Ptr{T}, ptr), i)

function setup_extra_data!(
    cone::PosSemidefTriSparse{PSDSparseCholmod, T, R},
) where {T <: BlasReal, R <: RealOrComplex{T}}
    cone.cache = cache = PSDSparseCholmodCache{T, R}()

    # setup symbolic factorization
    side = cone.side
    dim_R = length(cone.row_idxs)

    fake_point = [R(l) for l in 1:dim_R]
    sparse_point =
        cache.sparse_point = CHOLMOD.Sparse(
            Hermitian(sparse(cone.row_idxs, cone.col_idxs, fake_point, side, side), :L),
        )
    sparse_point_map = cache.sparse_point_map = zeros(Int, dim_R)
    sx_ptr = Ptr{R}(unsafe_load(sparse_point.ptr).x)
    for l in 1:dim_R
        sparse_point_map[Int(unsafe_load(sx_ptr, l))] = l
    end
    CHOLMOD.@cholmod_param supernodal = 2 begin
        cache.symb_mat = CHOLMOD.symbolic(sparse_point, postorder = true)
    end
    symb_mat = cache.symb_mat

    f = unsafe_load(pointer(symb_mat))
    @assert f.n == cone.side
    @assert f.is_super != 0
    num_super = Int(f.nsuper)
    supers = [_unsafe_load(Int, f.super, i) + 1 for i in 1:num_super]
    push!(supers, side + 1)
    fs = [_unsafe_load(Int, f.s, i) + 1 for i in 1:Int(f.ssize)]
    fpi = [_unsafe_load(Int, f.pi, i) + 1 for i in 1:num_super]
    push!(fpi, length(fs) + 1)
    fpx = [_unsafe_load(Int, f.px, i) + 1 for i in 1:num_super]

    # construct super_map
    # super_map[k] = s if column k is in supernode s
    super_map = zeros(Int, side)
    for s in 1:num_super, k in supers[s]:(supers[s + 1] - 1)
        super_map[k] = s
    end

    # construct supernode tree
    parents = cache.parents = zeros(Int, num_super)
    for k in 1:num_super
        nn = supers[k + 1] - supers[k] # n cols
        nj = fpi[k + 1] - fpi[k] # n rows
        na = nj - nn # n rows below tri
        @assert nn >= 0
        @assert nj >= 0
        @assert na >= 0

        if !iszero(na)
            kparloc = fs[fpi[k] + nn]
            kparent = super_map[kparloc]
            @assert supers[kparent] <= kparloc < supers[kparent + 1]
            parents[k] = kparent
        end
    end
    num_cols = cache.num_cols = Vector{Int}(undef, num_super)
    num_rows = cache.num_rows = Vector{Int}(undef, num_super)
    L_idxs = cache.L_idxs = Vector{UnitRange{Int}}(undef, num_super)
    J_rows = Vector{Vector{Int}}(undef, num_super)
    F_blocks = cache.F_blocks = Vector{Matrix{R}}(undef, num_super)
    L_blocks = cache.L_blocks = Vector{Matrix{R}}(undef, num_super)
    L_pr_blocks = cache.L_pr_blocks = Vector{Matrix{R}}(undef, num_super)
    L_pr_pr_blocks = cache.L_pr_pr_blocks = Vector{Matrix{R}}(undef, num_super)
    S_blocks = cache.S_blocks = Vector{Matrix{R}}(undef, num_super)
    S_pr_blocks = cache.S_pr_blocks = Vector{Matrix{R}}(undef, num_super)
    temp_blocks = cache.temp_blocks = Vector{Matrix{R}}(undef, num_super)
    rel_idxs = cache.rel_idxs = [Tuple{Int, Int}[] for k in 1:num_super]
    for k in reverse(1:num_super)
        num_col = num_cols[k] = supers[k + 1] - supers[k]
        num_row = num_rows[k] = fpi[k + 1] - fpi[k] # n rows
        @assert 0 < num_col <= num_row

        J_k = J_rows[k] = fs[fpi[k]:(fpi[k + 1] - 1)]
        @assert length(J_k) == num_row

        L_idxs[k] = fpx[k] - 1 .+ (1:(num_row * num_col))

        F_blocks[k] = zeros(R, num_row, num_row)
        num_below = num_row - num_col
        L_blocks[k] = zeros(R, num_row, num_col)
        L_pr_blocks[k] = zeros(R, num_row, num_col)
        L_pr_pr_blocks[k] = zeros(R, num_row, num_col)
        S_blocks[k] = zeros(R, num_below, num_below)
        S_pr_blocks[k] = zeros(R, num_below, num_below)
        temp_blocks[k] = zeros(R, num_row, num_col)

        if num_row > num_col
            # setup relative indices in frontal matrix
            rel_idx = rel_idxs[k]
            k_par = parents[k]
            I_k = J_k[(num_col + 1):end]
            for (idx_i, i) in enumerate(I_k), (idx_j, j) in enumerate(J_rows[k_par])
                if i == j
                    push!(rel_idx, (idx_i, idx_j))
                end
            end
        end
    end

    iperm = invperm(symb_mat.p)
    map_blocks = cache.map_blocks = Vector{Tuple{Int, Int, Int, Bool, Bool}}(undef, dim_R)
    for i in 1:dim_R
        row = iperm[cone.row_idxs[i]]
        col = iperm[cone.col_idxs[i]]
        if row < col
            (row, col) = (col, row)
            swapped = true
        else
            swapped = false
        end
        super = super_map[col]
        J = J_rows[super]
        row_idx = findfirst(r -> r == row, J)
        col_idx = col - supers[super] + 1
        map_blocks[i] = (super, row_idx, col_idx, row != col, swapped)
    end

    return
end

function update_feas(
    cone::PosSemidefTriSparse{PSDSparseCholmod, T, R},
) where {T <: BlasReal, R <: RealOrComplex{T}}
    @assert !cone.feas_updated
    point = cone.point
    cache = get_cache(cone)
    sparse_point = cache.sparse_point

    # svec scale point and copy directly to CHOLDMOD Sparse data structure
    sx_ptr = Ptr{R}(unsafe_load(sparse_point.ptr).x)
    idx = 1
    @inbounds for (i, j, s_idx) in zip(cone.row_idxs, cone.col_idxs, cache.sparse_point_map)
        (x, idx) = get_svec(R, point, idx, i == j, cone.rt2)
        unsafe_store!(sx_ptr, x, s_idx)
    end

    # update numeric factorization
    CHOLMOD.@cholmod_param supernodal = 2 begin
        cone.is_feas =
            isposdef(CHOLMOD.cholesky!(cache.symb_mat, sparse_point; check = false))
    end

    cone.feas_updated = true
    return cone.is_feas
end

function update_grad(
    cone::PosSemidefTriSparse{PSDSparseCholmod, T, R},
) where {T <: BlasReal, R <: RealOrComplex{T}}
    @assert cone.is_feas
    cache = get_cache(cone)
    num_cols = cache.num_cols
    num_rows = cache.num_rows

    # update L blocks from CHOLMOD numerical factorization
    lx_ptr = Ptr{R}(unsafe_load(pointer(cache.symb_mat)).x)
    @inbounds for k in 1:length(num_cols)
        L_block = cache.L_blocks[k]
        for (l, lx_idx) in enumerate(cache.L_idxs[k])
            L_block[l] = unsafe_load(lx_ptr, lx_idx)
        end
    end

    # build inv blocks
    @inbounds for k in reverse(1:length(num_cols))
        num_col = num_cols[k]
        num_row = num_rows[k]
        idxs_n = 1:num_col
        F_block = cache.F_blocks[k]
        L_block = cache.L_blocks[k]

        @views L_n = L_block[idxs_n, :]
        @views F_nn = F_block[idxs_n, idxs_n]
        copyto!(F_nn, L_n)
        LAPACK.potri!('L', F_nn)

        if num_row > num_col
            idxs_a = (num_col + 1):num_row
            @views F_aa = Hermitian(F_block[idxs_a, idxs_a], :L)
            @views F_an = F_block[idxs_a, idxs_n]
            @views L_a = rdiv!(L_block[idxs_a, :], LowerTriangular(L_n))

            F_aa.data .= 0
            F_par = Hermitian(cache.F_blocks[cache.parents[k]], :L)
            rel_idx = cache.rel_idxs[k]
            for (i, j) in rel_idx, (i2, j2) in rel_idx # TODO only lower tri
                F_aa.data[i, i2] = F_par[j, j2]
            end

            mul!(F_an, F_aa, L_a, -1, false)
            mul!(F_nn, F_an', L_a, -1, true)

            copyto!(cache.S_blocks[k], F_aa.data) # use in Hessian calculations
        end

        @views copyto!(cache.temp_blocks[k], F_block[:, idxs_n])
    end

    smat_to_svec_sparse!(cone.grad, cache.temp_blocks, cone)
    cone.grad .*= -1

    cone.grad_updated = true
    return cone.grad
end

function inv_matrix(cone::PosSemidefTriSparse{PSDSparseCholmod, T, R}) where {T, R}
    inv_mat = get_cache(cone).symb_mat \ Matrix{R}(I, cone.side, cone.side)
    hermitianpart!(inv_mat)
    return inv_mat
end

function hess_prod!(
    prod::AbstractVecOrMat,
    arr::AbstractVecOrMat,
    cone::PosSemidefTriSparse{PSDSparseCholmod},
)
    cone.grad_updated || update_grad(cone)
    temp_blocks = get_cache(cone).temp_blocks

    for i in 1:size(arr, 2)
        svec_to_smat_sparse!(temp_blocks, view(arr, :, i), cone)
        _hess_step1(cone)
        _hess_step2(cone, false)
        _hess_step3(cone)
        smat_to_svec_sparse!(view(prod, :, i), temp_blocks, cone)
    end

    return prod
end

# The condition number of the Hessian H is about the square of that of the point, so near the
# boundary the Cholesky factorization of H fails or is inaccurate. H also has a root in closed
# form, in which the condition number is not squared: for a direction D, let B_n and B_a be the
# rows of a block column of the linearized factorization (see _hess_step1). Then, with
# S_aa = Rᴴ R, the sum over block columns
#
#     ⟨D, H D⟩ = Σ (‖L_n⁻¹ B_n L_n⁻ᴴ‖² + 2 ‖R B_a L_n⁻ᴴ‖²)
#
# is the squared norm of A vec(D). A has a row for each element of L, so more rows than columns
# if there is fill, and its QR factorization gives a square root U = Qᴴ A with H = Uᴴ U
function update_hess_fact(
    cone::PosSemidefTriSparse{PSDSparseCholmod, T, R},
) where {T <: BlasReal, R <: RealOrComplex{T}}
    cone.hess_fact_updated && return issuccess(cone.hess_fact)
    cone.grad_updated || update_grad(cone)
    cache = get_cache(cone)
    (; num_cols, num_rows, L_blocks, S_blocks, temp_blocks) = cache
    rt2 = cone.rt2
    if !isdefined(cache, :hess_root)
        num_A_rows = sum(zip(num_cols, num_rows)) do (n, s)
            return svec_length(R, n) + n * (s - n) * (R <: Complex ? 2 : 1)
        end
        cache.hess_root = zeros(T, num_A_rows, cone.dim)
    end
    A = cache.hess_root

    S_facts = [cholesky(Hermitian(S, :L), check = false) for S in S_blocks]
    info = (all(issuccess, S_facts) ? 0 : 1)
    e = zeros(T, cone.dim)
    for j in 1:(iszero(info) ? cone.dim : 0)
        e[j] = 1
        svec_to_smat_sparse!(temp_blocks, e, cone)
        e[j] = 0
        _hess_step1(cone)
        idx = 0
        for (k, B) in enumerate(temp_blocks)
            n = num_cols[k]
            @views (B_n, B_a) = (B[1:n, :], B[(n + 1):end, :])
            L_n = LowerTriangular(view(L_blocks[k], 1:n, :))
            copytri!(B_n, 'L', true)
            ldiv!(L_n, B_n)
            rdiv!(B, L_n')
            hermitianpart!(B_n)
            len = svec_length(R, n)
            smat_to_svec!(view(A, idx .+ (1:len), j), B_n, rt2)
            idx += len
            lmul!(S_facts[k].U, B_a)
            for x in B_a, y in (R <: Complex ? reim(x) : x)
                idx += 1
                A[idx, j] = rt2 * y
            end
        end
    end

    U = view(qr!(A).factors, 1:(cone.dim), :)
    cone.hess_fact = Cholesky(Matrix(U), 'U', info)
    cone.hess_fact_updated = true
    return issuccess(cone.hess_fact)
end

function _hess_step1(cone::PosSemidefTriSparse{PSDSparseCholmod})
    @assert cone.grad_updated
    cache = get_cache(cone)
    temp_blocks = cache.temp_blocks

    @inbounds for k in eachindex(cache.num_cols)
        num_col = cache.num_cols[k]
        num_row = cache.num_rows[k]
        idxs_n = 1:num_col
        idxs_a = (num_col + 1):num_row
        F_block = cache.F_blocks[k]
        temp_block = temp_blocks[k]

        @views F_block[idxs_a, idxs_a] .= 0
        @views F_block[:, idxs_n] .= temp_block
    end

    @inbounds for k in eachindex(cache.num_cols)
        num_col = cache.num_cols[k]
        num_row = cache.num_rows[k]
        idxs_n = 1:num_col
        F_block = cache.F_blocks[k]
        temp_block = temp_blocks[k]

        if num_row > num_col
            outer_L_prod(cone, k)
            idxs_a = (num_col + 1):num_row
            @views F_aa = Hermitian(F_block[idxs_a, idxs_a], :L)

            F_par = cache.F_blocks[cache.parents[k]]
            rel_idx = cache.rel_idxs[k]
            for (i, j) in rel_idx, (i2, j2) in rel_idx # TODO only lower tri
                F_par[j, j2] += F_aa[i, i2]
            end
        end

        @views copyto!(temp_block, F_block[:, idxs_n])
    end

    return temp_blocks
end

function _hess_step2(cone::PosSemidefTriSparse{PSDSparseCholmod}, save_L_pr::Bool)
    cache = get_cache(cone)
    temp_blocks = cache.temp_blocks

    @inbounds for k in eachindex(cache.num_cols)
        num_col = cache.num_cols[k]
        num_row = cache.num_rows[k]
        idxs_n = 1:num_col
        temp_block = temp_blocks[k]
        L_pr_block = cache.L_pr_blocks[k]

        @views temp_block_n = temp_block[idxs_n, :]
        copytri!(temp_block_n, 'L', true)
        @views L_n = LowerTriangular(cache.L_blocks[k][idxs_n, :])
        if save_L_pr
            @views copyto!(L_pr_block[idxs_n, :], temp_block_n)
        end
        ldiv!(L_n, temp_block_n)
        ldiv!(L_n', temp_block_n)
        rdiv!(temp_block, L_n')
        rdiv!(temp_block, L_n)
        # later steps read only the lower triangle, which turns the skew part of the
        # rounding error into an error up to cond(L_n L_n') times larger in the local norm
        hermitianpart!(temp_block_n)

        if num_row > num_col
            idxs_a = (num_col + 1):num_row
            @views temp_block_a = temp_block[idxs_a, :]
            if save_L_pr
                @views copyto!(L_pr_block[idxs_a, :], temp_block_a)
            end
            @views F_an = cache.F_blocks[k][idxs_a, idxs_n]
            mul!(F_an, Hermitian(cache.S_blocks[k], :L), temp_block_a)
            copyto!(temp_block_a, F_an)
        end
    end

    return temp_blocks
end

function _hess_step3(cone::PosSemidefTriSparse{PSDSparseCholmod})
    cache = get_cache(cone)
    temp_blocks = cache.temp_blocks

    @inbounds for k in reverse(1:length(cache.num_cols))
        num_col = cache.num_cols[k]
        num_row = cache.num_rows[k]
        idxs_n = 1:num_col
        F_block = cache.F_blocks[k]
        temp_block = temp_blocks[k]
        @. @views F_block[:, idxs_n] = temp_block
        if num_row > num_col
            idxs_a = (num_col + 1):num_row
            @views L_a = cache.L_blocks[k][idxs_a, :]
            @views F_aa = Hermitian(F_block[idxs_a, idxs_a], :L)
            @views F_an = F_block[idxs_a, idxs_n]
            @views F_nn = Hermitian(F_block[idxs_n, idxs_n], :L)
            F_aa.data .= 0
            F_par = Hermitian(cache.F_blocks[cache.parents[k]], :L)
            rel_idx = cache.rel_idxs[k]
            for (i, j) in rel_idx, (i2, j2) in rel_idx # TODO only lower tri
                F_aa.data[i, i2] = F_par[j, j2]
            end
            mul!(F_nn.data, F_an', L_a, -1, true)
            mul!(F_an, F_aa, L_a, -1, true)
            mul!(F_nn.data, L_a', F_an, -1, true)
        end
        @views copyto!(temp_block, F_block[:, idxs_n])
    end

    return temp_blocks
end

function outer_L_prod(cone::PosSemidefTriSparse{PSDSparseCholmod}, k::Int)
    cache = get_cache(cone)

    num_col = cache.num_cols[k]
    num_row = cache.num_rows[k]
    idxs_n = 1:num_col
    F_block = cache.F_blocks[k]
    idxs_a = (num_col + 1):num_row
    @views L_a = cache.L_blocks[k][idxs_a, :]
    @views F_aa = Hermitian(F_block[idxs_a, idxs_a], :L)
    @views F_an = F_block[idxs_a, idxs_n]
    @views F_nn = Hermitian(F_block[idxs_n, idxs_n], :L)
    mul!(F_aa.data, L_a, F_an', -1, true)
    mul!(F_an, L_a, F_nn, -1, true)
    mul!(F_aa.data, F_an, L_a', -1, true)

    return F_block
end

function dder3(cone::PosSemidefTriSparse{PSDSparseCholmod}, dir::AbstractVector)
    @assert cone.grad_updated
    cache = get_cache(cone)
    temp_blocks = cache.temp_blocks

    @views svec_to_smat_sparse!(temp_blocks, dir, cone)
    _hess_step1(cone)
    _hess_step2(cone, true)
    _hess_step3(cone)
    @inbounds for k in eachindex(cache.num_cols)
        idxs_a = (cache.num_cols[k] + 1):cache.num_rows[k]
        F_block = cache.F_blocks[k]
        @. @views cache.S_pr_blocks[k] = F_block[idxs_a, idxs_a]
        F_block .= 0
    end

    @inbounds for k in eachindex(cache.num_cols)
        num_col = cache.num_cols[k]
        num_row = cache.num_rows[k]
        idxs_n = 1:num_col
        idxs_a = (num_col + 1):num_row
        F_block = cache.F_blocks[k]
        @views L_n = LowerTriangular(cache.L_blocks[k][idxs_n, :])
        @views L_pr = cache.L_pr_blocks[k][idxs_a, :]
        @views temp_block_a = temp_blocks[k][idxs_a, :]

        if num_row > num_col
            outer_L_prod(cone, k)
            @views F_aa = F_block[idxs_a, idxs_a]
            mul!(temp_block_a, L_pr, L_n)
            mul!(F_aa, temp_block_a, temp_block_a', -2, true)
            F_par = cache.F_blocks[cache.parents[k]]
            rel_idx = cache.rel_idxs[k]
            for (i, j) in rel_idx, (i2, j2) in rel_idx
                F_par[j, j2] += F_aa[i, i2]
            end
        end

        # transform block from linearized factorization into
        # block for linearized inverse
        S = cache.S_blocks[k]
        L_pr_pr = cache.L_pr_pr_blocks[k]
        @views D_pr = cache.L_pr_blocks[k][idxs_n, :]
        @views temp_block_n = temp_blocks[k][idxs_n, :]
        @views copyto!(L_pr_pr, F_block[:, idxs_n])
        @views L_pr_pr_a = L_pr_pr[idxs_a, :]
        mul!(L_pr_pr_a, L_pr, D_pr, -2, true)
        rdiv!(L_pr_pr_a, L_n')
        rdiv!(L_pr_pr_a, L_n)
        @. @views temp_block_n = -L_pr_pr[idxs_n, :]
        # solve with L_n on each side, add 2 Y² with Y = L_n \ D_pr / L_n', and solve with
        # L_n' on each side; forming D_pr (L_n L_n')⁻¹ D_pr before solving would give the
        # result a relative error up to eps cond(L_n L_n') in the local norm
        ldiv!(L_n, temp_block_n)
        rdiv!(temp_block_n, L_n')
        ldiv!(L_n, D_pr)
        rdiv!(D_pr, L_n')
        mul!(temp_block_n, D_pr', D_pr, 2, true)
        ldiv!(L_n', temp_block_n)
        rdiv!(temp_block_n, L_n)
        mul!(temp_block_a, S, L_pr)
        mul!(temp_block_n, L_pr', temp_block_a, 2, true)
        hermitianpart!(temp_block_n)
        mul!(temp_block_a, cache.S_pr_blocks[k], L_pr, 2, false)
        mul!(temp_block_a, S, L_pr_pr_a, -1, true)
    end

    _hess_step3(cone)
    smat_to_svec_sparse!(cone.dder3, cache.temp_blocks, cone)
    cone.dder3 ./= 2

    return cone.dder3
end

function svec_to_smat_sparse!(
    blocks::Vector{Matrix{R}},
    vec::AbstractVector{T},
    cone::PosSemidefTriSparse{PSDSparseCholmod, T, R},
) where {T <: BlasReal, R <: RealOrComplex{T}}
    @assert length(vec) == cone.dim
    for b in blocks
        b .= 0
    end
    idx = 1
    @inbounds for (super, row_idx, col_idx, scal, swapped) in get_cache(cone).map_blocks
        (x, idx) = get_svec(R, vec, idx, !scal, cone.rt2)
        blocks[super][row_idx, col_idx] = (swapped ? conj(x) : x)
    end
    return blocks
end

function smat_to_svec_sparse!(
    vec::AbstractVector{T},
    blocks::Vector{Matrix{R}},
    cone::PosSemidefTriSparse{PSDSparseCholmod, T, R},
) where {T <: BlasReal, R <: RealOrComplex{T}}
    @assert length(vec) == cone.dim
    idx = 1
    @inbounds for (super, row_idx, col_idx, scal, swapped) in get_cache(cone).map_blocks
        x = blocks[super][row_idx, col_idx]
        idx = set_svec!(vec, (swapped ? conj(x) : x), idx, !scal, cone.rt2)
    end
    return vec
end
