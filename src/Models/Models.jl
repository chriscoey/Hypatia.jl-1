#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

"""
Conic models and utilities.
"""
module Models

using DocStringExtensions
using LinearAlgebra
using SparseArrays
import Hypatia.Cones

"""
$(TYPEDEF)

Conic model corresponding to Hypatia's primal general conic form.

    $(FUNCTIONNAME){T}(c, A, b, G, h, cones; obj_offset = zero(T))

`A` and `G` can be matrices, `UniformScaling`s such as `-I`, or linear operators such
as those from LinearMaps.jl. All system solvers except `SymIndefIndirectSystemSolver`
convert operators to dense matrices.
"""
mutable struct Model{T <: Real}
    n::Int
    p::Int
    q::Int
    obj_offset::T
    c::Vector{T}
    A::Any
    b::Vector{T}
    G::Any
    h::Vector{T}
    cones::Vector{Cones.Cone{T}}
    cone_idxs::Vector{UnitRange{Int}}
    nu::T

    function Model{T}(
        c::Vector{T},
        A,
        b::Vector{T},
        G,
        h::Vector{T},
        cones::Vector{<:Cones.Cone{T}};
        obj_offset::T = zero(T),
    ) where {T <: Real}
        model = new{T}()

        model.n = length(c)
        model.p = length(b)
        model.q = length(h)
        model.obj_offset = obj_offset
        model.c = c
        model.A = A
        model.b = b
        model.G = G
        model.h = h
        model.cones = copy_repeated(cones)
        model.cone_idxs = build_cone_idxs(model.q, model.cones)
        model.nu = isempty(cones) ? zero(T) : sum(Cones.get_nu, cones)

        return model
    end
end

# cones store the state of their oracles, so each block needs its own cone object
function copy_repeated(cones::Vector{<:Cones.Cone{T}}) where {T <: Real}
    seen = Base.IdSet{Cones.Cone{T}}()
    return Cones.Cone{T}[k in seen ? deepcopy(k) : (push!(seen, k); k) for k in cones]
end

function build_cone_idxs(q::Int, cones::Vector{Cones.Cone{T}}) where {T <: Real}
    cone_idxs = Vector{UnitRange{Int}}(undef, length(cones))
    prev_idx = 0
    for (k, cone) in enumerate(cones)
        dim = Cones.dimension(cone)
        cone_idxs[k] = (prev_idx + 1):(prev_idx + dim)
        prev_idx += dim
    end
    @assert q == prev_idx
    return cone_idxs
end

get_cone_idxs(model::Model) = model.cone_idxs

counted(n::Integer, noun::String) = "$n $noun$(n == 1 ? "" : "s")"

function describe_size(model::Model)
    num_cones = length(model.cones)
    return "$(counted(model.n, "variable")), " *
           "$(counted(model.p, "equality constraint")) and $(counted(num_cones, "cone"))"
end

function Base.show(io::IO, model::Model)
    return print(io, typeof(model), " with ", describe_size(model))
end

# convert UniformScaling A and G to diagonal matrices, which have a size, and other linear
# operators to dense matrices unless keep_operators
function convert_operators!(model::Model{T}, keep_operators::Bool) where {T <: Real}
    function to_matrix(M::UniformScaling{S}, num_rows::Int) where {S}
        @assert num_rows == model.n
        # keep a wider type than T, since rescaling may make the entries representable
        return Diagonal(fill(promote_type(T, S)(M.λ), num_rows))
    end
    to_matrix(M::AbstractMatrix, ::Int) = M
    to_matrix(M, ::Int) = (keep_operators ? M : Matrix(M))
    model.A = to_matrix(model.A, model.p)
    model.G = to_matrix(model.G, model.q)
    return model
end

# convert the entries of A and G to type T, and store each matrix in the form that takes less
# memory, dense or sparse
function convert_matrices!(model::Model{T}) where {T <: Real}
    model.A = compact_matrix(T, model.A)
    model.G = compact_matrix(T, model.G)
    return model
end

compact_matrix(::Type, M) = M # linear operator

function compact_matrix(::Type{T}, M::AbstractMatrix) where {T <: Real}
    if issparse(M) || M isa Diagonal
        M = convert(SparseMatrixCSC, M)
        num_nz = nnz(M)
    else
        num_nz = count(!iszero, M)
    end
    (size_val, size_idx) = (Base.elsize(Matrix{T}), sizeof(Int))
    sparse_size = num_nz * (size_val + size_idx) + (size(M, 2) + 1) * size_idx
    is_sparse = (sparse_size < length(M) * size_val)
    return is_sparse ? convert(SparseMatrixCSC{T, Int}, M) : convert(Matrix{T}, M)
end

end
