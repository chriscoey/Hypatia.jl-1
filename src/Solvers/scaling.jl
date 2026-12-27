#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
scaling of the model

one positive scale for each column, each equality and each row of G, where the rows of a cone have
the same scale unless it is a nonnegative cone. With the scales in diagonal matrices X, Y and Z,
the scaled model has the data X⁻¹ c, Y⁻¹ A X⁻¹, Y⁻¹ b, Z⁻¹ G X⁻¹ and Z⁻¹ h, and (x, y, z, s) of the
model is (X x, Y y, Z z, Z⁻¹ s) in the scaled model
=#
struct Scaling{T <: Real}
    x::Vector{T}
    y::Vector{T}
    z::Vector{T}
end

# the square root of the largest absolute value in each column of [c'; A; G] and each row of [A b]
# and [G h], where a value below √ε counts as √ε and the rows of a cone share their largest value
# unless it is a nonnegative cone
function Scaling(model::Models.Model{T}) where {T <: Real}
    (; c, A, b, G, h) = model
    x = max.(abs.(c), max_abs(T, A, 1), max_abs(T, G, 1))
    y = max.(abs.(b), max_abs(T, A, 2))
    z = max.(abs.(h), max_abs(T, G, 2))
    for (cone, idxs) in zip(model.cones, model.cone_idxs)
        cone isa Cones.Nonnegative || (z[idxs] .= maximum(view(z, idxs); init = zero(T)))
    end
    return Scaling{T}(sqrt.(x), sqrt.(y), sqrt.(z))
end

# largest absolute values in the columns (dims = 1) or rows (dims = 2), but at least √ε. Takes
# O(nnz + rows + columns) time for a SparseMatrixCSC
function max_abs(::Type{T}, M::AbstractMatrix, dims::Int) where {T <: Real}
    # keep any wider entry type until the square root
    R = promote_type(T, eltype(M))
    maxs = Matrix{R}(undef, dims == 1 ? (1, size(M, 2)) : (size(M, 1), 1))
    # float first since abs(typemin(Int)) is negative
    return vec(maximum!(abs ∘ float, fill!(maxs, sqrt(eps(T))), M; init = false))
end

function max_abs(::Type{T}, D::Diagonal, ::Int) where {T <: Real}
    return max.(abs.(float.(D.diag)), sqrt(eps(T)))
end

function scale_matrices!(model::Models.Model, scaling::Scaling)
    model.A = ldiv!(Diagonal(scaling.y), model.A / Diagonal(scaling.x))
    model.G = ldiv!(Diagonal(scaling.z), model.G / Diagonal(scaling.x))
    return
end

function scale_vectors!(model::Models.Model, scaling::Scaling)
    model.c = model.c ./ scaling.x
    model.b = model.b ./ scaling.y
    model.h = model.h ./ scaling.z
    return
end

# point of the model from that of the scaled model
function unscale!(point::Point, scaling::Scaling)
    point.x ./= scaling.x
    point.y ./= scaling.y
    point.z ./= scaling.z
    point.s .*= scaling.z
    return
end
