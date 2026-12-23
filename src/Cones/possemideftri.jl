#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

"""
$(TYPEDEF)

Real symmetric or complex Hermitian positive semidefinite cone of dimension
`dim` in svec (scaled upper triangle) format.

    $(FUNCTIONNAME){T, R}(dim::Int)
"""
mutable struct PosSemidefTri{T <: Real, R <: RealOrComplex{T}} <: Cone{T}
    dim::Int
    side::Int
    is_complex::Bool
    rt2::T

    point::Vector{T}
    dual_point::Vector{T}
    grad::Vector{T}
    dder3::Vector{T}
    vec1::Vector{T}
    vec2::Vector{T}
    feas_updated::Bool
    grad_updated::Bool
    hess_updated::Bool
    inv_hess_updated::Bool
    is_feas::Bool
    hess::Symmetric{T, Matrix{T}}
    inv_hess::Symmetric{T, Matrix{T}}

    mat::Matrix{R}
    mat2::Matrix{R}
    mat3::Matrix{R}
    mat4::Matrix{R}
    inv_mat::Matrix{R}
    fact_mat::Cholesky{R, Matrix{R}}

    function PosSemidefTri{T, R}(dim::Int) where {T <: Real, R <: RealOrComplex{T}}
        @assert dim >= 1
        cone = new{T, R}()
        cone.dim = dim
        cone.rt2 = sqrt(T(2))
        cone.is_complex = (R <: Complex)
        cone.side = svec_side(R, dim)
        return cone
    end
end

use_dual_barrier(::PosSemidefTri) = false

use_sqrt_hess_oracles(::Int, cone::PosSemidefTri) = true

function setup_extra_data!(
    cone::PosSemidefTri{T, R},
) where {T <: Real, R <: RealOrComplex{T}}
    cone.mat = zeros(R, cone.side, cone.side)
    cone.mat2 = zero(cone.mat)
    cone.mat3 = zero(cone.mat)
    cone.mat4 = zero(cone.mat)
    cone.inv_mat = zero(cone.mat)
    return cone
end

get_nu(cone::PosSemidefTri) = cone.side

function set_initial_point!(arr::AbstractVector, cone::PosSemidefTri)
    incr = (cone.is_complex ? 2 : 1)
    arr .= 0
    k = 1
    @inbounds for i in 1:(cone.side)
        arr[k] = 1
        k += incr * i + 1
    end
    return arr
end

function update_feas(cone::PosSemidefTri)
    @assert !cone.feas_updated

    svec_to_smat!(cone.mat, cone.point, cone.rt2)
    copyto!(cone.mat2, cone.mat)
    cone.fact_mat = cholesky!(Hermitian(cone.mat2, :U), check = false)
    cone.is_feas = isposdef(cone.fact_mat)

    cone.feas_updated = true
    return cone.is_feas
end

function is_dual_feas(cone::PosSemidefTri)
    svec_to_smat!(cone.mat3, cone.dual_point, cone.rt2)
    return isposdef(cholesky!(Hermitian(cone.mat3, :U), check = false))
end

function update_grad(cone::PosSemidefTri)
    @assert cone.is_feas

    inv_fact!(cone.inv_mat, cone.fact_mat)
    smat_to_svec!(cone.grad, cone.inv_mat, cone.rt2)
    cone.grad .*= -1

    cone.grad_updated = true
    return cone.grad
end

function update_hess(cone::PosSemidefTri)
    @assert cone.grad_updated
    isdefined(cone, :hess) || alloc_hess!(cone)
    copytri!(cone.inv_mat, 'U', true)
    symm_kron!(cone.hess.data, cone.inv_mat, cone.rt2)
    cone.hess_updated = true
    return cone.hess
end

function update_inv_hess(cone::PosSemidefTri)
    @assert is_feas(cone)
    isdefined(cone, :inv_hess) || alloc_inv_hess!(cone)
    copytri!(cone.mat, 'U', true)
    symm_kron!(cone.inv_hess.data, cone.mat, cone.rt2)
    cone.inv_hess_updated = true
    return cone.inv_hess
end

function hess_prod!(prod::AbstractVecOrMat, arr::AbstractVecOrMat, cone::PosSemidefTri)
    @assert is_feas(cone)

    @inbounds for i in 1:size(arr, 2)
        svec_to_smat!(cone.mat4, view(arr, :, i), cone.rt2)
        copytri!(cone.mat4, 'U', true)
        rdiv!(cone.mat4, cone.fact_mat)
        ldiv!(cone.fact_mat, cone.mat4)
        # reading only one triangle turns the skew part of the rounding error into an
        # error up to cond(X) times larger in the local norm
        hermitianpart!(cone.mat4)
        smat_to_svec!(view(prod, :, i), cone.mat4, cone.rt2)
    end

    return prod
end

function inv_hess_prod!(prod::AbstractVecOrMat, arr::AbstractVecOrMat, cone::PosSemidefTri)
    @assert is_feas(cone)

    @inbounds for i in 1:size(arr, 2)
        svec_to_smat!(cone.mat4, view(arr, :, i), cone.rt2)
        copytri!(cone.mat4, 'U', true)
        # X R X as Uᴴ (U R Uᴴ) U, then the Hermitian part: near the boundary of X, two
        # dense products with X, or reading one triangle, can lose all accuracy for a
        # Hessian-scaled input (relative error ≥ 1 in the local norm ‖z‖_H = √(z'Hz))
        rmul!(cone.mat4, cone.fact_mat.U')
        lmul!(cone.fact_mat.U, cone.mat4)
        rmul!(cone.mat4, cone.fact_mat.U)
        lmul!(cone.fact_mat.U', cone.mat4)
        hermitianpart!(cone.mat4)
        smat_to_svec!(view(prod, :, i), cone.mat4, cone.rt2)
    end

    return prod
end

# U⁻ᴴ A U⁻¹ for the matrix A of each column
function sqrt_hess_prod!(
    prod::AbstractVecOrMat,
    arr::AbstractVecOrMat,
    cone::PosSemidefTri{T, R},
) where {T <: Real, R <: RealOrComplex{T}}
    @assert is_feas(cone)
    U = cone.fact_mat.U
    # for an A with nonzeros in at most this many rows and columns J, two products with a
    # d x |J| matrix are used instead of two d x d solves
    max_J = div(cone.side, 4)
    J = zeros(Int, max_J)
    Y = zeros(R, 0, 0)

    @inbounds for i in 1:size(arr, 2)
        A = svec_to_smat!(cone.mat4, view(arr, :, i), cone.rt2)
        num_J = nonzero_rows!(J, A)
        copytri!(A, 'U', true)
        if num_J > max_J
            rdiv!(A, U)
            ldiv!(U', A)
        else
            if isempty(Y)
                Y = zeros(R, cone.side, 2 * max_J)
                ldiv!(U', copyto!(cone.mat3, I))
            end
            # (U⁻ᴴ A[:, J]) (U⁻ᴴ[:, J])ᴴ, where only the second U⁻ᴴ is formed: both solves are
            # needed for the accuracy of an A close to a multiple of the point near the boundary
            Y1 = view(Y, :, 1:num_J)
            Y2 = view(Y, :, max_J .+ (1:num_J))
            for (l, j) in enumerate(view(J, 1:num_J)), k in axes(A, 1)
                Y1[k, l] = A[k, j]
                Y2[k, l] = cone.mat3[k, j]
            end
            ldiv!(U', Y1)
            mul!(A, Y1, Y2')
        end
        smat_to_svec!(view(prod, :, i), A, cone.rt2)
    end

    return prod
end

# find the rows of a symmetric or Hermitian matrix that have nonzeros, from its upper triangle;
# returns their number, or length(J) + 1 if J is too short
function nonzero_rows!(J::Vector{Int}, A::Matrix)
    num_J = 0
    @inbounds for j in axes(A, 1)
        has_nonzero =
            any(!iszero, view(A, 1:j, j)) || any(!iszero, view(A, j, j:size(A, 2)))
        has_nonzero || continue
        num_J += 1
        num_J > length(J) && break
        J[num_J] = j
    end
    return num_J
end

function inv_sqrt_hess_prod!(
    prod::AbstractVecOrMat,
    arr::AbstractVecOrMat,
    cone::PosSemidefTri,
)
    @assert is_feas(cone)

    @inbounds for i in 1:size(arr, 2)
        svec_to_smat!(cone.mat4, view(arr, :, i), cone.rt2)
        copytri!(cone.mat4, 'U', true)
        rmul!(cone.mat4, cone.fact_mat.U')
        lmul!(cone.fact_mat.U, cone.mat4)
        smat_to_svec!(view(prod, :, i), cone.mat4, cone.rt2)
    end

    return prod
end

function dder3(cone::PosSemidefTri, dir::AbstractVector)
    @assert cone.grad_updated

    S = copytri!(svec_to_smat!(cone.mat4, dir, cone.rt2), 'U', true)
    ldiv!(cone.fact_mat, S)
    rdiv!(S, cone.fact_mat.U)
    mul!(cone.mat3, S, S') # TODO use outer prod function
    smat_to_svec!(cone.dder3, cone.mat3, cone.rt2)

    return cone.dder3
end

function pretty_name(cone::PosSemidefTri)
    return (cone.is_complex ? "complex " : "real ") * "positive semidefinite"
end
