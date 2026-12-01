#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

# sparse LMI cones are unsupported without CHOLMOD
const SparseCholFactor{R} =
    @static USE_GPL_LIBS ? SparseArrays.CHOLMOD.Factor{R, Int} : Factorization{R}

"""
$(TYPEDEF)

Linear matrix inequality cone parametrized by list of real symmetric or complex
Hermitian matrices `mats` of equal dimension.

    $(FUNCTIONNAME){T, R}(mats::Vector{AbstractMatrix{R}}, use_dual::Bool = false)
"""
mutable struct LinMatrixIneq{T <: Real, R <: RealOrComplex{T}} <: Cone{T}
    use_dual_barrier::Bool
    is_complex::Bool
    is_sparse::Bool
    dim::Int
    side::Int
    denseAs::Vector{Matrix{R}}
    sparseAs::Vector{SparseMatrixCSC{R, Int}}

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
    hess_fact_updated::Bool
    is_feas::Bool
    hess::Symmetric{T, Matrix{T}}
    inv_hess::Symmetric{T, Matrix{T}}
    hess_fact_mat::Symmetric{T, Matrix{T}}
    hess_fact::Factorization{T}

    densesumA::Matrix{R}
    sparsesumA::SparseMatrixCSC{R, Int}
    densefact::Cholesky{R, Matrix{R}}
    sparsefact::SparseCholFactor{R}
    column_work::Vector{R}
    densesumAinvAs::Vector{Matrix{R}}
    sparsesumAinvAs::Vector{SparseMatrixCSC{R, Int}}

    function LinMatrixIneq{T, R}(
        As::Vector{<:Union{Matrix{R}, SparseMatrixCSC{R, Int}}};
        use_dual::Bool = false,
    ) where {T <: Real, R <: RealOrComplex{T}}
        dim = length(As)
        @assert dim > 1
        side = size(first(As), 1)
        for A_i in As
            @assert size(A_i, 1) == side
            @assert ishermitian(A_i)
        end
        # necessary to ensure linear independence of As (but not sufficient)
        @assert svec_length(R, side) >= dim
        @assert isposdef(first(As))
        cone = new{T, R}()
        cone.use_dual_barrier = use_dual
        cone.dim = dim
        cone.side = side
        cone.column_work = zeros(R, side)
        cone.is_complex = (R <: Complex)
        cone.is_sparse = issparse(first(As))
        if cone.is_sparse
            cone.sparseAs = As
        else
            cone.denseAs = As
        end
        return cone
    end
end

function reset_data(cone::LinMatrixIneq)
    return (
        cone.feas_updated =
            cone.grad_updated =
                cone.hess_updated =
                    cone.inv_hess_updated =
                        cone.hess_fact_updated = false
    )
end

get_nu(cone::LinMatrixIneq) = cone.side

function set_initial_point!(arr::AbstractVector, cone::LinMatrixIneq)
    arr .= 0
    arr[1] = 1
    return arr
end

function update_feas(cone::LinMatrixIneq)
    @assert !cone.feas_updated

    if cone.is_sparse
        cone.sparsesumA = sum(wᵢ * Aᵢ for (wᵢ, Aᵢ) in zip(cone.point, cone.sparseAs))
        cone.sparsefact = cholesky(Hermitian(cone.sparsesumA); shift = false, check = false)
        cone.is_feas = isposdef(cone.sparsefact)
    else
        cone.densesumA = sum(wᵢ * Aᵢ for (wᵢ, Aᵢ) in zip(cone.point, cone.denseAs))
        cone.densefact = cholesky!(Hermitian(cone.densesumA); check = false)
        cone.is_feas = isposdef(cone.densefact)
    end

    cone.feas_updated = true
    return cone.is_feas
end

function update_grad(cone::LinMatrixIneq)
    @assert cone.is_feas

    if cone.is_sparse
        sL = cone.sparsefact.PtL
        cone.sparsesumAinvAs =
            [sparse(Hermitian(sL \ (sL \ A_i)', :U)) for A_i in cone.sparseAs]
        @inbounds for (i, mat_i) in enumerate(cone.sparsesumAinvAs)
            cone.grad[i] = -real(tr(mat_i))
        end
    else
        dL = cone.densefact.L
        cone.densesumAinvAs =
            [copytri!(dL \ (dL \ A_i)', 'U', true) for A_i in cone.denseAs]
        @inbounds for (i, mat_i) in enumerate(cone.densesumAinvAs)
            cone.grad[i] = -real(tr(mat_i))
        end
    end

    cone.grad_updated = true
    return cone.grad
end

function update_hess(cone::LinMatrixIneq)
    @assert cone.grad_updated
    isdefined(cone, :hess) || alloc_hess!(cone)
    H = cone.hess.data

    if cone.is_sparse
        sumAinvAs = cone.sparsesumAinvAs
        @inbounds for i in 1:(cone.dim), j in i:(cone.dim)
            H[i, j] = real(dot(Hermitian(sumAinvAs[i]), Hermitian(sumAinvAs[j])))
        end
    else
        sumAinvAs = cone.densesumAinvAs
        @inbounds for i in 1:(cone.dim), j in i:(cone.dim)
            H[i, j] = real(dot(Hermitian(sumAinvAs[i]), Hermitian(sumAinvAs[j])))
        end
    end

    cone.hess_updated = true
    return cone.hess
end

# For Bᵢ = L⁻¹ Aᵢ L⁻ᴴ, contract B(d) = Σ dᵢBᵢ before taking the
# Frobenius products. Stream its upper triangle one column at a time.
function hess_prod!(prod::AbstractVecOrMat, arr::AbstractVecOrMat, cone::LinMatrixIneq)
    @assert cone.grad_updated
    Base.mightalias(prod, arr) && (arr = copy(arr))
    fill!(prod, 0)
    mats = cone.is_sparse ? cone.sparsesumAinvAs : cone.densesumAinvAs
    @views for j in axes(arr, 2)
        lmi_gram_prod!(prod[:, j], arr[:, j], mats, cone.column_work)
    end
    return prod
end

function lmi_gram_prod!(out, dir, mats::Vector{Matrix{R}}, work) where {R}
    @inbounds for col in eachindex(work)
        for row in 1:col
            z = zero(R)
            for i in eachindex(mats)
                z = muladd(dir[i], mats[i][row, col], z)
            end
            work[row] = row == col ? z : 2z
        end
        for i in eachindex(mats)
            s = zero(eltype(out))
            for row in 1:col
                s += real(conj(mats[i][row, col]) * work[row])
            end
            out[i] += s
        end
    end
    return out
end

function lmi_gram_prod!(out, dir, mats::Vector{SparseMatrixCSC{R, Int}}, work) where {R}
    @inbounds for col in eachindex(work)
        for (i, A) in enumerate(mats)
            for k in nzrange(A, col)
                row = rowvals(A)[k]
                row > col && break
                work[row] = muladd(dir[i], nonzeros(A)[k], work[row])
            end
        end
        for (i, A) in enumerate(mats)
            s = zero(eltype(out))
            for k in nzrange(A, col)
                row = rowvals(A)[k]
                row > col && break
                v = real(conj(nonzeros(A)[k]) * work[row])
                s += row == col ? v : 2v
            end
            out[i] += s
        end
        for A in mats, k in nzrange(A, col)
            row = rowvals(A)[k]
            row <= col && (work[row] = 0)
        end
    end
    return out
end

function dder3(cone::LinMatrixIneq, dir::AbstractVector)
    @assert cone.grad_updated
    dder3 = cone.dder3

    if cone.is_sparse
        sumAinvAs = cone.sparsesumAinvAs
        dir_mat = sum(d_i * mat_i for (d_i, mat_i) in zip(dir, sumAinvAs))
        Z = Hermitian(dir_mat * dir_mat')
        @inbounds for i in 1:(cone.dim)
            dder3[i] = real(dot(Z, Hermitian(sumAinvAs[i])))
        end
    else
        sumAinvAs = cone.densesumAinvAs
        dir_mat = sum(d_i * mat_i for (d_i, mat_i) in zip(dir, sumAinvAs))
        Z = Hermitian(dir_mat * dir_mat')
        @inbounds for i in 1:(cone.dim)
            dder3[i] = real(dot(Z, Hermitian(sumAinvAs[i])))
        end
    end

    return dder3
end

function pretty_name(cone::LinMatrixIneq)
    realorcomplex = cone.is_complex ? "complex " : "real "
    dualorprimal = use_dual_barrier(cone) ? "dual " : ""
    return realorcomplex * dualorprimal * "linear matrix inequality"
end
