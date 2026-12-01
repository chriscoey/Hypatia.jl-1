# Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors
# Licensed under the MIT license (see LICENSE.md).

abstract type DeterminantCone{T} <: Cone{T} end

# Snapshot of the current metric. The previous snapshot is also used by
# proxsqr_lower_bound while the cone holds a trial point.
struct DeterminantGram{T, R} <: Factorization{T}
    U::UpperTriangular{R, Matrix{R}}
    work::Matrix{R}
    rt2::T
    offset::Int
    z::T
    v::T
    normal_v::T
    normal_trace::T
    scalar_scale::T
    shape_scale::T
    trace_scale::T
    coupling::T
end

function update_hess_fact(cone::DeterminantCone)
    cone.hess_fact_updated && return true
    @assert cone.grad_updated
    if isdefined(cone, :hess_fact)
        U, work = cone.hess_fact.U, cone.hess_fact.work
        copyto!(parent(U), cone.fact_W.factors)
    else
        U = UpperTriangular(copy(cone.fact_W.factors))
        work = similar(cone.mat)
    end
    cone.hess_fact = DeterminantGram(U, work, cone.rt2, determinant_scales(cone)...)
    return cone.hess_fact_updated = true
end

LinearAlgebra.issuccess(::DeterminantGram) = true
function Base.size(G::DeterminantGram)
    n = G.offset + svec_length(eltype(G.work), size(G.work, 1))
    return (n, n)
end

use_sqrt_hess_oracles(::Int, cone::DeterminantCone) = update_hess_fact(cone)

# Transform the trace and traceless parts independently. Center the diagonal
# before scaling: the two scales can differ by many orders of magnitude.
function scale_shape!(A, mean, shape_scale, new_mean)
    @inbounds for j in axes(A, 2)
        for i in 1:(j - 1)
            A[i, j] *= shape_scale
        end
        A[j, j] = muladd(shape_scale, real(A[j, j]) - mean, new_mean)
    end
    return A
end

function sqrt_hess_prod!(out::AbstractVecOrMat, arr::AbstractVecOrMat, cone::DeterminantCone)
    update_hess_fact(cone)
    G = cone.hess_fact
    U, A = G.U, G.work
    idxs = (G.offset + 1):cone.dim
    @inbounds @views for j in axes(arr, 2)
        svec_to_smat!(A, arr[idxs, j], G.rt2)
        copytri!(A, 'U', true)
        rdiv!(A, U)
        ldiv!(U', A)
        hermitianpart!(A)
        t = real(tr(A))
        m = t / size(A, 1)
        q = G.offset == 2 ? arr[2, j] / G.v : zero(m)
        out[1, j] = (arr[1, j] - G.normal_v * q - G.normal_trace * t) / G.z
        G.offset == 2 && (out[2, j] = G.scalar_scale * q)
        scale_shape!(A, m, G.shape_scale, G.trace_scale * (m - G.coupling * q))
        smat_to_svec!(out[idxs, j], A, G.rt2)
    end
    return out
end

function determinant_inv_root!(out, arr, G::DeterminantGram)
    U, A = G.U, G.work
    idxs = (G.offset + 1):size(arr, 1)
    @inbounds @views for j in axes(arr, 2)
        p = arr[1, j]
        svec_to_smat!(A, arr[idxs, j], G.rt2)
        copytri!(A, 'U', true)
        rmul!(A, U')
        lmul!(U, A)
        hermitianpart!(A)
        m = real(tr(A)) / size(A, 1)
        mean_out = (m + G.normal_trace * p) / G.trace_scale
        if G.offset == 2
            out[2, j] = (G.v * arr[2, j] + G.normal_v * p +
                         G.coupling * G.trace_scale * size(A, 1) * mean_out) / G.scalar_scale
        end
        out[1, j] = G.z * p
        scale_shape!(A, m, inv(G.shape_scale), mean_out)
        smat_to_svec!(out[idxs, j], A, G.rt2)
    end
    return out
end

function inv_sqrt_hess_prod!(out::AbstractVecOrMat, arr::AbstractVecOrMat, cone::DeterminantCone)
    update_hess_fact(cone)
    return determinant_inv_root!(out, arr, cone.hess_fact)
end

function LinearAlgebra.ldiv!(G::DeterminantGram, rhs::AbstractVecOrMat)
    determinant_inv_root!(rhs, rhs, G)
    U, A = G.U, G.work
    idxs = (G.offset + 1):size(rhs, 1)
    @inbounds @views for j in axes(rhs, 2)
        svec_to_smat!(A, rhs[idxs, j], G.rt2)
        m = real(tr(A)) / size(A, 1)
        q = G.offset == 2 ? rhs[2, j] / G.scalar_scale : zero(m)
        mean_out = m / G.trace_scale + G.coupling * q
        rhs[1, j] = G.z * rhs[1, j] + G.normal_v * q + G.normal_trace * size(A, 1) * mean_out
        G.offset == 2 && (rhs[2, j] = G.v * q)
        scale_shape!(A, m, inv(G.shape_scale), mean_out)
        copytri!(A, 'U', true)
        rmul!(A, U)
        lmul!(U', A)
        hermitianpart!(A)
        smat_to_svec!(rhs[idxs, j], A, G.rt2)
    end
    return rhs
end
