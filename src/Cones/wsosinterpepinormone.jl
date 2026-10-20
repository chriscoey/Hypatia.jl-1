#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

"""
$(TYPEDEF)

Interpolant-basis weighted sum-of-squares polynomial (of dimension `U`) epigraph
of `ℓ₁` norm (of dimension `R`) cone, parametrized by vector of matrices `Ps`
derived from interpolant basis and polynomial domain constraints.

    $(FUNCTIONNAME){T}(R::Int, U::Int, Ps::Vector{Matrix{T}}, use_dual::Bool = false)
"""
mutable struct WSOSInterpEpiNormOne{T <: Real} <: Cone{T}
    use_dual_barrier::Bool
    dim::Int
    R::Int
    U::Int
    Ps::Vector{Matrix{T}}
    nu::Int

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
    hess_prod_updated::Bool
    inv_hess_prod_updated::Bool
    hess_fact_updated::Bool
    is_feas::Bool
    hess::Symmetric{T, Matrix{T}}
    inv_hess::Symmetric{T, Matrix{T}}
    hess_fact_mat::Symmetric{T, Matrix{T}}
    hess_fact::Factorization{T}
    use_hess_prod_slow::Bool
    use_hess_prod_slow_updated::Bool

    # the barrier is, summed over the Ps, R - 2 times logdet(Λ(x₁)) minus the sum over
    # r > 1 of logdet(Λ(x₁ + xᵣ)) + logdet(Λ(x₁ - xᵣ)), where Λ(y) = P' * Diagonal(y) * P;
    # inner index j is 1 for x₁, 2r - 2 for x₁ + xᵣ and 2r - 1 for x₁ - xᵣ
    mats::Vector{Vector{Matrix{T}}}
    matfact::Vector{Vector{Cholesky{T, Matrix{T}}}}
    # L \ P' for the Cholesky factor L of each Λ
    ΛLiP::Vector{Vector{Matrix{T}}}
    tempLL::Vector{Matrix{T}}
    tempLU::Vector{Matrix{T}}
    tempUU::Matrix{T}
    tempUU2::Matrix{T}
    tempUU3::Matrix{T}
    tempURU2::Matrix{T}
    # for each inner index j, the sum over the Ps of Π ∘ Π, where Π = P * inv(Λ) * P'
    hess_blocks::Vector{Matrix{T}}
    hess_diag_facts::Vector{Factorization{T}}
    hess_diags::Vector{Matrix{T}}
    hess_schur_fact::Factorization{T}
    Ps_times::Vector{Float64}
    Ps_order::Vector{Int}

    function WSOSInterpEpiNormOne{T}(
        R::Int,
        U::Int,
        Ps::Vector{Matrix{T}};
        use_dual::Bool = false,
    ) where {T <: Real}
        @assert R >= 2
        for Pk in Ps
            @assert size(Pk, 1) == U
        end
        cone = new{T}()
        cone.use_dual_barrier = !use_dual # using dual barrier
        cone.dim = U * R
        cone.R = R
        cone.U = U
        cone.Ps = Ps
        cone.nu = R * sum(size(Pk, 2) for Pk in Ps)
        return cone
    end
end

function setup_extra_data!(cone::WSOSInterpEpiNormOne{T}) where {T <: Real}
    U = cone.U
    R = cone.R
    Ps = cone.Ps
    K = length(Ps)
    Ls = [size(Pk, 2) for Pk in cone.Ps]
    J = 2 * R - 1
    cone.mats = [[zeros(T, L, L) for _ in 1:J] for L in Ls]
    cone.matfact = [Vector{Cholesky{T, Matrix{T}}}(undef, J) for _ in Ps]
    cone.ΛLiP = [[zeros(T, L, U) for _ in 1:J] for L in Ls]
    cone.tempLL = [zeros(T, L, L) for L in Ls]
    cone.tempLU = [zeros(T, L, U) for L in Ls]
    cone.tempUU = zeros(T, U, U)
    cone.tempUU2 = zeros(T, U, U)
    cone.tempUU3 = zeros(T, U, U)
    cone.tempURU2 = zeros(T, U * (R - 1), U)
    cone.hess_blocks = [zeros(T, U, U) for _ in 1:J]
    cone.hess_diag_facts = Vector{Factorization{T}}(undef, R - 1)
    cone.hess_diags = [zeros(T, U, U) for _ in 1:(R - 1)]
    cone.Ps_times = zeros(K)
    cone.Ps_order = collect(1:K)
    return cone
end

function reset_data(cone::WSOSInterpEpiNormOne)
    return (
        cone.feas_updated =
            cone.grad_updated =
                cone.hess_updated =
                    cone.inv_hess_updated =
                        cone.hess_fact_updated =
                            cone.hess_prod_updated =
                                cone.inv_hess_prod_updated =
                                    cone.use_hess_prod_slow =
                                        cone.use_hess_prod_slow_updated = false
    )
end

function set_initial_point!(arr::AbstractVector, cone::WSOSInterpEpiNormOne)
    @views arr[1:(cone.U)] .= 1
    @views arr[(cone.U + 1):end] .= 0
    return arr
end

function update_feas(cone::WSOSInterpEpiNormOne)
    @assert !cone.feas_updated
    U = cone.U
    R = cone.R

    # order the Ps by how long it takes to check feasibility, to improve efficiency
    sortperm!(cone.Ps_order, cone.Ps_times, initialized = true) # stochastic

    cone.is_feas = true
    for k in cone.Ps_order
        cone.Ps_times[k] = @elapsed @inbounds begin
            Pk = cone.Ps[k]
            LUk = cone.tempLU[k]
            matsk = cone.mats[k]
            factk = cone.matfact[k]

            for j in 1:(2 * R - 1)
                inner_scale!(LUk, Pk', cone.point, j, U)
                mul!(matsk[j], LUk, Pk)
                factk[j] = cholesky!(Symmetric(matsk[j], :U), check = false)
                if !isposdef(factk[j])
                    cone.is_feas = false
                    cone.feas_updated = true
                    return cone.is_feas
                end
            end
        end
    end

    cone.feas_updated = true
    return cone.is_feas
end

function is_dual_feas(cone::WSOSInterpEpiNormOne{T}) where {T}
    # condition is necessary but not sufficient for dual feasibility
    @views p1 = cone.dual_point[1:(cone.U)]
    return all(>(eps(T)), p1)
end

function update_grad(cone::WSOSInterpEpiNormOne)
    @assert cone.is_feas
    U = cone.U
    R = cone.R
    grad = cone.grad
    grad .= 0

    @inbounds for k in eachindex(cone.Ps)
        Pk = cone.Ps[k]
        ΛLiP = cone.ΛLiP[k]
        factk = cone.matfact[k]
        for j in 1:(2 * R - 1)
            ldiv!(ΛLiP[j], factk[j].L, Pk')
        end

        @views for u in 1:U
            grad[u] += (R - 2) * sum(abs2, ΛLiP[1][:, u])
            idx = u + U
            for r in 2:R
                gp = sum(abs2, ΛLiP[2 * r - 2][:, u])
                gm = sum(abs2, ΛLiP[2 * r - 1][:, u])
                grad[u] -= gp + gm
                grad[idx] += gm - gp
                idx += U
            end
        end
    end

    cone.grad_updated = true
    return cone.grad
end

function update_hess(cone::WSOSInterpEpiNormOne)
    cone.hess_prod_updated || update_hess_prod(cone)
    isdefined(cone, :hess) || alloc_hess!(cone)
    H = cone.hess.data
    U = cone.U
    R = cone.R
    blocks = cone.hess_blocks
    H .= 0

    @views H11 = H[1:U, 1:U]
    @. H11 = (2 - R) * blocks[1]
    @inbounds for r in 2:R
        idxs = block_idxs(U, r)
        Hp = blocks[2 * r - 2]
        Hm = blocks[2 * r - 1]
        @. H11 += Hp + Hm
        @. @views H[1:U, idxs] = Hp - Hm
        @. @views H[idxs, idxs] = Hp + Hm
    end

    cone.hess_updated = true
    return cone.hess
end

function update_hess_prod(cone::WSOSInterpEpiNormOne)
    @assert cone.grad_updated
    U = cone.U
    blocks = cone.hess_blocks
    UU = cone.tempUU

    @inbounds for j in eachindex(blocks)
        blocks[j] .= 0
        for k in eachindex(cone.Ps)
            outer_prod!(cone.ΛLiP[k][j], UU, true, false)
            for c in 1:U, i in 1:c
                blocks[j][i, c] += abs2(UU[i, c])
            end
        end
        LinearAlgebra.copytri!(blocks[j], 'U')
    end

    cone.hess_prod_updated = true
    return
end

function hess_prod!(
    prod::AbstractVecOrMat,
    arr::AbstractVecOrMat,
    cone::WSOSInterpEpiNormOne{T},
) where {T}
    cone.hess_prod_updated || update_hess_prod(cone)
    U = cone.U
    R = cone.R
    blocks = cone.hess_blocks
    arr_pm = zeros(T, U, size(arr, 2))
    prod_m = zero(arr_pm)

    @inbounds @views begin
        arr1 = arr[1:U, :]
        prod1 = prod[1:U, :]
        mul!(prod1, blocks[1], arr1, 2 - R, false)
        for r in 2:R
            idxs = block_idxs(U, r)
            arr_r = arr[idxs, :]
            prod_r = prod[idxs, :]
            @. arr_pm = arr1 + arr_r
            mul!(prod_r, blocks[2 * r - 2], arr_pm)
            @. arr_pm = arr1 - arr_r
            mul!(prod_m, blocks[2 * r - 1], arr_pm)
            @. prod1 += prod_r + prod_m
            @. prod_r -= prod_m
        end
    end

    return prod
end

function hess_prod_slow!(
    prod::AbstractVecOrMat,
    arr::AbstractVecOrMat,
    cone::WSOSInterpEpiNormOne,
)
    cone.use_hess_prod_slow_updated || update_use_hess_prod_slow(cone)
    @assert cone.hess_updated
    cone.use_hess_prod_slow || return hess_prod!(prod, arr, cone)

    @assert cone.grad_updated
    U = cone.U
    R = cone.R
    prod .= 0
    @inbounds for k in eachindex(cone.Ps)
        LUk = cone.tempLU[k]
        ΛLiP = cone.ΛLiP[k]
        @views for c in 1:size(arr, 2), j in 1:(2 * R - 1)
            inner_partial_lambda!(LUk, cone.tempLL[k], ΛLiP[j], arr[:, c], j, U)
            for u in 1:U
                add_inner!(prod[:, c], dot(ΛLiP[j][:, u], LUk[:, u]), u, j, U, R)
            end
        end
    end
    return prod
end

function update_inv_hess_prod(cone::WSOSInterpEpiNormOne{T}) where {T}
    cone.hess_prod_updated || update_hess_prod(cone)
    U = cone.U
    R = cone.R
    blocks = cone.hess_blocks
    schur = cone.tempUU2
    diag_facts = cone.hess_diag_facts
    Diz = cone.tempURU2
    GA = cone.tempUU
    BGA = cone.tempUU3

    # eliminating xᵣ from the (x₁, xᵣ) part gives 4 * Hp * inv(Hp + Hm) * Hm
    @. schur = (2 - R) * blocks[1]
    @inbounds for r in 2:R
        r1 = r - 1
        Hp = blocks[2 * r - 2]
        Hm = blocks[2 * r - 1]
        @. GA = Hp + Hm
        diag_facts[r1] =
            posdef_fact_copy!(Symmetric(cone.hess_diags[r1], :U), Symmetric(GA, :U), false)

        copyto!(GA, Hm)
        ldiv!(diag_facts[r1], GA)
        mul!(BGA, Hp, GA)
        @. schur += 2 * (BGA + BGA')

        # inv(Hp + Hm) * (Hp - Hm) = I - 2 * inv(Hp + Hm) * Hm
        @views Dizi = Diz[block_idxs(U, r1), :]
        @. Dizi = -2 * GA
        @views Dizi[diagind(Dizi)] .+= 1
    end

    cone.hess_schur_fact =
        posdef_fact_copy!(Symmetric(cone.tempUU, :U), Symmetric(schur, :U), false)

    cone.inv_hess_prod_updated = true
    return
end

function inv_hess_prod!(
    prod::AbstractVecOrMat,
    arr::AbstractVecOrMat,
    cone::WSOSInterpEpiNormOne,
)
    cone.inv_hess_prod_updated || update_inv_hess_prod(cone)
    U = cone.U
    R = cone.R
    Diz = cone.tempURU2

    @inbounds @views begin
        p1 = prod[1:U, :]
        copyto!(p1, arr[1:U, :])
        for r in 2:R
            idxs = block_idxs(U, r)
            mul!(p1, Diz[block_idxs(U, r - 1), :]', arr[idxs, :], -1, true)
            ldiv!(prod[idxs, :], cone.hess_diag_facts[r - 1], arr[idxs, :])
        end
        ldiv!(cone.hess_schur_fact, p1)
        mul!(prod[(U + 1):end, :], Diz, p1, -1, true)
    end

    return prod
end

function dder3(cone::WSOSInterpEpiNormOne, dir::AbstractVector)
    @assert cone.grad_updated
    dder3 = cone.dder3
    dder3 .= 0
    U = cone.U
    R = cone.R

    @inbounds for k in eachindex(cone.Ps)
        LUk = cone.tempLU[k]
        @views for j in 1:(2 * R - 1)
            inner_partial_lambda!(LUk, cone.tempLL[k], cone.ΛLiP[k][j], dir, j, U)
            for u in 1:U
                add_inner!(dder3, sum(abs2, LUk[:, u]), u, j, U, R)
            end
        end
    end

    return dder3
end

# out = M * Diagonal(y), where y is v₁, v₁ + vᵣ or v₁ - vᵣ for inner index j
function inner_scale!(out::Matrix, M::AbstractMatrix, v::AbstractVector, j::Int, U::Int)
    @views v1 = v[1:U]
    @views vr = v[block_idxs(U, div(j + 2, 2))]
    if j == 1
        @. out = M * v1'
    elseif isodd(j)
        @. out = M * (v1 - vr)'
    else
        @. out = M * (v1 + vr)'
    end
    return out
end

# LUk = M * ΛLiPj, where M = ΛLiPj * Diagonal(y) * ΛLiPj' for y as in inner_scale!
function inner_partial_lambda!(
    LUk::Matrix,
    LLk::Matrix,
    ΛLiPj::Matrix,
    dir::AbstractVector,
    j::Int,
    U::Int,
)
    inner_scale!(LUk, ΛLiPj, dir, j, U)
    mul!(LLk, LUk, ΛLiPj')
    mul!(LUk, Hermitian(LLk), ΛLiPj)
    return LUk
end

# add the term t of inner index j at u to its derivative with respect to the point
function add_inner!(out::AbstractVector, t, u::Int, j::Int, U::Int, R::Int)
    if j == 1
        out[u] += (2 - R) * t
    else
        out[u] += t
        out[U * (div(j + 2, 2) - 1) + u] += (isodd(j) ? -t : t)
    end
    return out
end

function pretty_name(cone::WSOSInterpEpiNormOne)
    primalordual = !use_dual_barrier(cone) ? "dual " : ""
    conename = "interpolant-basis weighted sum-of-squares polynomial one norm"
    return primalordual * conename
end
