# spike: PSD roots of sparse columns from the rows of U^-1 in their support (arm A), and in
# addition the entries of the explicit Hessian for columns with one nonzero (arm B)
import Hypatia: Cones, Solvers, Models
using LinearAlgebra
const ARM = Ref(:master)
const OPS = Ref(0.0) # multiplications in forming the PSD blocks (roots, products, outer products)

# support of a symmetric matrix from its upper triangle
function support!(S::Vector{Int}, A::AbstractMatrix)
    d = size(A, 1); empty!(S)
    @inbounds for i in 1:d
        nz = false
        for k in 1:i; nz |= !iszero(A[k, i]); end
        for k in (i + 1):d; nz |= !iszero(A[i, k]); end
        nz && push!(S, i)
    end
    return S
end
const NROOT = Ref(0) # shows that this method runs
function Cones.sqrt_hess_prod!(prod::AbstractVecOrMat, arr::AbstractVecOrMat, cone::Cones.PosSemidefTri)
    R = eltype(cone.mat); NROOT[] += 1
    d = cone.side; U = cone.fact_mat.U; S = Int[]
    have_inv = false; Ui = cone.mat3
    c3 = (R <: Complex ? 4.0 : 1.0)
    for i in 1:size(arr, 2)
        Cones.svec_to_smat!(cone.mat4, view(arr, :, i), cone.rt2)
        if ARM[] != :master && size(arr, 2) > 1
            support!(S, cone.mat4); r = length(S)
            if r == 0
                fill!(view(prod, :, i), 0); continue
            elseif 4r <= d
                if !have_inv
                    copyto!(Ui, I); ldiv!(U, Ui); have_inv = true; OPS[] += c3 * d^3 / 3
                end
                A = Matrix(Hermitian(cone.mat4[S, S], :U)); P = Ui[S, :]
                mul!(cone.mat4, P', A * P)
                OPS[] += c3 * (r^2 * d + r * d^2)
                Cones.smat_to_svec!(view(prod, :, i), cone.mat4, cone.rt2); continue
            end
        end
        LinearAlgebra.copytri!(cone.mat4, 'U', true)
        rdiv!(cone.mat4, U); ldiv!(U', cone.mat4)
        OPS[] += c3 * d^3
        Cones.smat_to_svec!(view(prod, :, i), cone.mat4, cone.rt2)
    end
    return prod
end
# arm B: M[u, u] from the entries of H = X^-1 (x) X^-1, M[u, w] from Hessian products, M[w, w] from roots
struct Plan; unit::Vector{Int}; row::Vector{Int}; ij::Vector{Tuple{Int, Int}}; val::Vector{Float64}; rest::Vector{Int}; end
const PLANS = IdDict{Any, Any}()
function plan(cone, G, n)
    get!(PLANS, cone) do
        (cone isa Cones.PosSemidefTri{Float64, Float64}) || return nothing
        cnt = [count(!iszero, view(G, :, j)) for j in 1:n]
        u = findall(==(1), cnt)
        (length(u) >= 2 && 2 * length(u) >= count(>(0), cnt)) || return nothing
        row = [findfirst(!iszero, view(G, :, j)) for j in u]
        ij = [(j = ceil(Int, (sqrt(8r + 1) - 1) / 2); (r - div(j * (j - 1), 2), j)) for r in row]
        return Plan(u, row, ij, [G[r, j] for (r, j) in zip(row, u)], findall(>(1), cnt))
    end
end
function add_units!(lhs, W::Matrix{Float64}, p::Plan)
    rt2 = sqrt(2.0)
    @inbounds for b in eachindex(p.unit)
        (k, l) = p.ij[b]; J = p.unit[b]; vb = p.val[b] * (k == l ? 1.0 : rt2)
        for a in 1:b
            (i, j) = p.ij[a]
            x = (W[i, k] * W[j, l] + W[i, l] * W[j, k]) / 2
            lhs[p.unit[a], J] += p.val[a] * (i == j ? 1.0 : rt2) * vb * x
        end
    end
    OPS[] += length(p.unit)^2 * 2.0
end
function add_block!(lhs, G, cone, p::Plan)
    q = size(G, 1)
    Cones.grad(cone); W = LinearAlgebra.copytri!(cone.inv_mat, 'U', true)
    add_units!(lhs, W, p)
    if !isempty(p.rest)
        Gw = G[:, p.rest]; B = zeros(q, length(p.rest))
        Cones.sqrt_hess_prod!(B, Gw, cone)
        M = B' * B; OPS[] += q * length(p.rest)^2 / 2
        P = Cones.hess_prod!(similar(B), Gw, cone); OPS[] += 2.0 * cone.side^3 * length(p.rest)
        @inbounds for (b, j) in enumerate(p.rest)
            for (a, i) in enumerate(p.rest); i <= j && (lhs[i, j] += M[a, b]); end
            for (a, i) in enumerate(p.unit); lhs[min(i, j), max(i, j)] += p.val[a] * P[p.row[a], b]; end
        end
    end
end
const S = Solvers
function S.update_lhs_fact(syssolver::S.QRCholDenseSystemSolver{T}, solver::S.Solver{T}) where {T <: Real}
    model = solver.model
    lhs = syssolver.lhs_sub.data
    cones = model.cones
    use = syssolver.use_sqrt_hess_cones
    (HGQ2, GQ2_k, HGQ2_k) = (syssolver.HGQ2, syssolver.GQ2_k, syssolver.HGQ2_k)
    nmp = size(lhs, 1)
    plans = [ARM[] == :B ? plan(cones[k], GQ2_k[k], nmp) : nothing for k in eachindex(cones)]
    for k in eachindex(cones)
        use[k] = isnothing(plans[k]) && Cones.use_sqrt_hess_oracles(nmp, cones[k])
    end
    if any(use)
        idx = 1
        for k in eachindex(cones)
            use[k] || continue
            q_k = length(model.cone_idxs[k])
            @views prod_k = HGQ2[idx:(idx + q_k - 1), :]
            if Cones.use_dual_barrier(cones[k])
                Cones.inv_sqrt_hess_prod!(prod_k, GQ2_k[k], cones[k])
            else
                Cones.sqrt_hess_prod!(prod_k, GQ2_k[k], cones[k])
            end
            cones[k] isa Cones.PosSemidefTri && (OPS[] += q_k * nmp^2 / 2)
            idx += q_k
        end
        @views S.outer_prod!(HGQ2[1:(idx - 1), :], lhs, true, false)
    else
        fill!(lhs, 0)
    end
    for k in eachindex(cones)
        use[k] && continue
        if isnothing(plans[k])
            S.block_hess_prod!(HGQ2_k[k], GQ2_k[k], cones[k])
            mul!(lhs, GQ2_k[k]', HGQ2_k[k], true, true)
        else
            add_block!(lhs, GQ2_k[k], cones[k], plans[k])
        end
    end
    solver.time_upfact += @elapsed syssolver.fact = S.posdef_fact_copy!(syssolver.lhs_sub_fact, syssolver.lhs_sub)
    S.issuccess(syssolver.fact) || println("positive definite linear system factorization failed")
    return
end
