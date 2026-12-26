#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
QR+Cholesky linear system solver

the setup of the solver eliminates the primal equalities from the model with a QR factorization
of A', so here A is empty. Solves the system in common.jl by first eliminating s, kap, and tau as
for SymIndef in blocks.jl, then z, which leaves G' H G x = r, as described by S10.3 of
http://www.seas.ucla.edu/~vandenbe/publications/coneprog.pdf

TODO iterative refinement for 3x3 solution
=#

abstract type QRCholSystemSolver{T <: Real} <: SystemSolver{T} end

eliminates_equalities(::QRCholSystemSolver) = true

# per-cone part of the subsystem 3 right-hand side, separate so the cone has a concrete type
function setup_rhs3_k(
    ::QRCholSystemSolver{T},
    cone_k::Cones.Cone{T},
    k::Int,
    rhs::Point{T},
    sol::Point{T},
    rhs_sub::Point{T},
) where {T <: Real}
    rhs_z_k = rhs.z_views[k]
    rhs_s_k = rhs.s_views[k]
    rhs_sub_z_k = rhs_sub.z_views[k]
    if Cones.use_dual_barrier(cone_k)
        z_temp_k = sol.z_views[k]
        @. z_temp_k = -rhs_z_k - rhs_s_k
        Cones.inv_hess_prod!(rhs_sub_z_k, z_temp_k, cone_k)
    else
        Cones.hess_prod!(rhs_sub_z_k, rhs_z_k, cone_k)
        axpby!(-1, rhs_s_k, -1, rhs_sub_z_k)
    end
    return
end

function solve_subsystem3(
    syssolver::QRCholSystemSolver{T},
    solver::Solver{T},
    sol::Point{T},
    rhs::Point{T},
) where {T <: Real}
    model = solver.model
    copyto!(sol.vec, rhs.vec)
    (x, z) = (sol.x, sol.z)

    if !isempty(x)
        copyto!(syssolver.xGz, x)
        mul!(syssolver.xGz, model.G', z, true, true)
        ldiv!(x, syssolver.fact, syssolver.xGz)
    end

    mul!(syssolver.Gx, model.G, x)
    for (k, cone_k) in enumerate(model.cones)
        block_hess_prod_k!(syssolver.HGx_k, syssolver.Gx_k, k, cone_k)
    end

    axpby!(true, syssolver.HGx, -1, z)

    return sol
end

function block_hess_prod!(
    prod_k::AbstractVecOrMat{T},
    arr_k::AbstractVecOrMat{T},
    cone_k::Cones.Cone{T},
) where {T <: Real}
    if Cones.use_dual_barrier(cone_k)
        Cones.inv_hess_prod!(prod_k, arr_k, cone_k)
    else
        Cones.hess_prod!(prod_k, arr_k, cone_k)
    end
    return
end

# block_hess_prod! on the k-th views, taking the vectors of views so that the views
# are not allocated to pass them to a call that dispatches on the cone type
function block_hess_prod_k!(
    prods::Vector{<:AbstractMatrix{T}},
    arrs::Vector{<:AbstractMatrix{T}},
    k::Int,
    cone_k::Cones.Cone{T},
) where {T <: Real}
    block_hess_prod!(prods[k], arrs[k], cone_k)
    return
end

#=
direct dense
=#

# rows of a dense matrix for one cone
const BlockView{T} =
    SubArray{T, 2, Matrix{T}, Tuple{UnitRange{Int}, Base.Slice{Base.OneTo{Int}}}, false}

mutable struct QRCholDenseSystemSolver{T <: Real} <: QRCholSystemSolver{T}
    lhs_sub::Symmetric{T, Matrix{T}}
    lhs_sub_fact::Symmetric{T, Matrix{T}}
    fact::Factorization{T}

    rhs_sub::Point{T}
    sol_sub::Point{T}
    sol_const::Point{T}
    rhs_const::Point{T}

    use_sqrt_hess_cones::Vector{Bool}
    HG::Matrix{T}
    xGz::Vector{T}
    Gx::Vector{T}
    HGx::Vector{T}
    G_k::Vector{BlockView{T}}
    HG_k::Vector{BlockView{T}}
    Gx_k::Vector{BlockView{T}}
    HGx_k::Vector{BlockView{T}}

    function QRCholDenseSystemSolver{T}() where {T <: Real}
        syssolver = new{T}()
        return syssolver
    end
end

function load(syssolver::QRCholDenseSystemSolver{T}, solver::Solver{T}) where {T <: Real}
    model = solver.model
    (n, q) = (model.n, model.q)
    cone_idxs = model.cone_idxs
    @assert iszero(model.p)

    syssolver.lhs_sub = Symmetric(zeros(T, n, n), :U)
    syssolver.lhs_sub_fact = zero(syssolver.lhs_sub)

    syssolver.use_sqrt_hess_cones = falses(length(cone_idxs))
    # products of the Hessians with a dense matrix are faster, whatever the density
    G = convert(Matrix{T}, model.G)
    syssolver.HG = zeros(T, q, n)
    syssolver.xGz = zeros(T, n)
    syssolver.Gx = zeros(T, q)
    syssolver.HGx = zeros(T, q)
    syssolver.G_k = [view(G, idxs, :) for idxs in cone_idxs]
    syssolver.HG_k = [view(syssolver.HG, idxs, :) for idxs in cone_idxs]
    syssolver.Gx_k = [view(syssolver.Gx, idxs, :) for idxs in cone_idxs]
    syssolver.HGx_k = [view(syssolver.HGx, idxs, :) for idxs in cone_idxs]

    setup_point_sub(syssolver, model)

    return syssolver
end

function update_lhs(
    syssolver::QRCholDenseSystemSolver{T},
    solver::Solver{T},
) where {T <: Real}
    model = solver.model

    # update LHS and factorization
    if !iszero(model.n)
        update_lhs_fact(syssolver, solver) || return false
    end

    # update solution for fixed c,b,h part
    rhs_const = syssolver.rhs_const
    @inbounds for (k, cone_k) in enumerate(model.cones)
        @views h_k = model.h[model.cone_idxs[k]]
        block_hess_prod!(rhs_const.z_views[k], h_k, cone_k)
    end
    solve_subsystem3(syssolver, solver, syssolver.sol_const, rhs_const)

    return true
end

function update_lhs_fact(
    syssolver::QRCholDenseSystemSolver{T},
    solver::Solver{T},
) where {T <: Real}
    model = solver.model
    lhs = syssolver.lhs_sub.data
    cones = model.cones
    use_sqrt_hess_cones = syssolver.use_sqrt_hess_cones
    HG = syssolver.HG
    G_k = syssolver.G_k
    HG_k = syssolver.HG_k

    @inbounds for k in eachindex(cones)
        use_sqrt_hess_cones[k] = Cones.use_sqrt_hess_oracles(model.n, cones[k])
    end

    # sqrt cones
    if any(use_sqrt_hess_cones)
        idx = 1
        @inbounds for k in eachindex(cones)
            use_sqrt_hess_cones[k] || continue
            cone_k = cones[k]
            arr_k = G_k[k]
            q_k = length(model.cone_idxs[k])
            @views prod_k = HG[idx:(idx + q_k - 1), :]
            if Cones.use_dual_barrier(cone_k)
                Cones.inv_sqrt_hess_prod!(prod_k, arr_k, cone_k)
            else
                Cones.sqrt_hess_prod!(prod_k, arr_k, cone_k)
            end
            idx += q_k
        end
        @views outer_prod!(HG[1:(idx - 1), :], lhs, true, false)
    else
        fill!(lhs, 0)
    end

    # not sqrt cones
    @inbounds for k in eachindex(cones)
        use_sqrt_hess_cones[k] && continue
        arr_k = G_k[k]
        prod_k = HG_k[k]
        block_hess_prod!(prod_k, arr_k, cones[k])
        mul!(lhs, arr_k', prod_k, true, true)
    end

    # TODO try equilibration, iterative refinement etc like posvx/sysvx
    solver.time_upfact += @elapsed syssolver.fact =
        posdef_fact_copy!(syssolver.lhs_sub_fact, syssolver.lhs_sub)

    return issuccess(syssolver.fact)
end
