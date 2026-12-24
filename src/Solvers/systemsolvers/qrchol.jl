#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
QR+Cholesky linear system solver
requires precomputed QR factorization of A'

solves linear system in naive.jl by first eliminating s, kap, and tau via the
method in the symindef solver, then reducing the 3x3 symmetric indefinite system
to a series of low-dimensional operations via a procedure similar to that
described by S10.3 of
http://www.seas.ucla.edu/~vandenbe/publications/coneprog.pdf

TODO iterative refinement for 3x3 solution
=#

abstract type QRCholSystemSolver{T <: Real} <: SystemSolver{T} end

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
    x = sol.x
    y = sol.y
    z = sol.z

    copyto!(syssolver.QpbxGHbz, x)
    mul!(syssolver.QpbxGHbz, model.G', z, true, true)

    if !iszero(model.p)
        lmul!(solver.Ap_fact.Q', syssolver.QpbxGHbz)
        ldiv!(solver.Ap_fact.R', y)
        @views copyto!(sol.vec[1:(model.p)], y)

        if !isempty(syssolver.Q2div)
            mul!(syssolver.GQ1x, syssolver.GQ1, y)
            for (k, cone_k) in enumerate(model.cones)
                block_hess_prod_k!(syssolver.HGQ1x_k, syssolver.GQ1x_k, k, cone_k)
            end
            mul!(syssolver.Q2div, syssolver.GQ2', syssolver.HGQ1x, -1, true)
        end
    end

    if !isempty(syssolver.Q2div)
        @views x_sub2 = sol.vec[(model.p + 1):(model.n)]
        ldiv!(x_sub2, syssolver.fact, syssolver.Q2div)
    end

    iszero(model.p) || lmul!(solver.Ap_fact.Q, x)

    mul!(syssolver.Gx, model.G, x)
    for (k, cone_k) in enumerate(model.cones)
        block_hess_prod_k!(syssolver.HGx_k, syssolver.Gx_k, k, cone_k)
    end

    axpby!(true, syssolver.HGx, -1, z)

    if !iszero(model.p)
        copyto!(y, syssolver.Q1pbxGHbz)
        mul!(y, syssolver.GQ1', syssolver.HGx, -1, true)
        ldiv!(solver.Ap_fact.R, y)
    end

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

mutable struct QRCholDenseSystemSolver{T <: Real} <: QRCholSystemSolver{T}
    lhs_sub::Symmetric{T, Matrix{T}}
    lhs_sub_fact::Symmetric{T, Matrix{T}}
    fact::Factorization{T}

    rhs_sub::Point{T}
    sol_sub::Point{T}
    sol_const::Point{T}
    rhs_const::Point{T}

    GQ1::AbstractMatrix{T}
    GQ2::AbstractMatrix{T}
    QpbxGHbz::Vector{T}
    Q1pbxGHbz::SubArray{T, 1, Vector{T}, Tuple{UnitRange{Int}}, true}
    Q2div::SubArray{T, 1, Vector{T}, Tuple{UnitRange{Int}}, true}
    GQ1x::Vector{T}
    HGQ1x::Vector{T}
    HGQ2::Matrix{T}
    Gx::Vector{T}
    HGx::Vector{T}
    HGQ1x_k::Vector{BlockView{T}}
    GQ1x_k::Vector{BlockView{T}}
    used_cols::Vector{Union{UnitRange{Int}, Vector{Int}}}
    GQ2_k::Vector
    HGx_k::Vector{BlockView{T}}
    Gx_k::Vector{BlockView{T}}

    function QRCholDenseSystemSolver{T}() where {T <: Real}
        syssolver = new{T}()
        return syssolver
    end
end

function load(syssolver::QRCholDenseSystemSolver{T}, solver::Solver{T}) where {T <: Real}
    model = solver.model
    (n, p, q) = (model.n, model.p, model.q)
    nmp = n - p
    cone_idxs = model.cone_idxs

    syssolver.lhs_sub = Symmetric(zeros(T, nmp, nmp), :U)
    syssolver.lhs_sub_fact = zero(syssolver.lhs_sub)

    GQ = (iszero(p) ? model.G : mul_G_Q(model.G, solver.Ap_fact.Q))

    GQ2 = syssolver.GQ2 = (iszero(p) ? GQ : GQ[:, (p + 1):end])
    syssolver.HGQ2 = zeros(T, q, nmp)
    syssolver.QpbxGHbz = zeros(T, n)
    syssolver.Q2div = view(syssolver.QpbxGHbz, (p + 1):n)
    syssolver.Gx = zeros(T, q)
    syssolver.HGx = zeros(T, q)
    syssolver.used_cols = map(cone_idxs) do idxs
        cols = findall(j -> any(!iszero, view(GQ2, idxs, j)), 1:nmp)
        return (skip_zero_cols(length(idxs), length(cols), nmp, false) ? cols : 1:nmp)
    end
    syssolver.GQ2_k = map(cone_idxs, syssolver.used_cols) do idxs, cols
        cols isa UnitRange && return view(GQ2, idxs, cols)
        # a view of the copy, so that a dense G gives the cone oracles only one type
        return view(Matrix(view(GQ2, idxs, cols)), 1:length(idxs), 1:length(cols))
    end
    syssolver.HGx_k = [view(syssolver.HGx, idxs, 1:1) for idxs in cone_idxs]
    syssolver.Gx_k = [view(syssolver.Gx, idxs, 1:1) for idxs in cone_idxs]

    if !iszero(p)
        syssolver.GQ1 = GQ[:, 1:p]
        syssolver.Q1pbxGHbz = view(syssolver.QpbxGHbz, 1:p)
        syssolver.GQ1x = zeros(T, q)
        syssolver.HGQ1x = zeros(T, q)
        syssolver.HGQ1x_k = [view(syssolver.HGQ1x, idxs, 1:1) for idxs in cone_idxs]
        syssolver.GQ1x_k = [view(syssolver.GQ1x, idxs, 1:1) for idxs in cone_idxs]
    end

    setup_point_sub(syssolver, model)

    return syssolver
end

# whether multiplying only the m of n columns of G Q2 with nonzeros in the q rows of a cone is
# faster than multiplying all: the outer product takes q m² / 2 multiply-adds with a square root
# and q m² without, and adding an element of its triangle to the LHS takes as long as about 25
function skip_zero_cols(q::Int, m::Int, n::Int, use_sqrt::Bool)
    num_rows = (use_sqrt ? q : 2q)
    return (num_rows + 25) * abs2(m) < num_rows * abs2(n)
end

function update_lhs(
    syssolver::QRCholDenseSystemSolver{T},
    solver::Solver{T},
) where {T <: Real}
    model = solver.model

    # update LHS and factorization
    isempty(syssolver.Q2div) || update_lhs_fact(syssolver, solver)

    # update solution for fixed c,b,h part
    rhs_const = syssolver.rhs_const
    @inbounds for (k, cone_k) in enumerate(model.cones)
        @views h_k = model.h[model.cone_idxs[k]]
        block_hess_prod!(rhs_const.z_views[k], h_k, cone_k)
    end
    solve_subsystem3(syssolver, solver, syssolver.sol_const, rhs_const)

    return syssolver
end

# lhs = Σₖ (G Q2)ₖ' Hₖ (G Q2)ₖ over the cones (upper triangle)
function update_lhs_fact(
    syssolver::QRCholDenseSystemSolver{T},
    solver::Solver{T},
) where {T <: Real}
    model = solver.model
    (; GQ2, HGQ2, GQ2_k, used_cols) = syssolver
    lhs = syssolver.lhs_sub.data
    workspace = syssolver.lhs_sub_fact.data # overwritten before the factorization
    nmp = size(lhs, 1)
    fill!(lhs, 0)

    # square root products with all columns are stacked in HGQ2, for one outer product
    num_rows = 0
    @inbounds for (k, cone_k) in enumerate(model.cones)
        (idxs, cols, arr_k) = (model.cone_idxs[k], used_cols[k], GQ2_k[k])
        isempty(cols) && continue
        # as before, this depends on nmp and not on the number of used columns
        use_sqrt = Cones.use_sqrt_hess_oracles(nmp, cone_k)
        if length(cols) < nmp && !skip_zero_cols(length(idxs), length(cols), nmp, use_sqrt)
            (cols, arr_k) = (1:nmp, view(GQ2, idxs, 1:nmp))
        end
        (q_k, m) = (length(idxs), length(cols))
        prod_k = view(HGQ2, num_rows .+ (1:q_k), 1:m)

        if !use_sqrt
            block_hess_prod!(prod_k, arr_k, cone_k)
        elseif Cones.use_dual_barrier(cone_k)
            Cones.inv_sqrt_hess_prod!(prod_k, arr_k, cone_k)
        else
            Cones.sqrt_hess_prod!(prod_k, arr_k, cone_k)
        end

        if m < nmp
            block = view(workspace, 1:m, 1:m)
            use_sqrt ? outer_prod!(prod_k, block, true, false) : mul!(block, arr_k', prod_k)
            add_block!(lhs, block, cols)
        elseif use_sqrt
            num_rows += q_k
        else
            mul!(lhs, arr_k', prod_k, true, true)
        end
    end
    outer_prod!(view(HGQ2, 1:num_rows, 1:nmp), lhs, true, true)

    # TODO try equilibration, iterative refinement etc like posvx/sysvx
    solver.time_upfact += @elapsed syssolver.fact =
        posdef_fact_copy!(syssolver.lhs_sub_fact, syssolver.lhs_sub)

    if !issuccess(syssolver.fact)
        println("positive definite linear system factorization failed")
    end

    return
end

# add the upper triangle of a block to the given rows and columns of the LHS
function add_block!(lhs::Matrix, block::AbstractMatrix, cols::AbstractVector{Int})
    @inbounds for (j, col_j) in enumerate(cols), i in 1:j
        lhs[cols[i], col_j] += block[i, j]
    end
    return lhs
end
