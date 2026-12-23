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

# rows of a dense matrix for one cone
const BlockView{T} =
    SubArray{T, 2, Matrix{T}, Tuple{UnitRange{Int}, Base.Slice{Base.OneTo{Int}}}, false}

# cones whose blocks of G Q2 are zero outside the columns `cols`
struct ConeGroup{T <: Real}
    cone_idxs::Vector{Int}
    cols::Vector{Int}
    use_sqrt_hess::Vector{Bool}
    GQ2_k::Vector
    HGQ2::Matrix{T}
    HGQ2_k::Vector{BlockView{T}}
end

function ConeGroup(
    cone_idxs::Vector{Int},
    cols::Vector{Int},
    GQ2::AbstractMatrix{T},
    row_idxs::Vector{UnitRange{Int}}, # rows of GQ2 for each cone
) where {T <: Real}
    HGQ2 = zeros(T, sum(length, row_idxs; init = 0), length(cols))
    GQ2_k = [view(GQ2, idxs, :) for idxs in row_idxs]
    HGQ2_k = [view(HGQ2, idxs, :) for idxs in stack_idxs(row_idxs)]
    return ConeGroup{T}(cone_idxs, cols, falses(length(cone_idxs)), GQ2_k, HGQ2, HGQ2_k)
end

# the ranges with the lengths of the given ones that follow each other from 1
function stack_idxs(idxs::Vector{UnitRange{Int}})
    stops = cumsum(length.(idxs))
    return [(stop - length(idx) + 1):stop for (stop, idx) in zip(stops, idxs)]
end

mutable struct QRCholDenseSystemSolver{T <: Real} <: QRCholSystemSolver{T}
    lhs_sub::Symmetric{T, Matrix{T}}
    lhs_sub_fact::Symmetric{T, Matrix{T}}
    fact::Factorization{T}

    rhs_sub::Point{T}
    sol_sub::Point{T}
    sol_const::Point{T}
    rhs_const::Point{T}

    cone_groups::Vector{ConeGroup{T}}
    GQ1::AbstractMatrix{T}
    GQ2::AbstractMatrix{T}
    QpbxGHbz::Vector{T}
    Q1pbxGHbz::SubArray{T, 1, Vector{T}, Tuple{UnitRange{Int}}, true}
    Q2div::SubArray{T, 1, Vector{T}, Tuple{UnitRange{Int}}, true}
    GQ1x::Vector{T}
    HGQ1x::Vector{T}
    Gx::Vector{T}
    HGx::Vector{T}
    HGQ1x_k::Vector{BlockView{T}}
    GQ1x_k::Vector{BlockView{T}}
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

    syssolver.GQ2 = (iszero(p) ? GQ : GQ[:, (p + 1):end])
    syssolver.cone_groups = group_cones(syssolver.GQ2, cone_idxs)
    syssolver.QpbxGHbz = zeros(T, n)
    syssolver.Q2div = view(syssolver.QpbxGHbz, (p + 1):n)
    syssolver.Gx = zeros(T, q)
    syssolver.HGx = zeros(T, q)
    syssolver.HGx_k = [view(syssolver.HGx, idxs, :) for idxs in cone_idxs]
    syssolver.Gx_k = [view(syssolver.Gx, idxs, :) for idxs in cone_idxs]

    if !iszero(p)
        syssolver.GQ1 = GQ[:, 1:p]
        syssolver.Q1pbxGHbz = view(syssolver.QpbxGHbz, 1:p)
        syssolver.GQ1x = zeros(T, q)
        syssolver.HGQ1x = zeros(T, q)
        syssolver.HGQ1x_k = [view(syssolver.HGQ1x, idxs, :) for idxs in cone_idxs]
        syssolver.GQ1x_k = [view(syssolver.GQ1x, idxs, :) for idxs in cone_idxs]
    end

    setup_point_sub(syssolver, model)

    return syssolver
end

# Group the cones by the nonzero columns of their blocks of G Q2. The outer product for q rows
# and m of the n columns takes q m² / 2 multiplications instead of q n² / 2, but adding it to
# the matrix takes about as long as 25 more rows. The first group has all columns, and the
# cones for which their own columns do not pay off
function group_cones(
    GQ2::AbstractMatrix{T},
    cone_idxs::Vector{UnitRange{Int}},
) where {T <: Real}
    n = size(GQ2, 2)
    cones_of_cols = Dict{Vector{Int}, Vector{Int}}()
    for (k, idxs) in enumerate(cone_idxs)
        cols = findall(j -> any(!iszero, view(GQ2, idxs, j)), 1:n)
        push!(get!(cones_of_cols, cols, Int[]), k)
    end

    first_ks = Int[]
    groups = ConeGroup{T}[]
    for (cols, ks) in cones_of_cols
        q = sum(length, cone_idxs[ks])
        if (q + 25) * abs2(length(cols)) >= q * abs2(n)
            append!(first_ks, ks)
        elseif !isempty(cols)
            rows = reduce(vcat, cone_idxs[ks])
            push!(groups, ConeGroup(ks, cols, GQ2[rows, cols], stack_idxs(cone_idxs[ks])))
        end
    end
    sort!(groups, by = group -> first(group.cone_idxs))
    sort!(first_ks)
    return pushfirst!(groups, ConeGroup(first_ks, collect(1:n), GQ2, cone_idxs[first_ks]))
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

# lhs = Σₖ (G Q2)ₖ' Hₖ (G Q2)ₖ over the cones of a group, for its columns (upper triangle)
function group_outer_prod!(
    lhs::AbstractMatrix{T},
    group::ConeGroup{T},
    cones::Vector{Cones.Cone{T}},
) where {T <: Real}
    (; cone_idxs, use_sqrt_hess, GQ2_k, HGQ2, HGQ2_k) = group
    for (i, k) in enumerate(cone_idxs)
        use_sqrt_hess[i] = Cones.use_sqrt_hess_oracles(size(lhs, 1), cones[k])
    end

    # sqrt cones
    if any(use_sqrt_hess)
        idx = 1
        @inbounds for (i, k) in enumerate(cone_idxs)
            use_sqrt_hess[i] || continue
            cone_k = cones[k]
            arr_k = GQ2_k[i]
            q_k = size(arr_k, 1)
            @views prod_k = HGQ2[idx:(idx + q_k - 1), :]
            if Cones.use_dual_barrier(cone_k)
                Cones.inv_sqrt_hess_prod!(prod_k, arr_k, cone_k)
            else
                Cones.sqrt_hess_prod!(prod_k, arr_k, cone_k)
            end
            idx += q_k
        end
        @views outer_prod!(HGQ2[1:(idx - 1), :], lhs, true, false)
    else
        fill!(lhs, 0)
    end

    # not sqrt cones
    @inbounds for (i, k) in enumerate(cone_idxs)
        use_sqrt_hess[i] && continue
        block_hess_prod!(HGQ2_k[i], GQ2_k[i], cones[k])
        mul!(lhs, GQ2_k[i]', HGQ2_k[i], true, true)
    end
    return lhs
end

function update_lhs_fact(
    syssolver::QRCholDenseSystemSolver{T},
    solver::Solver{T},
) where {T <: Real}
    (; lhs_sub, lhs_sub_fact, cone_groups) = syssolver
    lhs = lhs_sub.data
    cones = solver.model.cones

    group_outer_prod!(lhs, cone_groups[1], cones)
    for group in Iterators.drop(cone_groups, 1)
        cols = group.cols
        # lhs_sub_fact is overwritten before it is factorized
        lhs_group = view(lhs_sub_fact.data, eachindex(cols), eachindex(cols))
        group_outer_prod!(lhs_group, group, cones)
        @inbounds for (j, col_j) in enumerate(cols), i in 1:j
            lhs[cols[i], col_j] += lhs_group[i, j]
        end
    end

    # TODO try equilibration, iterative refinement etc like posvx/sysvx
    solver.time_upfact += @elapsed syssolver.fact = posdef_fact_copy!(lhs_sub_fact, lhs_sub)

    if !issuccess(syssolver.fact)
        println("positive definite linear system factorization failed")
    end

    return
end
