#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
QR+Cholesky linear system solver

the setup of the solver eliminates the primal equalities from the model with a QR factorization
of A', so here A is empty. Solves the system in common.jl by first eliminating s, kap, and tau as
for SymIndef in blocks.jl, which leaves
G'*z = xrhs
G*x - W\z = zrhs
where W_k is mu*H_k (pr bar) or (mu*H_k)^-1 (du bar). There are two ways to reduce this to a system
with a positive definite matrix, of dimension n or q - n, and we use the smaller one:
- PrimalProjection eliminates z, which leaves G'*W*G*x = r, as described by S10.3 of
http://www.seas.ucla.edu/~vandenbe/publications/coneprog.pdf
- DualProjection eliminates x, which leaves N'*W^-1*N*v = r, where the columns of N are a basis of
the null space of G', and z = z0 + N*v for a solution z0 of the first equations

TODO iterative refinement for 3x3 solution
=#

abstract type QRCholSystemSolver{T <: Real} <: SystemSolver{T} end

eliminates_equalities(::QRCholSystemSolver) = true

# product with W_k, or with its inverse
function block_hess_prod!(
    prod_k::AbstractVecOrMat{T},
    arr_k::AbstractVecOrMat{T},
    cone_k::Cones.Cone{T},
    use_inv::Bool,
) where {T <: Real}
    if Cones.use_dual_barrier(cone_k) == use_inv
        Cones.hess_prod!(prod_k, arr_k, cone_k)
    else
        Cones.inv_hess_prod!(prod_k, arr_k, cone_k)
    end
    return
end

# products with a factor F_k of W_k = F_k'*F_k, or of its inverse
function block_sqrt_hess_prod!(
    prod_k::AbstractVecOrMat{T},
    arr_k::AbstractVecOrMat{T},
    cone_k::Cones.Cone{T},
    use_inv::Bool,
) where {T <: Real}
    if Cones.use_dual_barrier(cone_k) == use_inv
        Cones.sqrt_hess_prod!(prod_k, arr_k, cone_k)
    else
        Cones.inv_sqrt_hess_prod!(prod_k, arr_k, cone_k)
    end
    return
end

# block_hess_prod! on the k-th views, taking the vectors of views so that the views
# are not allocated to pass them to a call that dispatches on the cone type
function block_hess_prod_k!(
    prods::Vector{<:AbstractVecOrMat{T}},
    arrs::Vector{<:AbstractVecOrMat{T}},
    k::Int,
    cone_k::Cones.Cone{T},
    use_inv::Bool,
) where {T <: Real}
    block_hess_prod!(prods[k], arrs[k], cone_k, use_inv)
    return
end

#=
matrix B'*W*B, or B'*W^-1*B, for a dense matrix B
=#

# rows of a dense matrix for one cone
const BlockView{T} =
    SubArray{T, 2, Matrix{T}, Tuple{UnitRange{Int}, Base.Slice{Base.OneTo{Int}}}, false}

mutable struct ProjectedHessian{T <: Real}
    const use_inv::Bool
    const B_k::Vector{BlockView{T}}
    const WB::Matrix{T}
    const WB_k::Vector{BlockView{T}}
    const use_sqrt_hess_cones::Vector{Bool}
    const lhs::Symmetric{T, Matrix{T}}
    const lhs_fact::Symmetric{T, Matrix{T}}
    fact::Factorization{T}

    function ProjectedHessian{T}(
        B::Matrix{T},
        cone_idxs::Vector{UnitRange{Int}},
        use_inv::Bool,
    ) where {T <: Real}
        WB = zero(B)
        rows(M) = [view(M, idxs, :) for idxs in cone_idxs]
        dim = size(B, 2)
        lhs = Symmetric(zeros(T, dim, dim), :U)
        use_sqrt = falses(length(cone_idxs))
        return new{T}(use_inv, rows(B), WB, rows(WB), use_sqrt, lhs, zero(lhs))
    end
end

# return whether the factorization succeeded
function update_fact(hess::ProjectedHessian{T}, solver::Solver{T}) where {T <: Real}
    (; use_inv, B_k, WB, WB_k, use_sqrt_hess_cones) = hess
    lhs = hess.lhs.data
    cones = solver.model.cones
    isempty(lhs) && return true

    @inbounds for k in eachindex(cones)
        use_sqrt_hess_cones[k] = Cones.use_sqrt_hess_oracles(size(lhs, 1), cones[k])
    end

    # sqrt cones
    if any(use_sqrt_hess_cones)
        idx = 1
        @inbounds for k in eachindex(cones)
            use_sqrt_hess_cones[k] || continue
            q_k = size(B_k[k], 1)
            @views prod_k = WB[idx:(idx + q_k - 1), :]
            block_sqrt_hess_prod!(prod_k, B_k[k], cones[k], use_inv)
            idx += q_k
        end
        @views outer_prod!(WB[1:(idx - 1), :], lhs, true, false)
    else
        fill!(lhs, 0)
    end

    # not sqrt cones
    @inbounds for k in eachindex(cones)
        use_sqrt_hess_cones[k] && continue
        block_hess_prod_k!(WB_k, B_k, k, cones[k], use_inv)
        mul!(lhs, B_k[k]', WB_k[k], true, true)
    end

    # TODO try equilibration, iterative refinement etc like posvx/sysvx
    solver.time_upfact += @elapsed hess.fact = posdef_fact_copy!(hess.lhs_fact, hess.lhs)
    return issuccess(hess.fact)
end

#=
primal projection, where rhs.z is multiplied by W, since W*W^-1 cancels for the part from s
=#

struct PrimalProjection{T <: Real}
    hess::ProjectedHessian{T}
    xGz::Vector{T}
    Gx::Vector{T}
    HGx::Vector{T}
    Gx_k::Vector{BlockView{T}}
    HGx_k::Vector{BlockView{T}}
end

function PrimalProjection(G::Matrix{T}, cone_idxs::Vector{UnitRange{Int}}) where {T <: Real}
    (q, n) = size(G)
    (Gx, HGx) = (zeros(T, q), zeros(T, q))
    return PrimalProjection{T}(
        ProjectedHessian{T}(G, cone_idxs, false),
        zeros(T, n),
        Gx,
        HGx,
        [view(Gx, idxs, :) for idxs in cone_idxs],
        [view(HGx, idxs, :) for idxs in cone_idxs],
    )
end

function setup_rhs_const(::PrimalProjection, model::Models.Model, rhs_const::Point)
    @inbounds for (k, cone_k) in enumerate(model.cones)
        @views h_k = model.h[model.cone_idxs[k]]
        block_hess_prod!(rhs_const.z_views[k], h_k, cone_k, false)
    end
    return
end

# per-cone part of the subsystem 3 right-hand side, separate so the cone has a concrete type
function setup_rhs3_k(
    ::PrimalProjection{T},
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
    projection::PrimalProjection{T},
    model::Models.Model{T},
    sol::Point{T},
    rhs::Point{T},
) where {T <: Real}
    (; hess, xGz, Gx, HGx, Gx_k, HGx_k) = projection
    copyto!(sol.vec, rhs.vec)
    (x, z) = (sol.x, sol.z)

    if !isempty(x)
        copyto!(xGz, x)
        mul!(xGz, model.G', z, true, true)
        ldiv!(x, hess.fact, xGz)
    end

    mul!(Gx, model.G, x)
    for (k, cone_k) in enumerate(model.cones)
        block_hess_prod_k!(HGx_k, Gx_k, k, cone_k, false)
    end
    axpby!(true, HGx, -1, z)
    return sol
end

#=
dual projection, where with the QR factorization G = Q*[R; 0], the columns of N are the last ones of Q
=#

struct DualProjection{T <: Real}
    hess::ProjectedHessian{T}
    Q::LinearAlgebra.AbstractQ{T}
    R::UpperTriangular{T, Matrix{T}}
    N::Matrix{T}
    v::Vector{T}
    WiZ::Vector{T}
    WiZ_k::Vector{SubArray{T, 1, Vector{T}, Tuple{UnitRange{Int}}, true}}
end

function DualProjection(G::Matrix{T}, cone_idxs::Vector{UnitRange{Int}}) where {T <: Real}
    (q, n) = size(G)
    (Q, R) = qr(G)
    N = zeros(T, q, q - n)
    N[diagind(N, -n)] .= 1
    lmul!(Q, N)
    WiZ = zeros(T, q)
    return DualProjection{T}(
        ProjectedHessian{T}(N, cone_idxs, true),
        Q,
        UpperTriangular(R),
        N,
        zeros(T, q - n),
        WiZ,
        [view(WiZ, idxs) for idxs in cone_idxs],
    )
end

setup_rhs_const(::DualProjection, ::Models.Model, ::Point) = nothing # does not change

function solve_subsystem3(
    projection::DualProjection{T},
    model::Models.Model{T},
    sol::Point{T},
    rhs::Point{T},
) where {T <: Real}
    (; hess, Q, R, N, v, WiZ, WiZ_k) = projection
    (x, z) = (sol.x, sol.z)
    n = length(x)
    function update_WiZ()
        for (k, cone_k) in enumerate(model.cones)
            block_hess_prod_k!(WiZ_k, sol.z_views, k, cone_k, true)
        end
        WiZ .+= rhs.z
        return
    end

    # G'*z0 = xrhs
    fill!(z, 0)
    @views copyto!(z[1:n], rhs.x)
    @views ldiv!(R', z[1:n])
    lmul!(Q, z)

    if !isempty(v)
        # N'*W^-1*N*v = -N'*(W\z0 + zrhs)
        update_WiZ()
        mul!(v, N', WiZ, -1, false)
        ldiv!(hess.fact, v)
        mul!(z, N, v, true, true)
    end

    # G*x = W\z + zrhs
    update_WiZ()
    lmul!(Q', WiZ)
    @views copyto!(x, WiZ[1:n])
    ldiv!(R, x)
    return sol
end

# s from the equations of the cones. From G*x + s = h*tau - zrhs it would have the errors of x, and
# they would be multiplied by large Hessians in the equations of the cones
function solve_s(
    projection::DualProjection{T},
    model::Models.Model{T},
    sol::Point{T},
    rhs::Point{T},
) where {T <: Real}
    for (k, cone_k) in enumerate(model.cones)
        temp_k = projection.WiZ_k[k]
        solve_s_k(sol.s_views[k], sol.z_views[k], rhs.s_views[k], temp_k, cone_k)
    end
    return
end

# (pr bar) s_k = (mu*H_k)\(srhs_k - z_k)
# (du bar) s_k = srhs_k - mu*H_k*z_k
function solve_s_k(s_k, z_k, srhs_k, temp_k, cone_k::Cones.Cone)
    if Cones.use_dual_barrier(cone_k)
        Cones.hess_prod!(temp_k, z_k, cone_k)
        s_k .= srhs_k .- temp_k
    else
        temp_k .= srhs_k .- z_k
        Cones.inv_hess_prod!(s_k, temp_k, cone_k)
    end
    return
end

#=
direct dense
=#

mutable struct QRCholDenseSystemSolver{T <: Real} <: QRCholSystemSolver{T}
    const use_dual_projection::Union{Nothing, Bool} # by default, use the smaller projection
    projection::Union{PrimalProjection{T}, DualProjection{T}}

    rhs_sub::Point{T}
    sol_sub::Point{T}
    sol_const::Point{T}
    rhs_const::Point{T}

    function QRCholDenseSystemSolver{T}(;
        use_dual_projection::Union{Nothing, Bool} = nothing,
    ) where {T <: Real}
        return new{T}(use_dual_projection)
    end
end

function load(syssolver::QRCholDenseSystemSolver{T}, solver::Solver{T}) where {T <: Real}
    model = solver.model
    @assert iszero(model.p)
    # products of the Hessians with a dense matrix are faster, whatever the density
    G = convert(Matrix{T}, model.G)
    use_dual = something(syssolver.use_dual_projection, model.n > model.q - model.n)
    syssolver.projection =
        (use_dual ? DualProjection : PrimalProjection)(G, model.cone_idxs)
    setup_point_sub(syssolver, model)
    return syssolver
end

function update_lhs(
    syssolver::QRCholDenseSystemSolver{T},
    solver::Solver{T},
) where {T <: Real}
    (; projection, sol_const, rhs_const) = syssolver
    update_fact(projection.hess, solver) || return false

    # update solution for fixed c,b,h part
    setup_rhs_const(projection, solver.model, rhs_const)
    solve_subsystem3(projection, solver.model, sol_const, rhs_const)
    return true
end

function setup_rhs3_k(
    syssolver::QRCholDenseSystemSolver{T},
    cone_k::Cones.Cone{T},
    k::Int,
    rhs::Point{T},
    sol::Point{T},
    rhs_sub::Point{T},
) where {T <: Real}
    return setup_rhs3_k(syssolver.projection, cone_k, k, rhs, sol, rhs_sub)
end

function solve_subsystem3(
    syssolver::QRCholDenseSystemSolver{T},
    solver::Solver{T},
    sol::Point{T},
    rhs::Point{T},
) where {T <: Real}
    return solve_subsystem3(syssolver.projection, solver.model, sol, rhs)
end

function solve_s(
    syssolver::QRCholDenseSystemSolver{T},
    model::Models.Model{T},
    sol::Point{T},
    rhs::Point{T},
) where {T <: Real}
    return solve_s(syssolver.projection, model, sol, rhs)
end
