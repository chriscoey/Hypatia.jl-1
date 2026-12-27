#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
linear system solver subroutines

6x6 nonsymmetric system in (x, y, z, tau, s, kap):
A'*y + G'*z + c*tau = xrhs
-A*x + b*tau = yrhs
-G*x + h*tau - s = zrhs
-c'*x - b'*y - h'*z - kap = taurhs
(pr bar) z_k + mu*H_k*s_k = srhs_k
(du bar) mu*H_k*z_k + s_k = srhs_k
mu/(taubar^2)*tau + kap = kaprhs
the Hessian oracles of the cones give mu*H_k, because the cones have the point divided by sqrt(mu)

each system solver has methods for
- load: set up for a model
- update_lhs: factorize the system at the current point, and return whether that succeeded,
  which does not mean that the factors are finite
- solve_system: solve for a right-hand side, after update_lhs succeeded
- modify_vectors: change c, b, and h to those of a model with the same matrices and cones
=#

# calculate residual on 6x6 linear system
function apply_lhs(stepper::Stepper{T}, solver::Solver{T}) where {T <: Real}
    model = solver.model
    dir = stepper.dir
    res = stepper.temp
    tau_dir = dir.tau[]
    kap_dir = dir.kap[]

    # A'*y + G'*z + c*tau
    copyto!(res.x, model.c)
    mul!(res.x, model.G', dir.z, true, tau_dir)
    # -G*x + h*tau - s
    @. res.z = model.h * tau_dir - dir.s
    mul!(res.z, model.G, dir.x, -1, true)
    # -c'*x - b'*y - h'*z - kap
    res.tau[] = -dot(model.c, dir.x) - dot(model.h, dir.z) - kap_dir
    # if p = 0, ignore A, b, y
    if !iszero(model.p)
        # A'*y + G'*z + c*tau
        mul!(res.x, model.A', dir.y, true, true)
        # -A*x + b*tau
        copyto!(res.y, model.b)
        mul!(res.y, model.A, dir.x, -1, tau_dir)
        # -c'*x - b'*y - h'*z - kap
        res.tau[] -= dot(model.b, dir.y)
    end

    # s
    for (k, cone_k) in enumerate(model.cones)
        apply_lhs_k(cone_k, k, res, dir)
    end

    tau = solver.point.tau[]
    res.kap[] = solver.mu / tau * tau_dir / tau + kap_dir

    return res
end

# per-cone part of apply_lhs, a separate method so that the cone has a concrete type
function apply_lhs_k(
    cone_k::Cones.Cone{T},
    k::Int,
    res::Point{T},
    dir::Point{T},
) where {T <: Real}
    # (du bar) mu*H_k*z_k + s_k
    # (pr bar) z_k + mu*H_k*s_k
    s_res_k = res.s_views[k]
    Cones.hess_prod_slow!(s_res_k, dir.primal_views[k], cone_k)
    @. s_res_k += dir.dual_views[k]
    return
end

include("blocks.jl")
include("nullspace.jl")
include("qrchol.jl")
include("choice.jl")

# these eliminate tau too, with methods of solve_subsystem3 that solve for x, y, z, and possibly s,
# with tau = 0
const ElimTauSystemSolver{T} = Union{SymIndefSystemSolver{T}, QRCholDenseSystemSolver{T}}

# reduce to 4x4 subsystem
function solve_system(
    syssolver::Union{NaiveElimSystemSolver{T}, ElimTauSystemSolver{T}},
    solver::Solver{T},
    sol::Point{T},
    rhs::Point{T},
) where {T <: Real}
    model = solver.model

    solve_subsystem4(syssolver, solver, sol, rhs)
    tau = sol.tau[]

    # lift to get s and kap
    solve_s(syssolver, model, sol, rhs)

    # kap = -mu/taubar^2*tau + kaprhs
    taubar = solver.point.tau[]
    sol.kap[] = -solver.mu / taubar / taubar * tau + rhs.kap[]

    return sol
end

# s = -G*x + h*tau - zrhs
function solve_s(::SystemSolver, model::Models.Model, sol::Point, rhs::Point)
    @. sol.s = model.h * sol.tau[] - rhs.z
    mul!(sol.s, model.G, sol.x, -1, true)
    return
end

# solve the equations of the cones for u given t: u + H*t = srhs if is_hess(cone), or t + H*u = srhs
function solve_cones(cones, u_k, t_k, srhs_k, temp_k, is_hess)
    for (k, cone_k) in enumerate(cones)
        solve_cone(u_k[k], t_k[k], srhs_k[k], temp_k[k], cone_k, is_hess(cone_k))
    end
    return
end

# separate so that the cone has a concrete type
function solve_cone(u, t, srhs, temp, cone_k::Cones.Cone, is_hess_k::Bool)
    if is_hess_k
        copyto!(u, srhs)
        iszero(t) && return
        Cones.hess_prod_slow!(temp, t, cone_k) # as in the residual
        u .-= temp
    else
        temp .= srhs .- t
        Cones.inv_hess_prod!(u, temp, cone_k)
    end
    return
end

# reduce to 3x3 subsystem
function solve_subsystem4(
    syssolver::ElimTauSystemSolver{T},
    solver::Solver{T},
    sol::Point{T},
    rhs::Point{T},
) where {T <: Real}
    model = solver.model
    (; sol_sub, sol_const) = syssolver
    solve_subsystem3(syssolver, solver, sol_sub, rhs)

    # lift to get tau
    tau_num = rhs.tau[] + rhs.kap[] + dot_obj(model, sol_sub)
    taubar = solver.point.tau[]
    tau_denom = solver.mu / taubar / taubar - dot_obj(model, sol_const)
    sol_tau = tau_num / tau_denom

    # these solutions can have s too
    idxs = eachindex(sol_sub.vec)
    @. sol.vec[idxs] = sol_sub.vec + sol_tau * sol_const.vec
    sol.tau[] = sol_tau

    return sol
end

function setup_point_sub(
    syssolver::NaiveElimSystemSolver{T},
    model::Models.Model{T},
) where {T <: Real}
    syssolver.sol_sub = point_sub(model, true)
    syssolver.rhs_sub = point_sub(model, true)
    return
end

function setup_point_sub(
    syssolver::SymIndefSystemSolver{T},
    model::Models.Model{T},
) where {T <: Real}
    syssolver.sol_sub = point_sub(model, false)
    syssolver.rhs_sub = point_sub(model, false)
    syssolver.sol_const = point_sub(model, false)
    syssolver.rhs_const = Point(model)
    set_vectors(syssolver, model)
    return
end

# point of a subsystem in (x, y, z), or in (x, y, z, tau)
function point_sub(model::Models.Model{T}, has_tau::Bool) where {T <: Real}
    (n, p, q) = (model.n, model.p, model.q)
    point = Point{T}()
    point.vec = zeros(T, n + p + q + has_tau)
    @views point.x = point.vec[1:n]
    @views point.y = point.vec[n .+ (1:p)]
    @views point.z = point.vec[n + p .+ (1:q)]
    point.z_views = [view(point.z, idxs) for idxs in model.cone_idxs]
    return point
end

modify_vectors(syssolver::SystemSolver, solver::Solver) = load(syssolver, solver)

# only the right-hand side for tau has these vectors
function modify_vectors(syssolver::ElimTauSystemSolver, solver::Solver)
    return set_vectors(syssolver, solver.model)
end

function set_vectors(
    syssolver::ElimTauSystemSolver{T},
    model::Models.Model{T},
) where {T <: Real}
    rhs_const = syssolver.rhs_const
    @. rhs_const.x = -model.c
    @. rhs_const.y = -model.b
    @. rhs_const.z = -model.h
    return
end

function dot_obj(model::Models.Model, point::Point)
    return dot(model.c, point.x) + dot(model.b, point.y) + dot(model.h, point.z)
end

# Every stored entry in the block's rows belongs to the Hessian. CSC rows are sorted,
# and Hessian blocks are at the bottom of their columns, except for a possible
# scalar row in the reduced nonsymmetric system.
function set_hess_block!(
    op,
    lhs::SparseMatrixCSC,
    row_offset::Int,
    col_offset::Int,
    H::AbstractMatrix,
)
    vals, rows = nonzeros(lhs), rowvals(lhs)
    for j in axes(H, 2)
        for idx in Iterators.reverse(nzrange(lhs, col_offset + j))
            i = rows[idx] - row_offset
            i > size(H, 1) && continue
            i < 1 && break
            vals[idx] = op(H[i, j])
        end
    end
    return
end
