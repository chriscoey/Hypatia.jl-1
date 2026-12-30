#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
null space method for the system of SymIndef, with a QR factorization from the setup and a
Cholesky factorization of a smaller positive definite matrix at each point

without the equation for tau, and with tau = 0 and kap eliminated, the system in common.jl is
A'*y + G'*z = xrhs
A*x = -yrhs
G*x + s = -zrhs
(pr bar) z_k + mu*H_k*s_k = srhs_k
(du bar) mu*H_k*z_k + s_k = srhs_k
these are the optimality conditions of a convex quadratic problem in x with the constraints
A*x = -yrhs, and of its dual problem in (y, z) with the constraints A'*y + G'*z = xrhs. Either
has the form
C'*w = r, t = a - L*w, u = the solution of the equations of the cones for t, C*l = f - L'*u
- primal: w = x, l = y, C = A', L = G, t = s, u = z, r = -yrhs, a = -zrhs, f = xrhs
- dual: w = (y, z), l = -x, C = [A; G], L = [0 -I], t = z, u = s, r = xrhs, a = 0,
  f = (yrhs, zrhs)
if C = Q*[R; 0] with an orthogonal Q, the last columns N of Q are a basis of the null space of C'.
A change of w by N*v changes u by W*B*v, where B is L*N and W_k is mu*H_k or its inverse. So from
any solution w of C'*w = r, and u for this w, we get v from
B'*W*B*v = N'*f - B'*u
and then the multipliers l. We use the form with the smaller matrix, of dimension n - p or
p + q - n. The first is described by S10.3 of http://www.seas.ucla.edu/~vandenbe/publications/coneprog.pdf
=#

# rows of a dense matrix, or of a vector, for one cone
const BlockView{T} =
    SubArray{T, 2, Matrix{T}, Tuple{UnitRange{Int}, Base.Slice{Base.OneTo{Int}}}, false}
const VecView{T} = SubArray{T, 1, Vector{T}, Tuple{UnitRange{Int}}, true}

mutable struct QRCholDenseSystemSolver{T <: Real} <: SystemSolver{T}
    const use_dual_form::Union{Nothing, Bool} # by default, use the form with the smaller matrix
    is_dual::Bool
    C_fact::Union{Nothing, IndependentQR{T}} # or nothing if C has no columns
    N::AbstractMatrix{T}
    L::AbstractMatrix{T}
    v::Vector{T}
    t::Vector{T}
    t_k::Vector{VecView{T}}
    Bv::Vector{T}
    Bv_k::Vector{VecView{T}}
    temp::Vector{T}
    temp_k::Vector{VecView{T}}

    # B'*W*B
    B::Matrix{T}
    B_k::Vector{BlockView{T}}
    WB::Matrix{T}
    WB_k::Vector{BlockView{T}}
    lhs::Symmetric{T, Matrix{T}}
    lhs_fact::Symmetric{T, Matrix{T}}
    fact::Factorization{T}

    sol_sub::Point{T}
    sol_const::Point{T}
    rhs_const::Point{T}

    function QRCholDenseSystemSolver{T}(;
        use_dual_form::Union{Nothing, Bool} = nothing,
    ) where {T <: Real}
        return new{T}(use_dual_form)
    end
end

function load(syssolver::QRCholDenseSystemSolver{T}, solver::Solver{T}) where {T <: Real}
    model = solver.model
    (; n, p, q, A, G, cone_idxs) = model
    is_dual = syssolver.is_dual = something(syssolver.use_dual_form, n - p > p + q - n)

    if is_dual
        (C, C_fact) = ([A; G], solver.AG_fact)
        L = [spzeros(T, q, p) -sparse(one(T) * I, q, q)]
    else
        (C, C_fact) = (A', solver.Ap_fact)
        L = G
    end
    (syssolver.C_fact, N) = null_space(C, C_fact, solver.init_tol_qr)
    (syssolver.N, syssolver.L) = (N, L)
    B = syssolver.B = Matrix{T}(L * N)
    syssolver.B_k = [view(B, idxs, :) for idxs in cone_idxs]
    dim = size(B, 2)

    syssolver.v = zeros(T, dim)
    t = syssolver.t = zeros(T, q)
    syssolver.t_k = [view(t, idxs) for idxs in cone_idxs]
    Bv = syssolver.Bv = zeros(T, q)
    syssolver.Bv_k = [view(Bv, idxs) for idxs in cone_idxs]
    temp = syssolver.temp = zeros(T, q)
    syssolver.temp_k = [view(temp, idxs) for idxs in cone_idxs]

    WB = syssolver.WB = zeros(T, q, dim)
    syssolver.WB_k = [view(WB, idxs, :) for idxs in cone_idxs]
    syssolver.lhs = Symmetric(zeros(T, dim, dim), :U)
    syssolver.lhs_fact = zero(syssolver.lhs)

    syssolver.sol_sub = Point(model)
    syssolver.sol_const = Point(model)
    syssolver.rhs_const = Point(model)
    set_point_sub_rhs(syssolver, model)
    return syssolver
end

# QR factorization of C, or nothing if C has no columns, and a basis of the null space of C'.
# C_fact is the factorization of the setup, or nothing if there is none or C has changed
function null_space(C::AbstractMatrix{T}, C_fact, tol::Real) where {T <: Real}
    (m, k) = size(C)
    iszero(k) && return (nothing, Diagonal(ones(T, m)))
    if !(C_fact isa IndependentQR)
        C_fact = @something(C_fact, pivoted_qr!(C, tol))
        get_rank_est(C_fact, tol) < k && error(
            "some equality constraints appear to be dependent; use `preprocess = true`, or a " *
            "`syssolver` other than `QRCholDenseSystemSolver`",
        )
        (C_fact, _) = independent_qr(C_fact, k)
    end
    N = zeros(T, m, m - k)
    N[diagind(N, -k)] .= 1
    return (C_fact, lmul!(C_fact.Q, N))
end

# whether W_k is mu*H_k, not its inverse
function is_hess(syssolver::QRCholDenseSystemSolver, cone_k::Cones.Cone)
    return (Cones.use_dual_barrier(cone_k) == syssolver.is_dual)
end

function W_prod!(prod, arr, syssolver::QRCholDenseSystemSolver, cone_k::Cones.Cone)
    if is_hess(syssolver, cone_k)
        Cones.hess_prod!(prod, arr, cone_k)
    else
        Cones.inv_hess_prod!(prod, arr, cone_k)
    end
    return prod
end

function update_lhs(
    syssolver::QRCholDenseSystemSolver{T},
    solver::Solver{T},
) where {T <: Real}
    if !isempty(syssolver.v)
        set_lhs(syssolver, solver.model.cones)
        solver.time_upfact +=
            @elapsed syssolver.fact = posdef_fact_copy!(syssolver.lhs_fact, syssolver.lhs)
        issuccess(syssolver.fact) || return false
    end
    solve_subsystem3(syssolver, solver, syssolver.sol_const, syssolver.rhs_const)
    return true
end

function set_lhs(syssolver::QRCholDenseSystemSolver, cones::Vector{<:Cones.Cone})
    (; B_k, WB, WB_k) = syssolver
    lhs = syssolver.lhs.data
    use_sqrt = Cones.use_sqrt_hess_oracles.(size(lhs, 1), cones)

    # sqrt cones
    idx = 0
    for k in findall(use_sqrt)
        q_k = size(B_k[k], 1)
        F_prod! = (
            if is_hess(syssolver, cones[k])
                Cones.sqrt_hess_prod!
            else
                Cones.inv_sqrt_hess_prod!
            end
        )
        @views F_prod!(WB[idx .+ (1:q_k), :], B_k[k], cones[k])
        idx += q_k
    end
    if idx > 0
        @views outer_prod!(WB[1:idx, :], lhs, true, false)
    else
        fill!(lhs, 0)
    end

    # not sqrt cones
    for k in findall(!, use_sqrt)
        W_prod!(WB_k[k], B_k[k], syssolver, cones[k])
        mul!(lhs, B_k[k]', WB_k[k], true, true)
    end
    return
end

# solve for x, y, z, and s with tau = 0
function solve_subsystem3(
    syssolver::QRCholDenseSystemSolver{T},
    solver::Solver{T},
    sol::Point{T},
    rhs::Point{T},
) where {T <: Real}
    (; is_dual, C_fact, N, L, B, v, t, t_k, Bv, Bv_k, temp, temp_k) = syssolver
    (; n, p, q, cones) = solver.model
    yz_idxs = n .+ (1:(p + q))
    if is_dual
        (w, l, u, u_k) = (view(sol.vec, yz_idxs), sol.x, sol.s, sol.s_views)
        (r, f) = (rhs.x, view(rhs.vec, yz_idxs))
        fill!(t, 0)
    else
        (w, l, u, u_k) = (sol.x, sol.y, sol.z, sol.z_views)
        (r, f) = (-rhs.y, rhs.x)
        @. t = -rhs.z
    end

    if iszero(r)
        fill!(w, 0)
    else
        copyto!(w, least_norm(C_fact, r))
        mul!(t, L, w, -1, true)
    end
    for (k, cone_k) in enumerate(cones)
        solve_cone(
            u_k[k],
            t_k[k],
            rhs.s_views[k],
            temp_k[k],
            cone_k,
            is_hess(syssolver, cone_k),
        )
    end

    if !isempty(v)
        mul!(v, N', f)
        mul!(v, B', u, -1, true)
        ldiv!(syssolver.fact, v)
        # update t and u by the change of w. If we computed them from the new w, then its rounding
        # error would be multiplied by large Hessians, in linear equations
        mul!(w, N, v, true, true)
        mul!(Bv, B, v)
        t .-= Bv
        for (k, cone_k) in enumerate(cones)
            W_prod!(temp_k[k], Bv_k[k], syssolver, cone_k)
        end
        u .+= temp
    end
    is_dual || copyto!(sol.s, t)

    isempty(l) && return sol
    copyto!(l, C_fact \ mul!(copy(f), L', u, -1, true))
    is_dual && (l .*= -1)
    return sol
end

# solve the equations of a cone for u given t
function solve_cone(u, t, srhs, temp, cone_k::Cones.Cone, is_hess_k::Bool)
    if is_hess_k
        copyto!(u, srhs)
        iszero(t) && return
        Cones.hess_prod!(temp, t, cone_k)
        u .-= temp
    else
        temp .= srhs .- t
        Cones.inv_hess_prod!(u, temp, cone_k)
    end
    return
end

# the solutions for tau = 0 have s already. s = -G*x + h*tau - zrhs would have the rounding error
# of x multiplied by G, and the equations of the cones can multiply this by large Hessians
solve_s(::QRCholDenseSystemSolver, ::Models.Model, ::Point, ::Point) = nothing
