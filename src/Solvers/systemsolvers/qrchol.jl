#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
QR+Cholesky linear system solver

without the equation for tau, and with tau = 0 and kap eliminated, the system in common.jl is
A'*y + G'*z = xrhs
A*x = -yrhs
G*x + s = -zrhs
(pr bar) z_k + mu*H_k*s_k = srhs_k
(du bar) mu*H_k*z_k + s_k = srhs_k

if C = Q*[R; 0] with an orthogonal Q = [Q1 Q2], then the solutions of C'*w = r are
w = Q1*(R'\r) + Q2*v for any v. We use this twice, with QR factorizations from the setup. These
permute the columns of C, so also the entries of r, which is not written here

first for A*x = -yrhs, with C = A'. This gives x = Q1*x1 + Q2*x2 with a known x1, and
y = R\(Q1'*xrhs - GQ1'*z), where GQ1 = G*Q1 and GQ2 = G*Q2. The other unknowns satisfy
GQ2'*z = Q2'*xrhs
GQ2*x2 + s = -zrhs - GQ1*x1
and the equations of the cones. There are two ways to eliminate all but one of these
- the primal form solves for x2. This is described by S10.3 of
  http://www.seas.ucla.edu/~vandenbe/publications/coneprog.pdf
- the dual form uses the solutions z of the first equation, with C = GQ2 = U*[S; 0], and solves
  for v. Then x2 = S\(U1'*(-zrhs - GQ1*x1 - s))
In either form, a change of s (primal) or z (dual) by -B*v changes the other one by W*B*v, where B
is GQ2 or U2, and W_k is mu*H_k or its inverse. So we get v from a system with the positive definite
matrix B'*W*B. We use the form with the smaller matrix
=#

# rows of a dense matrix, or of a vector, for one cone
const BlockView{T} =
    SubArray{T, 2, Matrix{T}, Tuple{UnitRange{Int}, Base.Slice{Base.OneTo{Int}}}, false}
const VecView{T} = SubArray{T, 1, Vector{T}, Tuple{UnitRange{Int}}, true}

mutable struct QRCholDenseSystemSolver{T <: Real} <: SystemSolver{T}
    const use_dual_form::Union{Nothing, Bool} # by default, use the form with the smaller matrix
    is_dual::Bool

    # from the setup, with only the independent columns of GQ2. The other entries of x2 are zero
    GQ1::AbstractMatrix{T}
    GQ2::AbstractMatrix{T}
    GQ2_fact::IndependentQR{T}
    x2_idxs::Vector{Int} # indices of x2 in Q'*x

    # B'*W*B
    B::AbstractMatrix{T}
    B_k::Vector
    WB::Matrix{T}
    WB_k::Vector{BlockView{T}}
    lhs::Symmetric{T, Matrix{T}}
    lhs_fact::Symmetric{T, Matrix{T}}
    fact::Factorization{T}

    v::Vector{T}
    Bv::Vector{T}
    Bv_k::Vector{VecView{T}}
    temp::Vector{T}
    temp_k::Vector{VecView{T}}

    sol_sub::Point{T}
    sol_const::Point{T}
    rhs_const::Point{T}

    function QRCholDenseSystemSolver{T}(;
        use_dual_form::Union{Nothing, Bool} = nothing,
    ) where {T <: Real}
        return new{T}(use_dual_form)
    end
end

# the equalities stay in the model. Since any y is possible, only the dual equalities of x2 can be
# dependent, and then x2 is unique up to directions that change nothing in the model
function handle_dual_eq(
    syssolver::QRCholDenseSystemSolver{T},
    solver::Solver{T},
) where {T <: Real}
    (; n, p, c, G) = solver.model
    solver.x_keep_idxs = 1:n
    Q = solver.Ap_fact.Q

    # without equalities, Q = I and G can stay sparse
    GQ = (isempty(solver.result.y) ? G : mul_G_Q(convert(Matrix{T}, G), Q))
    syssolver.GQ1 = GQ[:, 1:p]
    GQ2 = (iszero(p) ? GQ : GQ[:, (p + 1):end])
    c2 = lmul!(Q', copy(c))[(p + 1):end]
    (syssolver.GQ2_fact, idxs) = factorize_equalities!(solver, copy(GQ2), c2, false)
    syssolver.GQ2 = (length(idxs) == n - p ? GQ2 : GQ2[:, idxs])
    syssolver.x2_idxs = p .+ idxs
    return
end

# return initial x as the least squares solution to Gx = h - s with x1 = 0. So the residuals of
# Ax = b and Gx + s = h are at most b and h - s. With Ax = b instead, a large b could make the second
# one large relative to h
function update_dual_eq(
    syssolver::QRCholDenseSystemSolver{T},
    solver::Solver{T},
    init_s::Vector{T},
) where {T <: Real}
    model = solver.model
    x = zeros(T, model.n)
    x[syssolver.x2_idxs] = syssolver.GQ2_fact \ (model.h - init_s)
    return lmul!(solver.Ap_fact.Q, x)
end

function load(syssolver::QRCholDenseSystemSolver{T}, solver::Solver{T}) where {T <: Real}
    model = solver.model
    (; q, cone_idxs) = model
    rank = size(syssolver.GQ2, 2)
    is_dual = syssolver.is_dual = something(syssolver.use_dual_form, q - rank < rank)
    B = syssolver.B = if is_dual
        U2 = zeros(T, q, q - rank)
        U2[diagind(U2, -rank)] .= 1
        lmul!(syssolver.GQ2_fact.Q, U2)
    else
        syssolver.GQ2
    end
    syssolver.B_k = [view(B, idxs, :) for idxs in cone_idxs]
    dim = size(B, 2)
    WB = syssolver.WB = zeros(T, q, dim)
    syssolver.WB_k = [view(WB, idxs, :) for idxs in cone_idxs]
    syssolver.lhs = Symmetric(zeros(T, dim, dim), :U)
    syssolver.lhs_fact = zero(syssolver.lhs)

    syssolver.v = zeros(T, dim)
    Bv = syssolver.Bv = zeros(T, q)
    syssolver.Bv_k = [view(Bv, idxs) for idxs in cone_idxs]
    temp = syssolver.temp = zeros(T, q)
    syssolver.temp_k = [view(temp, idxs) for idxs in cone_idxs]

    syssolver.sol_sub = Point(model)
    syssolver.sol_const = Point(model)
    syssolver.rhs_const = Point(model)
    set_point_sub_rhs(syssolver, model)
    return syssolver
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
    (; is_dual, GQ1, GQ2_fact, x2_idxs, B, v, Bv, Bv_k, temp, temp_k) = syssolver
    (; p, cones) = solver.model
    (; Q, R, col_perm) = solver.Ap_fact
    (; x, y, z, s) = sol

    # r = Q'*xrhs, and rz is the right-hand side for GQ2*x2 + s. For most directions, the
    # right-hand sides xrhs and yrhs are zero
    r = copy(rhs.x)
    iszero(r) || lmul!(Q', r)
    rz = -rhs.z
    fill!(x, 0)
    if !iszero(rhs.y)
        x1 = x[1:p] = R' \ -rhs.y[col_perm]
        mul!(rz, GQ1, x1, -1, true)
    end

    # a solution for v = 0
    if is_dual
        copyto!(z, least_norm(GQ2_fact, r[x2_idxs]))
        (t, t_k, u, u_k) = (z, sol.z_views, s, sol.s_views)
    else
        copyto!(s, rz)
        (t, t_k, u, u_k) = (s, sol.s_views, z, sol.z_views)
    end
    for (k, cone_k) in enumerate(cones)
        srhs_k = rhs.s_views[k]
        solve_cone(u_k[k], t_k[k], srhs_k, temp_k[k], cone_k, is_hess(syssolver, cone_k))
    end

    # the equations of v, GQ2'*z = r2 or U2'*s = U2'*rz, with one step of iterative refinement. The
    # rounding error of a solution v would stay in linear equations of the model, and these are
    # tested relative to c or h, which can be much smaller than z or s
    for _ in 1:(isempty(v) ? 0 : 2)
        is_dual ? mul!(v, B', rz) : copyto!(v, view(r, x2_idxs))
        mul!(v, B', u, -1, true)
        ldiv!(syssolver.fact, v)
        is_dual || (x[x2_idxs] += v)
        # change t by -B*v and u by W*B*v. If we computed u from the new t, then the rounding error
        # of t would be multiplied by large Hessians, in linear equations
        mul!(Bv, B, v)
        t .-= Bv
        for (k, cone_k) in enumerate(cones)
            W_prod!(temp_k[k], Bv_k[k], syssolver, cone_k)
        end
        u .+= temp
    end

    is_dual && (x[x2_idxs] = GQ2_fact \ (rz - s))
    lmul!(Q, x)
    y[col_perm] = R \ mul!(r[1:p], GQ1', z, -1, true)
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
