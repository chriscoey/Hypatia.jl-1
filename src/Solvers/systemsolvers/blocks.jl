#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
system solvers that combine two choices:
- which unknowns of the 6x6 system in common.jl are eliminated, which gives a system of blocks
- how the system of blocks is stored and solved

NoElim eliminates nothing

SlackElim eliminates s and kap, which gives a 4x4 nonsymmetric system in (x, y, z, tau)
A'*y + G'*z + c*tau = xrhs
-A*x + b*tau = yrhs
(pr bar) -G_k*x + (mu*H_k)\z_k + h_k*tau = zrhs_k + (mu*H_k)\srhs_k
(du bar) -G_k*x + mu*H_k*z_k + h_k*tau = zrhs_k + srhs_k
-c'*x - b'*y - h'*z + mu/(taubar^2)*tau = taurhs + kaprhs
or without inverse Hessians, by multiplying by mu*H_k
(pr bar) -mu*H_k*G_k*x + z_k + mu*H_k*h_k*tau = mu*H_k*zrhs_k + srhs_k

TauElim also eliminates tau, by solving for the right-hand side (-c, -b, -h) once for each point,
see S7.4 of http://www.seas.ucla.edu/~vandenbe/publications/coneprog.pdf
and negates the rows of y and z, which gives a 3x3 symmetric indefinite system in (x, y, z)
=#

abstract type Elimination end

struct NoElim <: Elimination end

Base.@kwdef struct SlackElim <: Elimination
    use_inv_hess::Bool = true
end

struct TauElim <: Elimination end

is_symmetric(::Elimination) = false
is_symmetric(::TauElim) = true

# a block that changes at each point: the Hessian or inverse Hessian of a cone, or its product
# with a matrix
struct ConeBlock{T <: Real}
    rows::UnitRange{Int}
    cols::UnitRange{Int}
    cone::Cones.Cone{T}
    use_inv::Bool
    mat::Union{Nothing, AbstractMatrix{T}}
end

struct BlockSystem{T <: Real}
    dim::Int
    is_symmetric::Bool
    # rows, columns and values of the blocks of the model data
    blocks::Vector{Tuple{UnitRange{Int}, UnitRange{Int}, Any}}
    cone_blocks::Vector{ConeBlock{T}}
    # row and column of mu/(taubar^2), or nothing if tau is eliminated
    tau_entry::Union{Nothing, Tuple{Int, Int}}
    # signs of the zero diagonals of a symmetric system, for factorizations that shift them
    diag_signs::Vector{Pair{UnitRange{Int}, Int}}
end

# matrix with one column, which shares the memory of a vector of the model
col(v::Vector) = reshape(v, :, 1)

function block_system(::NoElim, model::Models.Model{T}) where {T <: Real}
    (; n, p, q, A, G, b, c, h) = model
    (x, y, z) = (1:n, n .+ (1:p), (n + p) .+ (1:q))
    tau = (n + p + q) .+ (1:1)
    s = last(tau) .+ (1:q)
    kap = last(s) .+ (1:1)
    blocks = Tuple{UnitRange{Int}, UnitRange{Int}, Any}[
        (x, y, A'),
        (x, z, G'),
        (x, tau, col(c)),
        (y, x, -A),
        (y, tau, col(b)),
        (z, x, -G),
        (z, tau, col(h)),
        (z, s, -I),
        (tau, x, -col(c)'),
        (tau, y, -col(b)'),
        (tau, z, -col(h)'),
        (tau, kap, -I),
        (kap, kap, I),
    ]
    cone_blocks = ConeBlock{T}[]
    for (cone_k, idxs_k) in zip(model.cones, model.cone_idxs)
        (z_k, s_k) = (z[idxs_k], s[idxs_k])
        (primal_k, dual_k) = Cones.use_dual_barrier(cone_k) ? (z_k, s_k) : (s_k, z_k)
        push!(blocks, (s_k, dual_k, I))
        push!(cone_blocks, ConeBlock{T}(s_k, primal_k, cone_k, false, nothing))
    end
    tau_entry = (last(kap), last(tau))
    return BlockSystem{T}(last(kap), false, blocks, cone_blocks, tau_entry, [])
end

function block_system(elim::SlackElim, model::Models.Model{T}) where {T <: Real}
    (; n, p, q, A, G, b, c, h) = model
    (x, y, z) = (1:n, n .+ (1:p), (n + p) .+ (1:q))
    tau = (n + p + q) .+ (1:1)
    blocks = Tuple{UnitRange{Int}, UnitRange{Int}, Any}[
        (x, y, A'),
        (x, z, G'),
        (x, tau, col(c)),
        (y, x, -A),
        (y, tau, col(b)),
        (z, x, -G),
        (z, tau, col(h)),
        (tau, x, -col(c)'),
        (tau, y, -col(b)'),
        (tau, z, -col(h)'),
    ]
    cone_blocks = ConeBlock{T}[]
    for (cone_k, idxs_k) in zip(model.cones, model.cone_idxs)
        z_k = z[idxs_k]
        is_dual = Cones.use_dual_barrier(cone_k)
        if is_dual || elim.use_inv_hess
            push!(cone_blocks, ConeBlock{T}(z_k, z_k, cone_k, !is_dual, nothing))
        else
            push!(blocks, (z_k, z_k, I))
            G_k = -copyto!(zeros(T, q, n), G)[idxs_k, :]
            push!(cone_blocks, ConeBlock{T}(z_k, x, cone_k, false, G_k))
            push!(cone_blocks, ConeBlock{T}(z_k, tau, cone_k, false, col(h[idxs_k])))
        end
    end
    tau_entry = (last(tau), last(tau))
    return BlockSystem{T}(last(tau), false, blocks, cone_blocks, tau_entry, [])
end

function block_system(::TauElim, model::Models.Model{T}) where {T <: Real}
    (; n, p, q, A, G) = model
    (x, y, z) = (1:n, n .+ (1:p), (n + p) .+ (1:q))
    blocks = Tuple{UnitRange{Int}, UnitRange{Int}, Any}[
        (y, x, A),
        (z, x, G),
        (x, y, A'),
        (x, z, G'),
    ]
    cone_blocks = [
        ConeBlock{T}(
            z[idxs_k],
            z[idxs_k],
            cone_k,
            !Cones.use_dual_barrier(cone_k),
            nothing,
        ) for (cone_k, idxs_k) in zip(model.cones, model.cone_idxs)
    ]
    return BlockSystem{T}(n + p + q, true, blocks, cone_blocks, nothing, [x => 1, y => -1])
end

# the cone blocks are subtracted in the symmetric system
cone_sign(system::BlockSystem) = (system.is_symmetric ? -1 : 1)

#=
ways to store and solve a system of blocks, with methods for
- load: allocate and set the blocks of the model data
- update: set the blocks that change at each point
- factorize: return whether that succeeded
- solve_blocks: solve for a right-hand side
=#

abstract type BlockSolver{T <: Real} end

# dense with LU, or Bunch-Kaufman if symmetric
mutable struct DenseBlocks{T <: Real} <: BlockSolver{T}
    lhs::Matrix{T}
    lhs_fact::Matrix{T}
    fact::Factorization{T}
    DenseBlocks{T}(::Bool) where {T <: Real} = new{T}()
end

function load(solver::DenseBlocks{T}, system::BlockSystem{T}) where {T <: Real}
    lhs = solver.lhs = zeros(T, system.dim, system.dim)
    for (rows, cols, block) in system.blocks
        copyto!(view(lhs, rows, cols), block)
    end
    solver.lhs_fact = zero(lhs)
    return
end

function update(
    solver::DenseBlocks{T},
    system::BlockSystem{T},
    tau_val::T,
) where {T <: Real}
    foreach(block -> set_block!(solver.lhs, block, cone_sign(system)), system.cone_blocks)
    isnothing(system.tau_entry) || (solver.lhs[system.tau_entry...] = tau_val)
    return
end

# a separate method so that the cone has a concrete type
function set_block!(lhs::Matrix, block::ConeBlock, sgn::Int)
    lhs_k = view(lhs, block.rows, block.cols)
    if isnothing(block.mat)
        H_k = (block.use_inv ? Cones.inv_hess : Cones.hess)(block.cone)
        @. lhs_k = sgn * H_k
    else
        Cones.hess_prod!(lhs_k, block.mat, block.cone)
    end
    return
end

function factorize(solver::DenseBlocks, system::BlockSystem)
    solver.fact = if system.is_symmetric
        symm_fact_copy!(Symmetric(solver.lhs_fact, :L), Symmetric(solver.lhs, :L))
    else
        nonsymm_fact_copy!(solver.lhs_fact, solver.lhs)
    end
    return issuccess(solver.fact)
end

function solve_blocks(solver::DenseBlocks, sol::Vector, rhs::Vector)
    ldiv!(sol, solver.fact, rhs)
    return
end

# sparse, with the lower triangle only if symmetric
mutable struct SparseBlocks{T <: Real} <: BlockSolver{T}
    fact_cache::Union{SparseNonSymCache{T}, SparseSymCache{T}}
    lhs::SparseMatrixCSC{T}
    tau_idx::Int
    function SparseBlocks{T}(
        is_symmetric::Bool;
        fact_cache = (is_symmetric ? SparseSymCache{T}() : SparseNonSymCache{T}()),
    ) where {T <: Real}
        fact_cache isa (is_symmetric ? SparseSymCache{T} : SparseNonSymCache{T}) ||
            throw(ArgumentError("`fact_cache` does not match the symmetry of the system"))
        solver = new{T}()
        solver.fact_cache = fact_cache
        return solver
    end
end

function load(solver::SparseBlocks{T}, system::BlockSystem{T}) where {T <: Real}
    solver.fact_cache.analyzed = false
    # integer type supported by the sparse factorization
    Ti = int_type(solver.fact_cache)
    (Is, Js, Vs) = (Ti[], Ti[], T[])
    function add(rows, cols, (I_k, J_k, V_k))
        append!(Is, first(rows) - 1 .+ I_k)
        append!(Js, first(cols) - 1 .+ J_k)
        append!(Vs, V_k)
        return
    end

    is_sym = system.is_symmetric
    for (rows, cols, block) in system.blocks
        is_sym && first(rows) < first(cols) && continue
        (block isa UniformScaling) && (block = Diagonal(fill(T(block.λ), length(rows))))
        add(rows, cols, findnz(dropzeros!(sparse(block))))
    end
    for (; rows, cols, cone, use_inv, mat) in system.cone_blocks
        isnothing(mat) || error("a sparse system needs inverse Hessians")
        nz_idxs = if use_inv
            is_sym ? Cones.inv_hess_nz_idxs_col_tril : Cones.inv_hess_nz_idxs_col
        else
            is_sym ? Cones.hess_nz_idxs_col_tril : Cones.hess_nz_idxs_col
        end
        for j in eachindex(cols)
            I_j = nz_idxs(cone, j)
            add(rows, cols, (I_j, fill(j, length(I_j)), ones(T, length(I_j))))
        end
    end

    for (idxs, sgn) in system.diag_signs
        vals = fill(sgn * T(diag_min(solver.fact_cache)), length(idxs))
        add(idxs, idxs, (eachindex(idxs), eachindex(idxs), vals))
    end
    if !isnothing(system.tau_entry)
        (row, col) = system.tau_entry
        add(row, col, (1:1, 1:1, ones(T, 1)))
    end
    lhs = solver.lhs = sparse(Is, Js, Vs, system.dim, system.dim)

    if !isnothing(system.tau_entry)
        idxs = nzrange(lhs, col)
        solver.tau_idx = idxs[findfirst(i -> lhs.rowval[i] == row, idxs)]
    end
    return
end

function update(
    solver::SparseBlocks{T},
    system::BlockSystem{T},
    tau_val::T,
) where {T <: Real}
    op = (system.is_symmetric ? (-) : identity)
    for (; rows, cols, cone, use_inv) in system.cone_blocks
        H_k = (use_inv ? Cones.inv_hess : Cones.hess)(cone)
        set_hess_block!(op, solver.lhs, first(rows) - 1, first(cols) - 1, H_k)
    end
    isnothing(system.tau_entry) || (solver.lhs.nzval[solver.tau_idx] = tau_val)
    return
end

factorize(solver::SparseBlocks, ::BlockSystem) = update_fact(solver.fact_cache, solver.lhs)

function solve_blocks(solver::SparseBlocks, sol::Vector, rhs::Vector)
    inv_prod(solver.fact_cache, sol, solver.lhs, rhs)
    return
end

free_memory(::BlockSolver) = nothing
free_memory(solver::SparseBlocks) = free_memory(solver.fact_cache)

# indirect with GMRES, or MINRES if symmetric, using only products with the blocks, which can be
# linear operators
# TODO precondition, tune tolerances, start from a good guess
mutable struct IndirectBlocks{T <: Real} <: BlockSolver{T}
    lhs::LinearMaps.LinearMap{T}
    tau_val::T
    IndirectBlocks{T}(::Bool) where {T <: Real} = new{T}()
end

function load(solver::IndirectBlocks{T}, system::BlockSystem{T}) where {T <: Real}
    temp = zeros(T, system.dim)
    function mul_blocks!(b::AbstractVector, a::AbstractVector)
        fill!(b, 0)
        @views for (rows, cols, block) in system.blocks
            mul!(b[rows], block, a[cols], true, true)
        end
        @views for (; rows, cols, cone, use_inv, mat) in system.cone_blocks
            a_k = (isnothing(mat) ? a[cols] : mat * a[cols])
            (use_inv ? Cones.inv_hess_prod! : Cones.hess_prod!)(temp[rows], a_k, cone)
            axpy!(cone_sign(system), temp[rows], b[rows])
        end
        if !isnothing(system.tau_entry)
            (row, col) = system.tau_entry
            b[row] += solver.tau_val * a[col]
        end
        return b
    end
    solver.lhs = LinearMaps.LinearMap{T}(
        mul_blocks!,
        system.dim;
        ismutating = true,
        issymmetric = system.is_symmetric,
    )
    return
end

function update(solver::IndirectBlocks{T}, ::BlockSystem{T}, tau_val::T) where {T <: Real}
    (solver.tau_val = tau_val; return)
end

factorize(::IndirectBlocks, ::BlockSystem) = true # there is no factorization

function solve_blocks(solver::IndirectBlocks, sol::Vector, rhs::Vector)
    fill!(sol, 0)
    solve = (issymmetric(solver.lhs) ? IterativeSolvers.minres! : IterativeSolvers.gmres!)
    solve(sol, solver.lhs, rhs; initially_zero = true)
    return
end

#=
the system solvers
=#

mutable struct BlockSystemSolver{T <: Real, E <: Elimination, S <: BlockSolver{T}} <:
               SystemSolver{T}
    elim::E
    solver::S
    system::BlockSystem{T}
    rhs_sub::Point{T}
    sol_sub::Point{T}
    sol_const::Point{T}
    rhs_const::Point{T}
    function BlockSystemSolver{T, E, S}(elim::E; options...) where {T <: Real, E, S}
        return new{T, E, S}(elim, S(is_symmetric(elim); options...))
    end
end

function BlockSystemSolver{T, E, S}(; options...) where {T <: Real, E, S}
    return BlockSystemSolver{T, E, S}(E(); options...)
end

function BlockSystemSolver{T, SlackElim, S}(;
    use_inv_hess::Bool = true,
    options...,
) where {T <: Real, S}
    use_inv_hess ||
        S !== SparseBlocks{T} ||
        throw(ArgumentError("`use_inv_hess = false` is not supported by sparse solvers"))
    return BlockSystemSolver{T, SlackElim, S}(SlackElim(use_inv_hess); options...)
end

const NaiveSystemSolver{T} = BlockSystemSolver{T, NoElim}
const NaiveDenseSystemSolver{T} = BlockSystemSolver{T, NoElim, DenseBlocks{T}}
const NaiveSparseSystemSolver{T} = BlockSystemSolver{T, NoElim, SparseBlocks{T}}
const NaiveIndirectSystemSolver{T} = BlockSystemSolver{T, NoElim, IndirectBlocks{T}}
const NaiveElimSystemSolver{T} = BlockSystemSolver{T, SlackElim}
const NaiveElimDenseSystemSolver{T} = BlockSystemSolver{T, SlackElim, DenseBlocks{T}}
const NaiveElimSparseSystemSolver{T} = BlockSystemSolver{T, SlackElim, SparseBlocks{T}}
const NaiveElimIndirectSystemSolver{T} = BlockSystemSolver{T, SlackElim, IndirectBlocks{T}}
const SymIndefSystemSolver{T} = BlockSystemSolver{T, TauElim}
const SymIndefDenseSystemSolver{T} = BlockSystemSolver{T, TauElim, DenseBlocks{T}}
const SymIndefSparseSystemSolver{T} = BlockSystemSolver{T, TauElim, SparseBlocks{T}}
const SymIndefIndirectSystemSolver{T} = BlockSystemSolver{T, TauElim, IndirectBlocks{T}}

free_memory(syssolver::BlockSystemSolver) = free_memory(syssolver.solver)

function load(syssolver::BlockSystemSolver{T}, solver::Solver{T}) where {T <: Real}
    system = syssolver.system = block_system(syssolver.elim, solver.model)
    load(syssolver.solver, system)
    syssolver.elim isa NoElim || setup_point_sub(syssolver, solver.model)
    return syssolver
end

function update_lhs(syssolver::BlockSystemSolver{T}, solver::Solver{T}) where {T <: Real}
    tau = solver.point.tau[]
    update(syssolver.solver, syssolver.system, solver.mu / tau / tau)
    solver.time_upfact +=
        @elapsed is_factorized = factorize(syssolver.solver, syssolver.system)
    if is_factorized && syssolver.elim isa TauElim
        solve_subsystem3(syssolver, solver, syssolver.sol_const, syssolver.rhs_const)
    end
    return is_factorized
end

function solve_system(
    syssolver::NaiveSystemSolver{T},
    ::Solver{T},
    sol::Point{T},
    rhs::Point{T},
) where {T <: Real}
    solve_blocks(syssolver.solver, sol.vec, rhs.vec)
    return sol
end

function solve_subsystem4(
    syssolver::NaiveElimSystemSolver{T},
    solver::Solver{T},
    sol::Point{T},
    rhs::Point{T},
) where {T <: Real}
    (; rhs_sub, sol_sub) = syssolver
    dim4 = length(rhs_sub.vec)
    @views copyto!(rhs_sub.vec, rhs.vec[1:dim4])
    for (k, cone_k) in enumerate(solver.model.cones)
        setup_rhs_z_k(rhs_sub, rhs, k, cone_k, syssolver.elim.use_inv_hess)
    end
    rhs_sub.vec[end] += rhs.kap[]
    solve_blocks(syssolver.solver, sol_sub.vec, rhs_sub.vec)
    @views copyto!(sol.vec[1:dim4], sol_sub.vec)
    return sol
end

# right-hand side of the rows of z_k after eliminating s_k, a separate method so that the cone
# has a concrete type
function setup_rhs_z_k(
    rhs_sub::Point{T},
    rhs::Point{T},
    k::Int,
    cone_k::Cones.Cone{T},
    use_inv_hess::Bool,
) where {T <: Real}
    (sub_k, z_k, s_k) = (rhs_sub.z_views[k], rhs.z_views[k], rhs.s_views[k])
    if Cones.use_dual_barrier(cone_k)
        @. sub_k = z_k + s_k
    elseif use_inv_hess
        Cones.inv_hess_prod!(sub_k, s_k, cone_k)
        @. sub_k += z_k
    else
        Cones.hess_prod!(sub_k, z_k, cone_k)
        @. sub_k += s_k
    end
    return
end

function setup_rhs3_k(
    ::SymIndefSystemSolver{T},
    cone_k::Cones.Cone{T},
    k::Int,
    rhs::Point{T},
    ::Point{T},
    rhs_sub::Point{T},
) where {T <: Real}
    setup_rhs_z_k(rhs_sub, rhs, k, cone_k, true)
    rhs_sub.z_views[k] .*= -1
    return
end

function solve_subsystem3(syssolver::SymIndefSystemSolver, ::Solver, sol::Point, rhs::Point)
    solve_blocks(syssolver.solver, sol.vec, rhs.vec)
    return sol
end
