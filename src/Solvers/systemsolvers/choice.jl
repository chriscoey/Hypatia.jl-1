#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
automatic choice of the system solver

at each iteration, QRCholDense forms and factorizes a dense matrix of dimension m = n - p, with about
q m² + m³ / 3 operations, and SymIndefSparse factorizes a sparse matrix, with about Σⱼ lⱼ² operations if
column j of the factor has lⱼ entries. The sparse factorization does not use BLAS, so its operations
take longer, by a factor of about sparse_op_cost. The numbers depend only on the dimensions, the
cones and the nonzeros, so the choice is reproducible
=#

const sparse_op_cost = 30

function choose_syssolver(model::Models.Model{T}) where {T <: Real}
    dense = QRCholDenseSystemSolver{T}()
    is_matrix(M) = (M isa Union{AbstractMatrix, UniformScaling})
    if !USE_GPL_LIBS || !(T <: Float64) || !is_matrix(model.A) || !is_matrix(model.G)
        return dense
    end
    m = float(max(model.n - model.p, 0))
    max_ops = (model.q * m^2 + m^3 / 3) / sparse_op_cost

    # dense blocks of the cones alone, to avoid setting up a large matrix
    sum(hess_block_ops, model.cones; init = 0.0) < max_ops || return dense

    sparse = SymIndefSparseSystemSolver{T}()
    block_solver = sparse.block_solver
    load(block_solver, block_system(SymIndef(), model))
    return (fact_ops(block_solver.fact_cache, block_solver.lhs) < max_ops ? sparse : dense)
end

# operations to factorize the block of a cone in SymIndef if it is dense, and otherwise zero
function hess_block_ops(cone::Cones.Cone)
    dim = Cones.dimension(cone)
    use_hess = Cones.use_dual_barrier(cone)
    nz_idxs = (use_hess ? Cones.hess_nz_idxs_col_tril : Cones.inv_hess_nz_idxs_col_tril)
    return (length(nz_idxs(cone, 1)) == dim ? float(dim)^3 / 3 : 0.0)
end
