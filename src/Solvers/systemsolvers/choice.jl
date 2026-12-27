#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
automatic choice of the system solver, from the numbers of operations of the factorizations

for QRCholDense, about q m² + m³ / 3 at each iteration, for a dense matrix of dimension m, the
smaller one of n - p and q - (n - p), and about 2 n² (p + q) once, in the setup. For
SymIndefSparse, about Σⱼ lⱼ² at each iteration, if column j of the factor has lⱼ entries. An
operation of the sparse factorization takes longer, so we use the sparse solver only if it needs
fewer operations by a factor of sparse_op_cost, over typical_num_iters iterations. These two
constants are from experiments, and the results do not depend much on them. The numbers of
operations depend only on the dimensions, the cones, and the nonzeros, so the choice is
reproducible
=#

const sparse_op_cost = 30
const typical_num_iters = 20

function choose_syssolver(model::Models.Model{T}) where {T <: Real}
    dense = QRCholDenseSystemSolver{T}()
    (USE_GPL_LIBS && T <: Float64) || return dense
    (; n, p, q) = model
    m = float(max(min(n - p, q - (n - p)), 0))
    dense_ops = q * m^2 + m^3 / 3 + 2 * float(n)^2 * (p + q) / typical_num_iters
    max_ops = dense_ops / sparse_op_cost

    # often this shows that the dense solver is better, and there is no need to set up the matrix
    min_factor_ops(model) < max_ops || return dense

    sparse = SymIndefSparseSystemSolver{T}()
    block_solver = sparse.block_solver
    load(block_solver, block_system(SymIndef(), model))
    return (fact_ops(block_solver.fact_cache, block_solver.lhs) < max_ops ? sparse : dense)
end

# Lower bound of Σⱼ lⱼ² for the matrix of SymIndef. Each entry (i, j) of its lower triangle is also in the
# factor, in column i or j. So if N entries have their rows and columns among d indices, then the sum over
# these columns is at least N² / d. We use this for the whole matrix, and for the block of each cone
function min_factor_ops(model::Models.Model)
    num_cone_nz = map(model.cones) do cone
        use_hess = Cones.use_dual_barrier(cone)
        nz_idxs =
            (use_hess ? Cones.hess_nz_idxs_col_tril : Cones.inv_hess_nz_idxs_col_tril)
        return sum(j -> length(nz_idxs(cone, j)), 1:Cones.dimension(cone); init = 0.0)
    end
    # avoid a loop over all entries of a diagonal matrix
    num_nz(M) = count(!iszero, M isa Diagonal ? M.diag : M)
    (; n, p, q, A, G, cones) = model
    num_all_nz = n + p + num_nz(A) + num_nz(G) + sum(num_cone_nz; init = 0.0)
    cones_ops = sum(abs2.(num_cone_nz) ./ max.(Cones.dimension.(cones), 1); init = 0.0)
    return max(num_all_nz^2 / (n + p + q), cones_ops)
end
