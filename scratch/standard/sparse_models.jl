# small sparse models without equalities (one with): status, iterations, objective, and the
# allocations of the products with G. Run in both environments and compare with diff:
#   julia --project=<env> sparse_models.jl [<log>]
using LinearAlgebra, SparseArrays, Random, Printf
import LinearMaps
import Hypatia
import Hypatia.Cones
import Hypatia.Solvers
println("Hypatia from ", pathof(Hypatia))
io = isempty(ARGS) ? stdout : open(ARGS[1], "w")

# strictly feasible primal and dual, so solvable: s and z interior, x random
function interior(cone, T)
    Cones.setup_data!(cone)
    s = Cones.set_initial_point!(zeros(T, Cones.dimension(cone)), cone)
    s .*= T(1 + rand())
    Cones.reset_data(cone)
    Cones.load_point(cone, s)
    @assert Cones.is_feas(cone)
    z = -Cones.grad(cone)
    return Cones.use_dual_barrier(cone) ? (z, s) : (s, z)
end

function random_model(T, cones, G; p = 0)
    n = size(G, 2)
    pairs = [interior(cone, T) for cone in cones]
    (s, z) = (reduce(vcat, first.(pairs)), reduce(vcat, last.(pairs)))
    x = T.(randn(n))
    A = [sparse(T.(randn(p, 5))) spzeros(T, p, n - 5)]
    return Hypatia.Models.Model{T}(-G' * z - A' * ones(T, p), A, A * x, G, G * x + s, cones)
end

lp(T, n, q) = (Cones.Cone{T}[Cones.Nonnegative{T}(q)], T.(sprandn(q, n, 0.02) + [sparse(-1.0I, n, n); spzeros(q - n, n)]))
soc(T, n) = (Cones.Cone{T}[Cones.EpiNormEucl{T}(4) for _ in 1:(div(n, 4) * 2)], T.([sparse(-1.0I, 4 * div(n, 4), n); sprandn(4 * div(n, 4), n, 0.02)]))
psd(T, d) = (q = Cones.svec_length(d); (Cones.Cone{T}[Cones.PosSemidefTri{T, T}(q), Cones.Nonnegative{T}(q)], T.([sparse(-1.0I, q, q); sprandn(q, q, 0.01)])))
logc(T, n) = (Cones.Cone{T}[Cones.HypoPerLog{T}(3) for _ in 1:n], T.([sprandn(3n - n, n, 0.02); sparse(-1.0I, n, n)]))

function report(name, T, model; options...)
    solver = Solvers.Solver{T}(; verbose = false, options...)
    Solvers.load(solver, model)
    Solvers.solve(solver)
    kind = (hasproperty(solver, :G_prod) ? (solver.G_prod isa SparseMatrixCSC ? "sparse" : "as in the model") : "as in the model")
    line(tag) = @sprintf("%-28s %-9s %-14s %3d %.6e", name * tag, T, Solvers.get_status(solver), Solvers.get_num_iters(solver), Float64(Solvers.get_primal_obj(solver)))
    println(io, line(""))
    if solver.reuse_setup
        Solvers.modify_h(solver, model.h .* T(1.5))
        Solvers.modify_c(solver, model.c .* T(0.5))
        Solvers.solve(solver)
        println(io, line(", modified"))
    end
    return
end

for T in (Float64, Float32, BigFloat)
    Random.seed!(1)
    small = (T == BigFloat)
    report("LP", T, random_model(T, lp(T, small ? 40 : 100, small ? 60 : 200)...))
    report("LP, dense Matrix", T, random_model(T, lp(T, small ? 40 : 100, small ? 60 : 200)...) |> m -> (m.G = Matrix(m.G); m))
    report("SOC", T, random_model(T, soc(T, small ? 40 : 100)...))
    report("PSD", T, random_model(T, psd(T, small ? 8 : 12)...))
    report("log", T, random_model(T, logc(T, small ? 40 : 80)...))
    report("LP, 2 equalities", T, random_model(T, lp(T, small ? 40 : 100, small ? 60 : 200)...; p = 2))
    if T == Float64
        m() = (Random.seed!(3); random_model(T, lp(T, 100, 200)...))
        report("LP, dense G", T, random_model(T, Cones.Cone{T}[Cones.Nonnegative{T}(60)], randn(60, 20)))
        for S in (:SymIndefSparseSystemSolver, :SymIndefDenseSystemSolver, :NaiveElimDenseSystemSolver, :NaiveDenseSystemSolver), use_dense_model in (nothing, true)
            S == :SymIndefSparseSystemSolver && use_dense_model === true && continue
            report("$(replace(string(S), "SystemSolver" => "")) $use_dense_model", T, m(); syssolver = getfield(Solvers, S){T}(), use_dense_model)
        end
        for reduce in (true, false), use_dense_model in (true, false)
            report("QRChol $reduce $use_dense_model", T, m(); reduce, use_dense_model)
        end
        l = m()
        l.G = LinearMaps.LinearMap(l.G)
        report("indirect, LinearMap", T, l; syssolver = Solvers.SymIndefIndirectSystemSolver{T}(), init_use_indirect = true, preprocess = false, iter_limit = 5)
        l = m()
        l.G = LinearMaps.LinearMap(l.G)
        report("QRChol, LinearMap", T, l)
        for (name, G) in ("adjoint" => sparse(-1.0I, 50, 50)', "Diagonal" => Diagonal(-ones(50)), "UniformScaling" => -1.0I), use_dense_model in (nothing, false)
            cones = Cones.Cone{T}[Cones.Nonnegative{T}(50)]
            report("$name $use_dense_model", T, Hypatia.Models.Model{T}(collect(1.0:50), zeros(0, 50), T[], G, -ones(50), cones); use_dense_model)
        end
    end
end
io === stdout || close(io)
