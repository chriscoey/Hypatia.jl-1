# the instances that fail at the default tolerances, solved in BigFloat from their Float64 data. args: indices as in relaxed.jl, options: seed, tolerance
using LinearAlgebra, Random, Printf
const ROOT = get(ENV, "HYP_ROOT", pwd())
include(joinpath(ROOT, "examples", "Examples.jl"))
import Hypatia, JuMP
using Main.Examples
const S = Hypatia.Solvers; const C = Hypatia.Cones
setprecision(BigFloat, parse(Int, get(ENV, "PREC", "256")))
using DoubleFloats
const B = Double64
big_cone(c::C.WSOSInterpNonnegative{T, R}) where {T, R} = C.WSOSInterpNonnegative{B, R <: Complex ? Complex{B} : B}(c.dim, map(P -> B.(P), c.Ps); use_dual = C.use_dual_barrier(c) ? false : true)
big_cone(c::C.WSOSInterpPosSemidefTri) = C.WSOSInterpPosSemidefTri{B}(c.R, c.U, map(P -> B.(P), c.Ps))
big_cone(c::C.Nonnegative) = C.Nonnegative{B}(C.dimension(c))
big_cone(c::C.EpiNormEucl) = C.EpiNormEucl{B}(C.dimension(c))
big_cone(c::C.EpiNormInf{T, R}) where {T, R} = C.EpiNormInf{B, R <: Complex ? Complex{B} : B}(C.dimension(c); use_dual = C.use_dual_barrier(c))
big_cone(c::C.EpiNormSpectral{T, R}) where {T, R} = C.EpiNormSpectral{B, R <: Complex ? Complex{B} : B}(c.d1, c.d2; use_dual = C.use_dual_barrier(c))
big_cone(c::C.PosSemidefTri{T, R}) where {T, R} = C.PosSemidefTri{B, R <: Complex ? Complex{B} : B}(C.dimension(c))
instances = Dict{String, Any}(
    "reg1" => ("native", "matrixregression", (false, 15, 10, 20, 0, 0.1, 0.1, 0, 0)),
    "reg2" => ("native", "matrixregression", (false, 100, 8, 12, 0, 0, 0, 0, 0)),
    "reg3" => ("native", "matrixregression", (false, 100, 8, 12, 0.1, 0.1, 0.1, 0.2, 0.2)),
    "reg4" => ("native", "matrixregression", (true, 100, 8, 12, 0, 0.1, 0.1, 0, 0)),
    "contraction" => ("JuMP", "contraction", (0.7, 4, 1e-3, true, true)),
    "region" => ("JuMP", "regionofattr", (10, true)),
    "func4" => ("JuMP", "shapeconregr", (5, 500, :func4, 5, 6, true, true, true, true, false)),
)
function float_model(name, seed = 1)
    (mod, ex, args) = instances[name]
    type = Examples.get_test_instances(mod, ex)[1]{Float64}
    if mod == "JuMP"
        (model, _) = Examples.setup_model(type, args, nothing, (; verbose = false), Hypatia.Optimizer; rseed = seed)
        return JuMP.backend(model).optimizer.model.optimizer.solver.orig_model
    end
    Random.seed!(seed)
    return Examples.build(type(args...))
end
big_model(m) = Hypatia.Models.Model{B}(B.(m.c), B.(Matrix(m.A)), B.(m.b), B.(Matrix(m.G)), B.(m.h), C.Cone{B}[big_cone(c) for c in m.cones]; obj_offset = B(m.obj_offset))
nrm(x) = isempty(x) ? 0.0 : Float64(norm(x, Inf))
function report(name, m, opts)
    solver = S.Solver{eltype(m.c)}(; verbose = false, opts...)
    S.load(solver, m); S.solve(solver)
    println(@sprintf("%-28s %s %s it %d t %.1f obj %.17g %.17g tau %.2e kap %.2e |x| %.3e |y| %.3e |z| %.3e |s| %.3e", name, eltype(m.c), S.get_status(solver), S.get_num_iters(solver), S.get_solve_time(solver),
        Float64(S.get_primal_obj(solver)), Float64(S.get_dual_obj(solver)), Float64(solver.point.tau[]), Float64(solver.point.kap[]), nrm(S.get_x(solver)), nrm(S.get_y(solver)), nrm(S.get_z(solver)), nrm(S.get_s(solver))))
    flush(stdout)
    return solver
end
if abspath(PROGRAM_FILE) == @__FILE__
    for name in ARGS
        m = float_model(name)
        println("# ", name, " n,p,q ", (m.n, m.p, m.q), " cones ", [nameof(typeof(c)) for c in m.cones][1:min(end, 6)], " |c| ", nrm(m.c), " |h| ", nrm(m.h), " G ", extrema(abs, filter(!iszero, Matrix(m.G))))
        report(name, m, (;))
        M = big_model(m)
        for k in parse.(Int, split(get(ENV, "DIGITS", "8,12,16,20"), ","))
            report("$name 1e-$k", M, (; tol_rel_opt = B(10.0)^-k, tol_abs_opt = B(10.0)^-k, tol_feas = B(10.0)^-k, tol_infeas = B(10.0)^(-1.5k), tol_illposed = B(10.0)^(-1.5k)))
        end
    end
end
