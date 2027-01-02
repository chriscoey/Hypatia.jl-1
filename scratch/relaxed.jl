# every example instance with relaxed tolerances, at the default tolerances and with its checks.
# args: part, parts, variant (default, dense, sparse, symindef, nopre), seeds
import LinearAlgebra
using LinearAlgebra, Test, Printf, Random
const ROOT = get(ENV, "HYP_ROOT", pwd())
include(joinpath(ROOT, "examples", "Examples.jl"))
import Hypatia, JuMP
using Main.Examples
const S = Hypatia.Solvers
(part, parts) = parse.(Int, ARGS[1:2])
variant = ARGS[3]
seeds = parse.(Int, split(ARGS[4], ","))
only_ex = length(ARGS) > 4 ? split(ARGS[5], ",") : nothing
istol(k) = startswith(String(k), "tol") || startswith(String(k), "default_tol") || k == :near_factor
seen = Set(); list = []
for (mod, insts) in Examples.get_test_instances(), (ex, (type, sets)) in insts, (set, subset) in sets, inst in subset
    o = filter(x -> x isa NamedTuple, collect(inst)); isempty(o) && continue
    any(istol, keys(o[1])) || continue
    key = (mod, ex, string(inst[1]), string(inst[2])); key in seen && continue; push!(seen, key)
    push!(list, (mod, ex, set, type{Float64}, inst, o[1]))
end
syssolver() = variant == "dense" ? S.QRCholDenseSystemSolver{Float64}() : variant == "sparse" ? S.SymIndefSparseSystemSolver{Float64}() :
    variant == "symindef" ? S.SymIndefDenseSystemSolver{Float64}() : nothing
println("# ", length(list), " instances; ", pkgdir(Hypatia), " ", VERSION, " ", Sys.CPU_NAME, " blas ", BLAS.get_num_threads(), " ", variant)
function setup(mod, type, inst, opts, seed)
    if mod == "JuMP"
        ext = (length(inst) > 1 && inst[2] isa Symbol) ? inst[2] : nothing
        (model, _) = Examples.setup_model(type, inst[1], ext, opts, Hypatia.Optimizer; rseed = seed)
        solver = JuMP.backend(model).optimizer.model.optimizer.solver
        return (solver, () -> JuMP.optimize!(model), () -> Examples.test_extra(model.ext[:inst], model))
    end
    Random.seed!(seed)
    i = type(inst[1]...)
    model = Examples.build(i)
    solver = S.Solver{Float64}(; opts...)
    return (solver, () -> (S.load(solver, model); S.solve(solver)), () -> begin
        (stats, sol) = Examples.process_result(model, solver)
        Examples.test_optimal(stats, Float64); Examples.test_extra(i, stats, sol)
    end)
end
short(x) = @sprintf("%.2e", x)
nrm(x) = isempty(x) ? 0.0 : norm(x, Inf)
for (i, (mod, ex, set, type, inst, o)) in enumerate(list), seed in seeds
    mod1(i, parts) == part || continue
    isnothing(only_ex) || string(i) in only_ex || continue
    name = join([i, mod, ex, set, replace(string(inst[1]), " " => "", "Main.Examples." => ""), length(inst) > 2 && inst[2] isa Symbol ? inst[2] : "-", o, "seed", seed], " ")
    opts = (; verbose = true, iter_limit = 1000, time_limit = parse(Float64, get(ENV, "HYP_LIMIT", "1200")), syssolver = syssolver())
    log = tempname(); err = ""; checks = "?"; solver = nothing; line = ""
    try
        (solver, run, check) = setup(mod, type, inst, opts, seed)
        open(io -> redirect_stdout(run, io), log, "w")
        m = solver.measures; r = solver.claim_ratios; sc = S.get_feas_scales(solver.model)
        line = join([S.get_status(solver), "it", S.get_num_iters(solver), "t", round(S.get_solve_time(solver); digits = 1),
            "n,p,q", solver.orig_model.n, solver.orig_model.p, solver.orig_model.q, nameof(typeof(solver.config.syssolver)),
            "ratio", short(r[1]), "xyz_feas/tol", short(m.x_feas / solver.tol_feas), short(m.y_feas / solver.tol_feas), short(m.z_feas / solver.tol_feas),
            "gap/tol", short(m.gap_t / S.max_gap_t(solver, m, solver.point.tau[])), "obj", @sprintf("%.10g %.10g", m.primal_obj, m.dual_obj),
            "|x|,|y|,|z|,|s|", short(nrm(S.get_x(solver))), short(nrm(S.get_y(solver))), short(nrm(S.get_z(solver))), short(nrm(S.get_s(solver)))], " ")
        checks = open(tempname(), "w") do io
            redirect_stdio(stdout = io, stderr = io) do
                try
                    @testset "checks" begin check() end
                    "pass"
                catch e
                    e isa Test.TestSetException || rethrow()
                    "FAIL " * join([first(string(x.orig_expr) * " : " * string(x isa Test.Fail ? x.data : x.value), 200) for x in e.errors_and_fails], " ;; ")
                end
            end
        end
    catch e
        err = first(split(sprint(showerror, e), '\n')); checks = "ERROR $err"
    end
    println(name, " | ", line, " | ", checks)
    if !(checks == "pass") && isfile(log)
        ls = readlines(log); println.("      ", ls[max(1, end - 16):end])
    end
    flush(stdout)
end
println("# done")
