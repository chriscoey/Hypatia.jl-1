# native instances at the default tolerances in the configurations of the tests. arg: configurations...
using Test, LinearAlgebra, Printf
const ROOT = ENV["HYP_ROOT"]
import Hypatia; const Solvers = Hypatia.Solvers
println("# ", pkgdir(Hypatia), " ", VERSION, " ", Sys.CPU_NAME, " blas ", BLAS.get_num_threads())
include(joinpath(ROOT, "test", "nativeinstances.jl")); include(joinpath(ROOT, "test", "nativesets.jl"))
const MULT = parse(Float64, get(ENV, "MULT", "1"))
SI(T) = Solvers.SymIndefDenseSystemSolver{T}(); QR(T, d) = Solvers.QRCholDenseSystemSolver{T}(; use_dual_form = d)
R3 = (Float32, Float64, BigFloat); F = (Float64,)
configs = [
    ("default", vcat(inst_preproc, inst_infeas, inst_cones_many), F, T -> (;)),
    ("nopre", inst_cones_few, F, T -> (; rescale = false, preprocess = false, reduce = false, syssolver = SI(T))),
    ("indirect", inst_indirect, (Float64, BigFloat), T -> (; init_use_indirect = true, preprocess = false, reduce = false, syssolver = Solvers.SymIndefIndirectSystemSolver{T}())),
    ("primal", inst_minimal, R3, T -> (; syssolver = QR(T, false))), ("dual", inst_minimal, R3, T -> (; syssolver = QR(T, true))),
    ("primalfew", inst_cones_few, F, T -> (; syssolver = QR(T, false))), ("dualfew", inst_cones_few, F, T -> (; syssolver = QR(T, true))),
]
num = 0; bad = 0
for (name, insts, reals, opts) in configs
    (length(ARGS) == 0 || name in ARGS) || continue
    for inst in insts, T in reals
        log = tempname()
        solver = Solvers.Solver{T}(; verbose = true, opts(T)...)
        global num += 1
        msg = open(log, "w") do io
            redirect_stdio(stdout = io, stderr = io) do
                try
                    @testset "x" begin eval(Symbol(inst))(T, solver = solver) end
                    ""
                catch e
                    e isa Test.TestSetException || rethrow()
                    join([first(string(x.orig_expr) * " : " * string(x isa Test.Fail ? x.data : x.value), 220) for x in e.errors_and_fails], " ;; ")
                end
            end
        end
        sts = [m.captures[1] for l in eachline(log) for m in (match(r"^status is (\w+ after \d+)", l),) if !isnothing(m)]
        isempty(msg) && !any(s -> startswith(s, "Near") || startswith(s, "Slow"), sts) && continue
        isempty(msg) || (global bad += 1)
        println(name, " ", inst, " ", T, " | ", isempty(msg) ? "pass" : "FAIL", " ", join(sts, ", "), " | ", msg)
        if !isempty(msg); ls = readlines(log); k = findall(l -> occursin("status is Near", l) || occursin("status is Slow", l) || occursin("status is Num", l), ls)
            for j in k; println.("      ", ls[max(1, j - 8):j]); end; end
        flush(stdout)
    end
end
println("# ", num, " runs, ", bad, " with failures")
