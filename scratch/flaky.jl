# how often the native instances of each configuration of the tests fail at the default tolerances if c and h
# change by a few rounding errors. args: part, parts, number of runs
using Test, LinearAlgebra, Printf, Random
const ROOT = get(ENV, "HYP_ROOT", pwd())
import Hypatia; const Solvers = Hypatia.Solvers
println("# ", pkgdir(Hypatia), " ", VERSION, " ", Sys.CPU_NAME, " blas ", BLAS.get_num_threads())
const RNG = Xoshiro(1); const ON = Ref(false)
change(v::Vector{T}) where {T} = ON[] ? v .* (1 .+ 4 * eps(T) .* T.(randn(RNG, length(v)))) : v
text = read(joinpath(ROOT, "test", "nativeinstances.jl"), String); old = "Hypatia.Models.Model{T}(c, A, b, G, h, cones, obj_offset = obj_offset)"
@assert count(old, text) == 1
include_string(Main, replace(text, old => "Hypatia.Models.Model{T}(change(c), A, b, G, change(h), cones, obj_offset = obj_offset)"), joinpath(ROOT, "test", "nativeinstances.jl")); include(joinpath(ROOT, "test", "nativesets.jl"))
(part, parts, num) = parse.(Int, ARGS[1:3]); only = length(ARGS) > 3 ? ARGS[4] : ""
SI(T) = Solvers.SymIndefDenseSystemSolver{T}(); QR2(T, d) = Solvers.QRCholDenseSystemSolver{T}(; use_dual_form = d)
F = (Float64,); nopre(T) = (; rescale = false, preprocess = false, reduce = false, syssolver = SI(T))
configs = [
    ("default", vcat(inst_infeas, inst_cones_many), F, T -> (;)),
    ("nopre", inst_cones_few, F, nopre),
    ("nopre10", ["wsosinterpepinormone1", "wsosinterpepinormeucl2"], F, T -> (; nopre(T)..., default_tol_relax = 10)),
    ("relaxed", ["doublynonnegativetri1"], F, T -> (; default_tol_relax = 10)), ("relaxed", ["hyporootdettri3"], F, T -> (; default_tol_relax = 100)),
    ("relaxed", ["wsosinterpepinormone1"], F, T -> (; nopre(T)..., default_tol_relax = 10)), ("strict", ["doublynonnegativetri1", "hyporootdettri3"], F, T -> (;)),
    ("indirect", inst_indirect, F, T -> (; init_use_indirect = true, preprocess = false, reduce = false, syssolver = Solvers.SymIndefIndirectSystemSolver{T}())),
    ("primal", inst_minimal, (Float32, Float64), T -> (; syssolver = QR2(T, false))), ("dual", inst_minimal, (Float32, Float64), T -> (; syssolver = QR2(T, true))),
    ("primal", inst_cones_few, F, T -> (; syssolver = QR2(T, false))), ("dual", inst_cones_few, F, T -> (; syssolver = QR2(T, true))),
]
jobs = [(n, i, T, o) for (n, is, Ts, o) in configs for i in is for T in Ts]; total = 0; bad = 0
for (k, (name, inst, T, opts)) in enumerate(jobs)
    mod1(k, parts) == part || continue; occursin(only, "$name $inst") || continue
    fails = 0; why = Dict{String, Int}()
    for run in 1:num
        ON[] = run > 1
        msg = open(tempname(), "w") do io
            redirect_stdio(stdout = io, stderr = io) do
                try
                    @testset "x" begin eval(Symbol(inst))(T, solver = Solvers.Solver{T}(; verbose = false, opts(T)...)) end
                    ""
                catch e
                    e isa Test.TestSetException || rethrow()
                    x = e.errors_and_fails[1]; first(string(x.orig_expr) * " : " * string(x isa Test.Fail ? x.data : x.value), 130)
                end
            end
        end
        isempty(msg) || (fails += 1; why[msg] = get(why, msg, 0) + 1)
    end
    global total += num; global bad += fails
    fails > 0 && println("FLAKY ", name, " ", inst, " ", T, " | ", fails, " of ", num, " | ", first(sort(collect(why), by = last, rev = true), 2)); flush(stdout)
end
println("TOTAL ", total, " runs, ", bad, " failures")
