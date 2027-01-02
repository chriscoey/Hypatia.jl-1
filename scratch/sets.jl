# all example instances of all sets with their checks; prints the smallest tolerance that each check needs. args: part, parts, sets
import LinearAlgebra
using Test
const ROOT = get(ENV, "HYP_ROOT", pwd())
include(joinpath(ROOT, "examples", "Examples.jl"))
import Hypatia
using Main.Examples
(part, parts) = parse.(Int, ARGS[1:2]); wanted = split(ARGS[3], ",")
println("# ", VERSION, " ", Sys.CPU_NAME, " ", part)
k = 0; seen = Set()
for (mod, insts) in Examples.get_test_instances(), (ex, (type, sets)) in insts, set in wanted
    haskey(sets, set) || continue
    for inst in sets[set]
        key = (mod, ex, string(inst)); key in seen && continue; push!(seen, key)
        global k += 1; mod1(k, parts) == part || continue
        empty!(Examples.REC); out = Ref{Any}(nothing)
        msg = open(tempname(), "w") do io
            redirect_stdio(stdout = io, stderr = io) do
                try
                    @testset "x" begin out[] = Examples.run_instance(type{Float64}, inst...; default_options = (; verbose = false, iter_limit = 1000, time_limit = 600), verbose = false) end
                    "pass"
                catch e
                    e isa Test.TestSetException ? "FAIL " * join([first(string(x.orig_expr) * " : " * string(x isa Test.Fail ? x.data : x.value), 150) for x in e.errors_and_fails], " ;; ") : "ERROR " * first(sprint(showerror, e), 150)
                end
            end
        end
        r = out[]
        println("SET ", join([mod, ex, set, replace(string(inst), " " => "", "Main.Examples." => "")], " "), " | ", r === nothing ? "-" : "$(r.status) $(r.iters) $(round(r.solve_time; digits = 1))", " | ", msg)
        for (site, need, tol) in Examples.REC; println("REC ", site, " ", need, " ", tol); end
        flush(stdout)
    end
end
println("# done")
