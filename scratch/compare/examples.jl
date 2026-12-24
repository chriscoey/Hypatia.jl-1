# usage: examples.jl <repo> <k>/<parts> <out>. Every parts-th example, from the k-th. Status lines printed by the minimal example instances
import Hypatia
println(pathof(Hypatia)); include(joinpath(abspath(ARGS[1]), "examples", "Examples.jl")); (k, parts) = parse.(Int, split(ARGS[2], '/')); io = open(ARGS[3], "w"); num = 0
for (mod, insts) in Examples.get_test_instances(), (ex, (ex_type, sets)) in insts
    global num += 1; mod1(num, parts) == k || continue
    for (j, inst) in enumerate(get(sets, "minimal", []))
        tmp = tempname(); err = ""
        open(tmp, "w") do f
            redirect_stdio(stdout = f, stderr = devnull) do
                try Examples.run_instance(ex_type{Float64}, inst...; default_options = (; verbose = true, iter_limit = 250), test = false, verbose = false)
                catch e; err = " THROW $(typeof(e))"; end
            end
        end
        st = [m[1] * " " * m[2] for m in eachmatch(r"status is (\w+) after (\d+) iter", read(tmp, String))]
        println(io, "examples | $mod $ex $j | ", isempty(st) ? "none" : join(st, ","), err, " | ? | 1 1"); flush(io)
    end
end
close(io)
