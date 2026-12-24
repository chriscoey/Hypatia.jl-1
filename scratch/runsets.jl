# usage: runsets.jl <test file> <names, separated by ;>. Run only these test sets
import Hypatia; println(pathof(Hypatia))
pats = split(ARGS[2], ";")
file = abspath(ARGS[1])
lines = readlines(file); start = findfirst(l -> startswith(l, "@testset"), lines); src = lines[1:start]; on = false
for l in lines[(start + 1):end]
    startswith(l, "    @testset") && any(p -> occursin(p, l), pats) && (global on = true; println(l))
    on && push!(src, l)
    l == "    end" && (global on = false)
end
push!(src, "end"); include_string(Main, join(src, "\n"), file)
