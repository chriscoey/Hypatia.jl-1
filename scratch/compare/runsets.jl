# usage: runsets.jl <out>, which stays empty. The test sets that belong to the compared commits, as they are in the version that is run
import Hypatia; println(pathof(Hypatia))
pats = ("reason for stopping", "near tolerances", "ill-posedness is no reason", "interior points close to zero", "certificate accuracy", "rescal", "modif")
file = joinpath(pkgdir(Hypatia), "test", "runnativetests.jl") # as the file of the code, so that @__DIR__ is right
lines = readlines(file); start = findfirst(==("@testset \"native tests\" begin"), lines); src = lines[1:start]; on = false
for l in lines[(start + 1):end]
    startswith(l, "    @testset") && any(p -> occursin(p, l), pats) && (global on = true; write(stdout, l, "\n"))
    on && push!(src, l)
    l == "    end" && (global on = false)
end
push!(src, "end"); include_string(Main, join(src, "\n"), file); touch(ARGS[1])
