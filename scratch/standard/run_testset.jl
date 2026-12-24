# run only the testsets whose source line matches ARGS[2:end] in the test file ARGS[1]
using Test, LinearAlgebra, Random, SparseArrays
import LinearMaps
import Hypatia, Hypatia.Cones, Hypatia.Solvers
import Hypatia.Cones: Cone
println(pathof(Hypatia))
all_reals = [Float32, Float64, BigFloat]
diff_reals = [Float64, BigFloat]
file = ARGS[1]
lines = split(read(file, String), '\n')
for pat in ARGS[2:end], i in findall(l -> occursin("@testset", l) && occursin(pat, l), lines)
    indent = length(lines[i]) - length(lstrip(lines[i]))
    j = findnext(l -> l == " "^indent * "end", lines, i + 1)
    println("lines ", i, ":", j)
    include_string(Main, join(lines[i:j], '\n'), file)
end
