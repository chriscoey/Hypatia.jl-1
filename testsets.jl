# run only the named testsets of a test file: testsets.jl <repository> <test file> <name>...
using Test; const root = joinpath(ARGS[1], "test"); const file = joinpath(root, ARGS[2])
function testset(name)
    found = Any[]; visit(e) = nothing
    function visit(e::Expr); (e.head == :macrocall && e.args[1] == Symbol("@testset") && any(a -> a == name || (a isa Expr && a.head == :string && startswith(string(first(a.args)), name)), e.args)) ? push!(found, e) : foreach(visit, e.args); end
    visit(Meta.parseall(read(file, String); filename = file)); return only(found)
end
include_string(Main, first(split(read(file, String), r"\n@testset ")), file)
# helper functions defined in the outer testset
helpers(e) = nothing
helpers(e::Expr) = e.head == :function ? @eval($e) : e.head in (:toplevel, :block, :macrocall) && foreach(helpers, e.args)
helpers(Meta.parseall(last(split(read(file, String), r"\n(?=@testset )", limit = 2)); filename = file))
println(pathof(Hypatia))
@testset "$name" for name in ARGS[3:end]; @eval $(testset(name)); end
