# the testset "indirect solvers tests" exactly as it is in test/runnativetests.jl, with the checks at factor times
# test_tol. args: factors. The factor 1 is the test itself; smaller ones show how much room the checks leave
using Test, Random, LinearAlgebra, SparseArrays
const ROOT = ENV["HYP_ROOT"]; const FILE = joinpath(ROOT, "test", "runnativetests.jl")
import Hypatia
println("# ", pkgdir(Hypatia), " ", VERSION, " ", Sys.CPU_NAME, " kernel ", unsafe_string(ccall((:openblas_get_corename64_, "libopenblas64_"), Ptr{UInt8}, ())))
text = read(FILE, String)
cut = findfirst(r"^@testset"m, text)[1]  # the definitions before the first testset
include_string(Main, text[1:prevind(text, cut)], FILE)
function find(e, name)
    e isa Expr || return nothing
    e.head == :macrocall && e.args[1] == Symbol("@testset") && any(==(name), e.args) && return e
    for a in e.args; r = find(a, name); r === nothing || return r; end
    return nothing
end
set = find(Meta.parseall(text; filename = FILE), "indirect solvers tests"); @assert set !== nothing
const RES = Any[]
# as in the file, but each instance is its own outermost testset, and its result is recorded
function test_instance_solver(inst_name::String, T::Type{<:Real}, options::NamedTuple, test_info::String = "")
    (passed, bad) = (0, Any[])
    time = @elapsed try
        ts = redirect_stdio(stdout = devnull, stderr = devnull) do
            @testset "$inst_name $T" begin
                eval(Symbol(inst_name))(T, solver = Solvers.Solver{T}(; options...))
            end
        end
        passed = ts.n_passed
    catch e
        e isa Test.TestSetException || rethrow()
        (passed, bad) = (e.pass, e.errors_and_fails)
    end
    push!(RES, ("$inst_name $T", passed, bad, time))
    return nothing
end
for factor in parse.(Float64, ARGS)
    Core.eval(Main, :(test_tol(::Type{T}) where {T} = T($factor) * sqrt(sqrt(eps(T)))))
    empty!(RES)
    Core.eval(Main, set.args[end])
    println("INDIRECT factor ", factor, " | ", length(RES), " instances, ", sum(r[2] for r in RES), " checks passed, ", sum(length(r[3]) for r in RES), " failed")
    for (name, passed, bad, time) in RES
        factor == 1 && occursin("indirect", name) && println("  ", name, " ", passed, " passed, ", length(bad), " failed, ", round(time; digits = 1), " s")
        for r in bad; println("  MISS ", name, " | ", r isa Test.Fail ? string(r.orig_expr, " : ", r.data) : first(string(r.value), 300)); end
    end
    flush(stdout)
end
