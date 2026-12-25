# usage: native.jl <repo with the instances> <T> <k>/<parts> <out>. Every parts-th instance, from the k-th. Status and iterations of the native test instances
using LinearAlgebra, Random, Logging, Test
import Hypatia
const S = Hypatia.Solvers
println(pathof(Hypatia)); include(joinpath(abspath(ARGS[1]), "test", "nativeinstances.jl")); Logging.disable_logging(Logging.Error)
T = getfield(Main, Symbol(ARGS[2])); (k, parts) = parse.(Int, split(ARGS[3], '/')); io = open(ARGS[4], "w")
names_ = [Symbol(m[1]) for m in eachmatch(r"^function ([a-z_0-9]+)\(T; options\.\.\.\)"m, read(joinpath(abspath(ARGS[1]), "test", "nativeinstances.jl"), String))][k:parts:end]
struct Quiet <: Test.AbstractTestSet; res::Vector{Any}; end
Quiet(::AbstractString; kw...) = Quiet(Any[])
Test.record(q::Quiet, x) = (push!(q.res, x); x)
Test.finish(q::Quiet) = q
cfgs = ("default" => () -> (;), (hasfield(S.Solver{T}, :reduce) ? ["noreduce" => () -> (; reduce = false)] : [])..., "norescale" => () -> (; rescale = false), "symindef" => () -> (; syssolver = S.SymIndefDenseSystemSolver{T}()))
for (cn, cfg) in cfgs, relax in (10, 1), nm in names_
    T == BigFloat && cn != "default" && continue
    Random.seed!(1); s = S.Solver{T}(; verbose = false, default_tol_relax = T(relax), cfg()...); res = Any[]
    err = try
        redirect_stderr(devnull) do; @testset Quiet "x" begin; ts = Test.get_testset(); try; getfield(Main, nm)(T; solver = s); finally; append!(res, ts.res); end; end; end; ""
    catch e; string(" THROW ", typeof(e)); end
    bad = count(x -> x isa Union{Test.Fail, Test.Error}, res)
    println(io, "native $T $cn | $nm relax=$relax | $(s.status) $(s.num_iters)$err | failed=$bad | 1 1")
end
close(io)
