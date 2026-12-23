# every native test instance with one build: native.jl <type> <default|sparse|noreduce>
import Hypatia, Random; using LinearAlgebra, SparseArrays, Printf, Test
const S = Hypatia.Solvers
const T = Dict("Float64" => Float64, "Float32" => Float32, "BigFloat" => BigFloat)[ARGS[1]]
println(pathof(Hypatia)); const tree = ENV["TEST_TREE"]; const cnt = Ref(0); const cur = Ref("")
nr(r, d) = isempty(r) ? 0.0 : Float64(norm(r, Inf) / (1 + norm(d, Inf)))
function record(s)
    S.solve(s); m = s.orig_model; r = NaN
    if s.has_result
        (x, y, z, sl) = (S.get_x(s), S.get_y(s), S.get_z(s), S.get_s(s)); st = string(s.status)
        r = if occursin("PrimalInfeasible", st); Float64(norm(m.A' * y + m.G' * z, Inf) / (-dot(m.b, y) - dot(m.h, z)))
        elseif occursin("DualInfeasible", st); Float64(max(norm(m.A * x, Inf), norm(m.G * x + sl, Inf)) / -dot(m.c, x))
        else max(nr(m.c + m.A' * y + m.G' * z, m.c), nr(m.A * x - m.b, m.b), nr(m.G * x + sl - m.h, m.h)); end
    end
    cnt[] += 1
    @printf("SOLVE %s:%d %s it %d obj %.10e res %.1e qr %s\n", cur[], cnt[], s.status, s.num_iters, Float64(s.primal_obj), r, s.AG_fact === nothing ? "none" : "yes")
end
include_string(Main, replace(read(joinpath(tree, "test", "nativeinstances.jl"), String), "Solvers.solve(solver)" => "Main.record(solver)"))
include(joinpath(tree, "test", "nativesets.jl"))
opts = Dict("default" => () -> (;), "noreduce" => () -> (; reduce = false), "sparse" => () -> (; syssolver = S.SymIndefSparseSystemSolver{T}()))[ARGS[2]]
for name in unique([inst_preproc; inst_infeas; inst_minimal; T == Float64 ? inst_cones_many : inst_cones_few; inst_modify])
    cnt[] = 0; cur[] = name; Random.seed!(1)
    try
        @testset "$name" begin
            Base.invokelatest(getfield(Main, Symbol(name)), T; solver = S.Solver{T}(; verbose = false, opts()...))
        end
    catch e
        println("TEST $name ", e isa Test.TestSetException ? "failed $(e.fail)+$(e.error) of $(e.pass + e.fail + e.error)" : first(sprint(showerror, e), 200))
    end
    flush(stdout)
end
println("DONE")
