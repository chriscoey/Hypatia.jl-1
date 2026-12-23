# every native instance in both forms, with the instances' own checks of the known optimum
# usage: julia --project=<env> forms3.jl <Float64|Float32|BigFloat> <default|symindef|noreduce|nopreprocess> <output>
import Hypatia, Random, Test; using LinearAlgebra, SparseArrays, Printf, Test
const S = Hypatia.Solvers
const T = Dict("Float64" => Float64, "Float32" => Float32, "BigFloat" => BigFloat)[ARGS[1]]
const out = open(ARGS[3], "w"); const base = ENV["TEST_TREE"]; println(pathof(Hypatia))
const solves = Any[]
# residuals of the reported point or certificate for the loaded model, independent of the solver
function residuals(m, s)
    (x, y, z, sl) = (S.get_x(s), S.get_y(s), S.get_z(s), S.get_s(s)); nr(r, d) = isempty(r) ? 0.0 : Float64(norm(r, Inf) / (1 + norm(d, Inf)))
    st = string(s.status); (p, d) = (dot(m.c, x), -dot(m.b, y) - dot(m.h, z))
    if occursin("PrimalInfeasible", st); return Float64(norm(m.A' * y + m.G' * z, Inf) / d), Float64(d)
    elseif occursin("DualInfeasible", st); return Float64(max(norm(m.A * x, Inf), norm(m.G * x + sl, Inf)) / -p), Float64(-p)
    end
    return max(nr(m.c + m.A' * y + m.G' * z, m.c), nr(m.A * x - m.b, m.b), nr(m.G * x + sl - m.h, m.h)), Float64(abs(p - d) / (1 + abs(p)))
end
function record(s)
    S.solve(s); (r, g) = s.has_result ? residuals(s.orig_model, s) : (NaN, NaN)
    push!(solves, (string(s.status), s.num_iters, s.primal_obj, r, g, s.model.n - s.model.p))
end
include_string(Main, replace(read(joinpath(base, "test", "nativeinstances.jl"), String), "Solvers.solve(solver)" => "Main.record(solver)"))
include(joinpath(base, "test", "nativesets.jl"))
opts = Dict("default" => () -> (;), "noreduce" => () -> (; reduce = false), "symindef" => () -> (; syssolver = S.SymIndefDenseSystemSolver{T}()),
    "nopreprocess" => () -> (; preprocess = false, syssolver = S.SymIndefDenseSystemSolver{T}()))[ARGS[2]]
names_ = unique([inst_preproc; inst_infeas; inst_minimal; T == Float64 && ARGS[2] == "default" ? inst_cones_many : inst_cones_few; inst_modify])
for name in names_
    res = map((false, true)) do dual
        empty!(solves); Random.seed!(1); note = "ok"
        try
            @testset "$name dual=$dual" begin
                Base.invokelatest(getfield(Main, Symbol(name)), T; solver = S.Solver{T}(; verbose = false, use_dual_form = dual, opts()...))
            end
        catch e
            note = e isa Test.TestSetException ? "tests failed $(e.fail)+$(e.error) of $(e.pass + e.fail + e.error)" : "threw $(typeof(e))"
        end
        (copy(solves), note)
    end
    for i in 1:max(length(res[1][1]), length(res[2][1]))
        f(k) = i <= length(res[k][1]) ? (r = res[k][1][i]; @sprintf("%-17s it%3d dim%4d obj %14.7e res %.0e gap %.0e", r[1], r[2], r[6], Float64(r[3]), r[4], r[5])) : "none"
        same = min(length(res[1][1]), length(res[2][1])) >= i && res[1][1][i][1] == res[2][1][i][1]
        println(out, same ? "same " : "DIFF ", rpad(name, 27), " | ", f(1), " | ", f(2))
    end
    (res[1][2], res[2][2]) == ("ok", "ok") || println(out, "TESTS ", rpad(name, 26), " | primal: ", res[1][2], " | dual: ", res[2][2])
    flush(out)
end
close(out); println("done")
