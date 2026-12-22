# random models with a known optimal value, and with a contradiction of relative size d added: harm.jl <samples> <T>
import Hypatia; using LinearAlgebra, SparseArrays, Random; import GenericLinearAlgebra
const S = Hypatia.Solvers; const C = Hypatia.Cones; const N = parse(Int, ARGS[1]); const T = ARGS[2] == "Float32" ? Float32 : Float64
println(pathof(Hypatia)); include("gen.jl")
function run(m; reduce, rescale)
    s = S.Solver{T}(; verbose = false, reduce, rescale, iter_limit = 100)
    try
        S.load(s, Hypatia.Models.Model{T}(copy(m.c), Matrix(m.A), copy(m.b), Matrix(m.G), copy(m.h), C.Cone{T}[C.Nonnegative{T}(length(m.h))])); S.solve(s)
    catch e; ENV["RULE"] == "certificate" && println("error ", sprint(showerror, e)[1:min(end, 150)]); return ("error", NaN, NaN); end
    x = S.get_x(s); y = S.get_y(s); z = S.get_z(s)
    viol = max(norm(m.A * x - m.b, Inf) / (1 + norm(m.b, Inf)), norm(m.A' * y + m.G' * z + m.c, Inf) / (1 + norm(m.c, Inf)))
    return (string(s.status), viol / s.tol_feas, abs(S.get_primal_obj(s) - m.opt) / (1 + abs(m.opt)))
end
function perturb(m, delta, dual)
    M = dual ? vcat(m.A, m.G) : m.A'; v = dual ? m.c : m.b
    K = nullspace(BigFloat.(M) ./ max.(maximum(abs, BigFloat.(M); dims = 1), eps(BigFloat)))
    isempty(K) && return nothing
    j = argmax(abs.(K[:, 1])); w = copy(v); w[j] += T(delta) * max(one(T), abs(v[j])); return dual ? merge(m, (; c = w)) : merge(m, (; b = w))
end
# a primal model with a repeated equality
dup(m) = merge(m, (; A = vcat(m.A, sum(m.A; dims = 1)), b = vcat(m.b, sum(m.b))))
for reduce in (true, false), rescale in (true, false)
    rng = MersenneTwister(2); cnt = Dict{Tuple{String, String}, Int}()
    note(k, r, solvable) = begin
        (st, viol, err) = r; inc = endswith(st, "Inconsistent")
        v = inc ? (solvable ? "FALSE INCONSISTENT" : "found") : st in ("Optimal", "NearOptimal") ? (viol > 10 ? "OPTIMAL BUT VIOLATED" : "optimal within tolerance") : st == "Undecided" ? "undecided" : st == "error" ? "error" : (solvable ? "other status" : "not optimal")
        cnt[(k, v)] = get(cnt, (k, v), 0) + 1
    end
    for i in 1:N
        m = optimum_model(rng, T, T == Float64 ? 6 : 3, T == Float64 ? 30 : 10); note("solvable", run(m; reduce, rescale), true); note("solvable, repeated equality", run(dup(m); reduce, rescale), true)
        for d in (T == Float64 ? (1e-4, 1e-6, 1e-7, 1e-8, 1e-10, 1e-12) : (1e-1, 1e-2, 1e-3, 1e-4)), dual in (true, false)
            md = perturb(dual ? m : dup(m), d, dual); isnothing(md) || note("$(dual ? "dual" : "primal") contradiction $d", run(md; reduce, rescale), false)
        end
    end
    println("== $T reduce=$reduce rescale=$rescale"); for k in sort(unique(first.(keys(cnt)))); println("  ", rpad(k, 32), join(["$(v[2]) $(cnt[v])" for v in sort(collect(keys(cnt))) if v[1] == k], " | ")); end; flush(stdout)
end
