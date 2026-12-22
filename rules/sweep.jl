# statuses of random models with a known answer: sweep.jl <samples>
import Hypatia; using LinearAlgebra, SparseArrays, Random
const S = Hypatia.Solvers; const C = Hypatia.Cones; const N = parse(Int, ARGS[1])
println(pathof(Hypatia)); include("gen.jl"); const UND = Ref(0)
join_(m, m2) = (; A = cat(m.A, m2.A; dims = (1, 2)), G = cat(m.G, m2.G; dims = (1, 2)), c = vcat(m.c, m2.c), b = vcat(m.b, m2.b), h = vcat(m.h, m2.h))
function status(T, m; reduce, rescale, sp)
    s = S.Solver{T}(; verbose = false, reduce, rescale, iter_limit = 0)
    f(M) = sp ? sparse(M) : Matrix(M)
    try
        S.load(s, Hypatia.Models.Model{T}(copy(m.c), f(m.A), copy(m.b), f(m.G), copy(m.h), C.Cone{T}[C.Nonnegative{T}(length(m.h))])); S.solve(s)
    catch e; return Symbol(typeof(e)); end
    string(s.status) == "Undecided" && (UND[] += 1)
    return Symbol(s.status)
end
# a unit vector w with M w = 0 as far as T can tell, to make c or b contradictory
function perturb(m, T, delta, dual)
    M = dual ? vcat(m.A, m.G) : m.A'
    v = dual ? m.c : m.b
    K = nullspace(BigFloat.(M) ./ max.(maximum(abs, BigFloat.(M); dims = 1), eps(BigFloat)))
    isempty(K) && return nothing
    j = argmax(abs.(K[:, 1])); w = copy(v); w[j] += T(delta) * max(one(T), abs(v[j])); return dual ? merge(m, (; c = w)) : merge(m, (; b = w))
end
import GenericLinearAlgebra
for T in (Float64, Float32), reduce in (true, false), rescale in (true, false)
    rng = MersenneTwister(1); cnt = Dict{Any, Int}(); wrong = Dict{Any, Int}()
    note(k, bad) = (cnt[k] = get(cnt, k, 0) + 1; bad && (wrong[k] = get(wrong, k, 0) + 1))
    for i in 1:N
        sp = isodd(i); u = (T == Float64 ? 40 : 14)
        m = optimum_model(rng, T, T == Float64 ? 10 : 4, u); m2 = join_(m, optimum_model(rng, T, 2, 0))
        inc(st) = st in (:DualInconsistent, :PrimalInconsistent)
        note("1 solvable", inc(status(T, m; reduce, rescale, sp))); note("2 solvable, two blocks", inc(status(T, m2; reduce, rescale, sp)))
        for (k, d) in ((3, T == Float64 ? 1e-6 : 1e-2), (4, T == Float64 ? 1e-9 : 1e-3))
            md = perturb(m, T, d, true); isnothing(md) || note("$k dual contradiction $d", status(T, md; reduce, rescale, sp) != :DualInconsistent)
        end
    end
    println("$T reduce=$reduce rescale=$rescale  ", join(["$k: $(get(wrong, k, 0))/$(cnt[k])" for k in sort(collect(keys(cnt)))], " | "), "  undecided $(UND[])"); UND[] = 0; flush(stdout)
end
