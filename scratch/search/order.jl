# order of the error of the combined curve: residual z + (1 - a) t g(s) of the path at the curve with a and c both of size e,
# minus its first-order part, with and without the coupling term, at an iterate off the path
using LinearAlgebra, Random, Printf
import Hypatia
const S = Hypatia.Solvers; const C = Hypatia.Cones; const M = Hypatia.Models; const T = Float64
println(pathof(Hypatia))
const calls = Ref(0)
function curve(point, st, a, c, x)
    d = (st.dir_pred, st.dir_predadj, st.dir_cent, st.dir_centadj, st.dir_cross)
    w = (a, a^2, c, c^2 * (1 - a), x * a * c)
    return point.ztsk .+ sum(w[i] .* d[i].ztsk for i in 1:5)
end
function resid(model, st, v, t)
    cand = st.temp; cand.ztsk .= v
    out = Vector{T}[]
    for (k, cone) in enumerate(model.cones)
        C.load_point(cone, cand.primal_views[k]); C.reset_data(cone); C.is_feas(cone) || return nothing
        push!(out, cand.dual_views[k] .+ t .* C.grad(cone))
    end
    push!(out, [cand.kap[] - t / cand.tau[]])
    return out
end
weight(cone, k, st, r, point, t) = S.cent_weight(st.searcher.proxsqrs[k], abs2(st.searcher.prox))
weight(::C.Nonnegative, k, st, r, point, t) = S.cent_weight.(abs2.(point.primal_views[k] .* point.dual_views[k] ./ t .- 1), abs2(st.searcher.prox))
function S.search_alpha(point::S.Point{T}, model::M.Model{T}, st::S.CombinedStepper{T}; sched::Int = S.start_sched(st))
    calls[] += 1
    if calls[] == 4
        t = st.path_mu; r0 = resid(model, st, copy(point.ztsk), t); nz = norm(point.ztsk)
        dists = [sqrt(r) for r in st.searcher.proxsqrs]; println("  distances of the cones ", round.(first(dists, 6), digits = 2))
        # first-order part: the curve is linear in a and c up to second order
        h = 1e-5
        for x in (0, 1)
            errs = map((0.2, 0.1, 0.05, 0.025)) do e
                (a, c) = (e, e)
                r = resid(model, st, curve(point, st, a, c, x), (1 - a) * t)
                isnothing(r) && return NaN
                # the first-order part is (1 - a - c w) times the residual at the point, where w is the weight in the centering direction
                maximum(norm(r[k] .- (1 .- a .- (c - a) .* weight(model.cones[k], k, st, r0[k], point, t)) .* r0[k]) / norm(point.dual_views[min(k, end)]) for k in 1:length(model.cones))
            end
            @printf("  %-18s errors at e = 0.2, 0.1, 0.05, 0.025: %.1e %.1e %.1e %.1e, orders %.2f %.2f %.2f\n", x == 0 ? "four directions" : "with coupling", errs..., (log2(errs[i] / errs[i + 1]) for i in 1:3)...)
        end
        for (k, cone) in enumerate(model.cones) # restore
            C.load_point(cone, point.primal_views[k], inv(sqrt(t))); C.load_dual_point(cone, point.dual_views[k]); C.reset_data(cone); C.is_feas(cone); C.grad(cone)
        end
    end
    return invoke(S.search_alpha, Tuple{S.Point{T}, M.Model{T}, S.Stepper{T}}, point, model, st; sched)
end
function rnd(make, K, n = 8)
    rng = MersenneTwister(1); cones = C.Cone{T}[make() for _ in 1:K]; ss = Vector{T}[]; zs = Vector{T}[]
    for cone in cones
        C.setup_data!(cone)
        for out in (ss, zs)
            p = zeros(T, C.dimension(cone))
            while true
                C.set_initial_point!(p, cone); p .*= exp(randn(rng)); p .+= 0.4 * norm(p) / sqrt(length(p)) * randn(rng, length(p))
                C.reset_data(cone); C.load_point(cone, p); C.is_feas(cone) && break
            end
            push!(out, out === ss ? copy(p) : -copy(C.grad(cone)))
        end
    end
    G = randn(rng, sum(length, ss), n); x = randn(rng, n)
    return M.Model{T}(-G' * vcat(zs...), zeros(T, 0, n), T[], G, G * x + vcat(ss...), C.Cone{T}[make() for _ in 1:K])
end
for (name, make) in ("exponential" => () -> C.HypoPerLog{T}(3), "PSD" => () -> C.PosSemidefTri{T, T}(6), "power" => () -> C.GeneralizedPower{T}([0.3, 0.7], 1), "second order" => () -> C.EpiNormEucl{T}(4), "spectral norm" => () -> C.EpiNormSpectral{T, T}(2, 3), "relative entropy" => () -> C.EpiRelEntropy{T}(7), "orthant" => () -> C.Nonnegative{T}(4))
    println(name); calls[] = 0
    s = S.Solver{T}(; verbose = false, iter_limit = 60); S.load(s, rnd(make, 6)); S.solve(s); println("  ", s.status, " ", s.num_iters)
end
