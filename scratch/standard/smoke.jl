import Hypatia, Random
using LinearAlgebra
const C = Hypatia.Cones; const M = Hypatia.Models; const S = Hypatia.Solvers
println(pathof(Hypatia))
function interior(cone, rng)
    C.setup_data!(cone); d = C.dimension(cone); p = zeros(d); C.set_initial_point!(p, cone)
    while true
        q = p + 0.4 * norm(p) / sqrt(d) * randn(rng, d); C.reset_data(cone); C.load_point(cone, q); C.is_feas(cone) && return q * exp(2 * randn(rng))
    end
end
function model(make, K, n, big, seed)
    rng = Random.Xoshiro(seed); cones = C.Cone{Float64}[make() for _ in 1:K]
    s = reduce(vcat, [interior(make(), rng) for _ in 1:K]); z = reduce(vcat, [(c = make(); p = interior(c, rng); C.reset_data(c); C.load_point(c, p); C.is_feas(c); -copy(C.grad(c))) for _ in 1:K])
    G = big * randn(rng, length(s), n); x = randn(rng, n); off = [0; cumsum(C.dimension.(cones))]
    dual = any(C.use_dual_barrier, cones); (s, z) = dual ? (z, s) : (s, z)
    return M.Model{Float64}(-G' * z, zeros(0, n), Float64[], G, G * x + s, cones)
end
function test(label)
for (name, make) in ("exp" => () -> C.HypoPerLog{Float64}(3), "soc" => () -> C.EpiNormEucl{Float64}(4), "psd" => () -> C.PosSemidefTri{Float64, Float64}(10), "pow" => () -> C.GeneralizedPower{Float64}([0.3, 0.7], 1), "orth" => () -> C.Nonnegative{Float64}(30), "geo" => () -> C.HypoGeoMean{Float64}(5)), (K, big) in ((3, 1.0), (30, 1.0), (30, 50.0))
    out = map(1:3) do seed
        solver = S.Solver{Float64}(; verbose = false, iter_limit = 300); S.load(solver, model(make, K, 5, big, seed)); S.solve(solver); "$(solver.status) $(solver.num_iters)"
    end
    println(label, " ", name, " cones ", K, " G times ", big, "  ", join(out, ", "))
end
end
test(ENV["LABEL"])
