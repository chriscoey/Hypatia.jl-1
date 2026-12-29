# random models with an interior primal and dual point, 4 cone types, x in K with A x = b (std) or G x + s = h, A x = b (gen),
# with (b, h) times f, c times g, or both
include("common.jl")
interior(rng, k) = (cone = k(); q = Cones.dimension(cone); Cones.setup_data!(cone); v = zeros(q); Cones.set_initial_point!(v, cone); d = 0.3 * randn(rng, q); r = rand(rng) + 0.5;
    while true; w = v + d; Cones.load_point(cone, w); Cones.reset_data(cone); Cones.is_feas(cone) && return (r * w, -Cones.grad(cone)); d /= 2; end)
const KS = Dict("lp" => (nn(12),), "soc" => ((F = T) -> Cones.EpiNormEucl{F}(4), (F = T) -> Cones.EpiNormEucl{F}(3), nn(5)),
    "psd" => ((F = T) -> Cones.PosSemidefTri{F, F}(6), nn(3), (F = T) -> Cones.PosSemidefTri{F, F}(3)),
    "exp" => ((F = T) -> Cones.HypoPerLog{F}(3), (F = T) -> Cones.HypoPerLog{F}(4), nn(4), (F = T) -> Cones.HypoPerLog{F}(3; use_dual = true)))
function make(fam, form, seed)
    rng = MersenneTwister(1000 + seed); ks = KS[fam]; s0 = reduce(vcat, [interior(rng, k)[1] for k in ks]); z0 = reduce(vcat, [interior(rng, k)[2] for k in ks]); q = length(s0)
    form == "std" && (n = q; p = 5; A = randn(rng, p, n); x0 = s0; G = -Id(n); h = zeros(n))
    form == "gen" && (n = 6; p = 2; A = randn(rng, p, n); x0 = randn(rng, n); G = randn(rng, q, n); h = s0 + G * x0)
    return M(-A' * randn(rng, p) - G' * z0, A, A * x0, G, h, ks)
end
scaled(m, f, g) = M(g * m.c, m.A, f * m.b, m.G, f * m.h, m.cones)
const FS = 10.0 .^ (-6:2:8)
for fam in ("lp", "soc", "psd", "exp"), form in ("std", "gen"), k in 1:8
    m = make(fam, form, k); v = truth(m)
    for (mode, fg) in (("bh", f -> (f, 1.0)), ("c", f -> (1.0, f)), ("both", f -> (f, f))), f in FS
        run("sweep", "$fam $form $k $mode $f", scaled(m, fg(f)...); v = v === nothing ? nothing : v * prod(fg(f)))
    end
end
