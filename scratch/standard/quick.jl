import Hypatia; import Hypatia.Solvers, Hypatia.Models, Hypatia.Cones
using LinearAlgebra, Random, SparseArrays
const S = Hypatia.Solvers; const C = Hypatia.Cones; const M = Hypatia.Models
function go(c, A, b, G, h, cones; o...)
    s = S.Solver{Float64}(; verbose = false, o...); S.load(s, M.Model{Float64}(c, A, b, G, h, cones)); S.solve(s); return s
end
rng = Xoshiro(1); (n, p) = (12, 3)
cones() = C.Cone{Float64}[C.Nonnegative{Float64}(20), C.EpiNormEucl{Float64}(6), C.HypoPerLog{Float64}(3), C.PosSemidefTri{Float64, Float64}(10)]
q = 39; G = randn(rng, q, n); A = randn(rng, p, n); s0 = zeros(q); z0 = zeros(q); let i = 0
    for k in cones(); d = C.dimension(k); v = zeros(d); C.setup_data!(k); C.set_initial_point!(v, k); s0[i .+ (1:d)] = v; C.load_point(k, v); C.is_feas(k); z0[i .+ (1:d)] = -C.grad(k); i += d; end; end
x0 = randn(rng, n); b = A * x0; h = G * x0 + s0; c = -A' * randn(rng, p) - G' * z0
for w in (0, 1, 2), sp in (false, true)
    u(k...) = exp10.(w .* (2 .* rand(rng, k...) .- 1)); (dx, dy, dz) = (u(n), u(p), ones(q)); dz[1:20] = u(20); for r in (21:26, 27:29, 30:39); dz[r] .= u(); end; (o, r) = (u(), u())
    f = sp ? sparse : identity
    s = go(c .* dx .* o, f(dy .* A .* dx'), b .* dy .* r, f(dz .* G .* dx'), h .* dz .* r, cones())
    x = S.get_x(s) .* dx ./ r
    println("width $w sparse $sp $(s.status) iterations $(s.num_iters) start tau $(round(s.init_tau, sigdigits = 3)) objective $(dot(c, x)) rescale $(round(s.time_rescale, sigdigits = 2)) s, without rescaling $(go(c .* dx .* o, dy .* A .* dx', b .* dy .* r, dz .* G .* dx', h .* dz .* r, cones(); rescale = false).num_iters)")
end
for m in 10.0 .^ (4:10)
    s = go([m, 1.0], zeros(0, 2), Float64[], [-1.0 0; 0 -1; 0 1], [-m, 0, 1], C.Cone{Float64}[C.Nonnegative{Float64}(3)]); println("LP M=$m $(s.status) $(s.num_iters) $(s.primal_obj / m^2)")
end
println(go([1.0], zeros(0, 1), Float64[], [1.0; -1.0;;], [-1.0, -1.0], C.Cone{Float64}[C.Nonnegative{Float64}(2)]).status, " ", go([-1.0], zeros(0, 1), Float64[], [-1.0;;], [0.0], C.Cone{Float64}[C.Nonnegative{Float64}(1)]).status)
