# Random conic models with a known optimal value, for testing numerical thresholds.
# Each cone block is a strictly complementary pair: active (primal and dual on the boundary), slack (primal
# interior, dual zero) or tight (primal zero, dual interior). Sizes are powers of ten drawn up to a given exponent.
using LinearAlgebra, Random, Printf
import Hypatia
import Hypatia.Cones, Hypatia.Solvers, Hypatia.Models

const B = BigFloat
unit(rng, d) = normalize(randn(rng, d))
const kinds = (:lp, :soc, :rsoc, :psd, :exp, :pow, :geo, :inf, :rel)
conedim(k) = Dict(:lp => 1, :soc => 4, :rsoc => 4, :psd => 6, :exp => 3, :pow => 3, :geo => 4, :inf => 4, :rel => 3)[k]
makecone(k, T) = k == :lp ? Cones.Nonnegative{T}(1) : k == :soc ? Cones.EpiNormEucl{T}(4) : k == :rsoc ? Cones.EpiPerSquare{T}(4) :
    k == :psd ? Cones.PosSemidefTri{T, T}(6) : k == :exp ? Cones.HypoPerLog{T}(3) : k == :pow ? Cones.GeneralizedPower{T}(T[0.3, 0.7], 1) :
    k == :geo ? Cones.HypoGeoMean{T}(4) : k == :inf ? Cones.EpiNormInf{T, T}(4) : Cones.EpiRelEntropy{T}(3)
svec(M) = [i == j ? M[i, i] : sqrt(B(2)) * M[i, j] for j in 1:size(M, 1) for i in 1:j]

function interior(k, rng)
    c = makecone(k, Float64); Cones.setup_data!(c); s = zeros(conedim(k)); Cones.set_initial_point!(s, c)
    return B.(s)
end
# primal and dual points on the boundary with zero product
function active(k, rng)
    r() = B(0.3 + 1.4rand(rng))
    if k == :lp
        return ([B(0)], [B(1)])
    elseif k == :soc
        v = B.(unit(rng, 3)); v ./= norm(v); return ([1; v], [1; -v])
    elseif k == :rsoc
        (u, v) = (r(), r()); w = B.(unit(rng, 2)); w .*= sqrt(2u * v) / norm(w); return ([u; v; w], [v; u; -w])
    elseif k == :psd
        Q = Matrix(qr(B.(randn(rng, 3, 3))).Q); return (svec(Q * Diagonal([r(), r(), 0]) * Q'), svec(Q * Diagonal([0, 0, r()]) * Q'))
    elseif k == :exp
        (v, w) = (r(), r()); return ([v * log(w / v), v, w], [B(-1), log(w / v) - 1, v / w])
    elseif k == :rel # u >= w log(w / v)
        (v, w) = (r(), r()); return ([w * log(w / v), v, w], [B(1), w / v, -log(w / v) - 1])
    elseif k == :pow
        (a, b) = (B(T0(0.3)), 1 - B(T0(0.3))); (u, v) = (r(), r()); p = u^a * v^b; return ([u, v, p], [a * p / u, b * p / v, B(-1)])
    elseif k == :geo
        w = [r(), r(), r()]; g = cbrt(prod(w)); return ([g; w], [B(-1); g ./ (3 .* w)])
    else # infinity norm, two binding entries
        w = [B(1), -1, B(rand(rng) - 0.5)]; t = r() / 2; return ([1; w], [B(1), -t, 1 - t, 0])
    end
end
T0(x) = x

# scale of rows / columns: 10^U(-cs, cs); s and z sizes: 10^U(0, ·) with signs of the exponents given by ranges
function conic(rng, T, k; n = 3, na = 3, ns = 3, nt = 0, slack = 0.0, asize = 0.0, zsize = 0.0, colscale = 0.0, rowscale = 0.0, xsize = 0.0, free = false)
    d = conedim(k); k == :lp && (na = n)
    K = na + ns + nt; m = d * K
    s = zeros(B, m); z = zeros(B, m); rs = ones(B, m)
    for j in 1:K
        i = (d * (j - 1) + 1):(d * j)
        rs[i] .= B(10)^(rowscale * (2rand(rng) - 1))
        if j <= na
            (sa, za) = active(k, rng)
            s[i] = sa .* B(10)^(asize * rand(rng)); z[i] = za .* B(10)^(zsize * rand(rng)) .* B(0.1 + rand(rng))
        elseif j <= na + ns
            s[i] = interior(k, rng) .* B(10)^(slack * rand(rng))
        else
            c = makecone(k, Float64); Cones.setup_data!(c); p = zeros(d); Cones.set_initial_point!(p, c); Cones.load_point(c, p); Cones.is_feas(c)
            z[i] = -B.(Cones.grad(c)) .* B(10)^(zsize * rand(rng))
        end
    end
    G = B.(randn(rng, m, n)); x = B.(randn(rng, n)) .* B(10)^xsize
    cs = [B(10)^(colscale * (2rand(rng) - 1)) for _ in 1:n]
    G = Diagonal(rs) * G * Diagonal(cs); x ./= cs; s .*= rs; z ./= rs
    h = G * x + s; c = -G' * z
    cones = Cones.Cone{T}[makecone(k, T) for _ in 1:K]
    model = Models.Model{T}(T.(c), zeros(T, 0, n), T[], T.(G), T.(h), cones)
    return (; model, opt = dot(c, x), x, s, z)
end

function run1(model::Models.Model{T}; verbose = false, opts...) where {T}
    solver = Solvers.Solver{T}(; verbose, opts...)
    Solvers.load(solver, model)
    try
        redirect_stderr(devnull) do
            verbose ? Solvers.solve(solver) : redirect_stdout(() -> Solvers.solve(solver), devnull)
        end
    catch e
        return (solver, string("error ", typeof(e)))
    end
    return (solver, string(solver.status))
end
relerr(solver, opt) = abs(Float64(B(solver.primal_obj) - opt)) / (1 + abs(Float64(opt)))
summary(d) = join(sort(["$k $v" for (k, v) in d]), ", ")
