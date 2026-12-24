# usage: known.jl <T> <first seed>:<last seed> <out>. LPs and SOCPs whose status is known by construction. Data are built as
# rationals and rounded to T; an infeasible or unbounded model is kept only if its certificate is exact after rounding
using LinearAlgebra, Random, Logging
import Hypatia
const S = Hypatia.Solvers; const C = Hypatia.Cones; const Q = Rational{BigInt}
println(pathof(Hypatia)); Logging.disable_logging(Logging.Error)
T = getfield(Main, Symbol(ARGS[1])); (s1, s2) = parse.(Int, split(ARGS[2], ':')); io = open(ARGS[3], "w")
include(joinpath(@__DIR__, "check.jl")); io2 = open(ARGS[end] * ".tsv", "w")
two(k) = k >= 0 ? Q(big(2)^k) : Q(1, big(2)^-k)
function build(kind, soc, B, form, spread, seed)
    Random.seed!(seed); (n, q) = (4, 6); p = isodd(seed) ? 1 : 0; dims = soc ? [3] : Int[] # nonnegative rows first
    ent(d...) = [Q(rand(-9:9)) * two(rand(-spread:spread)) for _ in CartesianIndices(d)]
    inter() = vcat(Q.(rand(1:9, 3)), soc ? Q[9, rand(-4:4), rand(-4:4)] : Q.(rand(1:9, 3)))
    (A, G, x0, s0, z0, y0) = (ent(p, n), ent(q, n), Q.(rand(-5:5, n)), inter(), inter(), Q.(rand(-5:5, p)))
    d = zeros(Q, n); (yc, zc) = (zeros(Q, p), zeros(Q, q))
    if kind == :pinf
        yc = Q.(rand((-2, -1, 1, 2), p)); zc = inter(); zc[1] = 1
        G[1, :] = -(A' * yc + G[2:end, :]' * zc[2:end])
    elseif kind == :dinf
        d = Q.(rand((-2, -1, 1, 2), n)); d[n] = 1; ray = inter() .* (soc ? 1 : Q.(rand(0:1, q)))
        A[:, n] = -A[:, 1:(n - 1)] * d[1:(n - 1)]; G[:, n] = -ray - G[:, 1:(n - 1)] * d[1:(n - 1)]
    end
    # extra rows and costs that the certificate does not need
    (i, j) = randperm(n)[1:2]; E = zeros(Q, 2, n)
    if kind == :dinf; E[1, i] = d[j]; E[1, j] = -d[i]; E[2, :] = -E[1, :]; else; E[1, i] = 1; E[2, i] = -1; end
    (b, h, c) = (A * x0, G * x0 + s0, -A' * y0 - G' * z0 - E' * Q[1, 2])
    if kind == :pinf; h[1] = -dot(b, yc) - dot(h[2:end], zc[2:end]) - rand(1:9); end
    if kind == :dinf; c = ent(n); c[n] = -dot(c[1:(n - 1)], d[1:(n - 1)]) - rand(1:9); end
    e = E * x0 .+ (form == :rhs ? B : 1)
    form == :coef && (E ./= B; e = E * x0 .+ 1)
    form == :cost && (c -= E' * Q[B, 2B]) # these multiples of extra rows keep the dual feasible, or c'd unchanged
    if form == :row; G[2, :] ./= B; h[2] /= B; end # an equivalent row of the nonnegative cone
    G = vcat(E, G); h = vcat(e, h); zc = vcat(zeros(Q, 2), zc)
    (cT, AT, bT, GT, hT) = map(v -> T.(v), (c, A, b, G, h)); ex(v) = Q.(v)
    okc = kind == :pinf ? iszero(ex(AT)' * yc + ex(GT)' * zc) && dot(ex(bT), yc) + dot(ex(hT), zc) < 0 :
        kind == :dinf ? iszero(ex(AT) * d) && ex(GT) * d == G * d && dot(ex(cT), d) < 0 : true
    Ks = soc ? C.Cone{T}[C.Nonnegative{T}(5), C.EpiNormEucl{T}(3)] : C.Cone{T}[C.Nonnegative{T}(8)]
    vals = filter(!iszero, abs.(Float64.(vcat(vec(A), vec(G), b, c, h))))
    return (okc, (cT, AT, bT, GT, hT, Ks), extrema(vals))
end
want = Dict(:opt => "Optimal", :pinf => "PrimalInfeasible", :dinf => "DualInfeasible"); skipped = 0
for kind in (:opt, :pinf, :dinf), soc in (false, true), kB in (0, 10, 20, 25, 30, 40), form in (:rhs, :coef, :cost, :row), spread in (0, 10, 20), seed in s1:s2
    kB == 0 && form != :rhs && continue
    (okc, data, (lo, hi)) = build(kind, soc, two(kB), form, spread, seed)
    if !okc; global skipped += 1; continue; end
    for resc in (true, false)
        s = S.Solver{T}(; verbose = false, rescale = resc, iter_limit = 300)
        mod_ = Hypatia.Models.Model{T}(data...); r = try S.load(s, mod_); S.solve(s); "$(s.status) $(s.num_iters)" catch err; "THROW $(typeof(err))" end
        check(io2, "$T $kind $(soc ? "SOCP" : "LP") | B=2^$kB $form spread=$spread seed=$seed resc=$resc", s, r, mod_)
        println(io, "$T $kind $(soc ? "SOCP" : "LP") | B=2^$kB $form spread=$spread seed=$seed resc=$resc | $r | $(want[kind]) | $(lo) $(hi)")
    end
end
close(io); close(io2); println("skipped ", skipped)
