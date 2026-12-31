# Is the claim `Optimal` true in the model that Hypatia solved, after its rescaling and preprocessing? Everything in 256
# bits, from solver.model and solver.point. The cones are those of known/check.jl, which uses no function of Hypatia.
# One line per claim: set|model|version|iterations|error of the row in tolerances
#   |exact residuals of x, y, z and exact gap, each divided by its tolerance|the same as the solver computed them
#   |largest residual in eps of its terms|s: eps of its entries that move it inside, cone|z: the same
#   |primal and dual value|if the error is over 2 tolerances: optimal value of this model, the interval proved for it by
#   the point, and the error that residuals and gap at their tolerances could explain|status of that solve|equations kept by the preprocessing
#   |eps of the terms that remove the excess of a residual, and of the gap, and the number of terms
module Chk
include(joinpath(@__DIR__, "known", "check.jl"))
end
import Hypatia
const HC = Hypatia.Cones
const HS = Hypatia.Solvers
const BF = BigFloat
const LAST = Ref{Any}(nothing) # the solver of the last model, and its cones if they are known
const CERT_OUT = open(replace(ENV["OUT"], ".txt" => ".cert"), "a")

iscomplex(::HC.Cone) = false
for K in (:PosSemidefTri, :EpiNormInf, :EpiNormSpectral, :EpiNormSpectralTri, :MatrixEpiPerSquare, :HypoPerLogdetTri, :HypoRootdetTri, :EpiTrRelEntropyTri)
    @eval iscomplex(::HC.$K{T, R}) where {T, R} = R <: Complex
end
side(c, len) = c ? isqrt(len) : (isqrt(8len + 1) - 1) ÷ 2
norm1(a) = big.(a) ./ sum(big.(a))
function kd(k::HC.Cone)
    (c, q) = (iscomplex(k), HC.dimension(k)); K(t, d...; p = nothing) = Chk.KD(t, c, d, p)
    k isa HC.Nonnegative && return K(:nn, q)
    k isa HC.PosSemidefTri && return K(:psd, side(c, q))
    k isa HC.DoublyNonnegativeTri && return K(:dnn, side(c, q))
    k isa HC.EpiNormEucl && return K(:l2, q)
    k isa HC.EpiPerSquare && return K(:sq, q)
    k isa HC.EpiNormInf && return K(:inf, (q - 1) ÷ (c ? 2 : 1))
    k isa HC.EpiNormSpectralTri && return K(:spt, side(c, q - 1))
    k isa HC.EpiNormSpectral && return K(:spm, k.d1, k.d2)
    k isa HC.MatrixEpiPerSquare && return K(:mps, k.d1, k.d2)
    k isa HC.GeneralizedPower && return K(:gp, q - length(k.α); p = norm1(k.α))
    k isa HC.HypoPowerMean && return K(:pm, q - 1; p = norm1(k.α))
    k isa HC.HypoGeoMean && return K(:gm, q - 1)
    k isa HC.HypoRootdetTri && return K(:rd, side(c, q - 1))
    k isa HC.HypoPerLog && return K(:lg, q - 2)
    k isa HC.HypoPerLogdetTri && return K(:ld, side(c, q - 2))
    k isa HC.EpiRelEntropy && return K(:re, (q - 1) ÷ 2)
    k isa HC.EpiTrRelEntropyTri && return K(:tr, side(c, (q - 1) ÷ 2))
    error("no 256-bit test for $(typeof(k))")
end
# the same cone in 256 bits, only for the optimal value
function bigcone(k::HC.Cone)
    (q, use_dual, R) = (HC.dimension(k), HC.use_dual_barrier(k), iscomplex(k) ? Complex{BF} : BF)
    for K in (HC.Nonnegative, HC.EpiNormEucl, HC.EpiPerSquare); k isa K && return K{BF}(q); end
    k isa HC.PosSemidefTri && return HC.PosSemidefTri{BF, R}(q)
    k isa HC.EpiNormInf && return HC.EpiNormInf{BF, R}(q; use_dual)
    k isa HC.GeneralizedPower && return HC.GeneralizedPower{BF}(big.(k.α), q - length(k.α); use_dual)
    k isa HC.HypoPowerMean && return HC.HypoPowerMean{BF}(big.(k.α); use_dual)
    for K in (HC.HypoGeoMean, HC.HypoPerLog, HC.EpiRelEntropy, HC.DoublyNonnegativeTri); k isa K && return K{BF}(q; use_dual); end
    for K in (HC.HypoPerLogdetTri, HC.HypoRootdetTri, HC.EpiNormSpectralTri, HC.EpiTrRelEntropyTri); k isa K && return K{BF, R}(q; use_dual); end
    error("no 256-bit cone for $(typeof(k))")
end
# 0 if x is inside, else the number of eps by which its entries have to change to be inside: n is a normal of the cone at
# x, since the other point of the pair is one on the central path
function eps_outside(test, x, n, e)
    r = test(x)
    r == :in && return 0.0
    r == :und && return NaN
    for k in 2.0 .^ (-3:0.25:60)
        test(x .* (1 .+ k * e .* sign.(x .* n))) == :in && return k
    end
    return Inf
end
g3(x) = isnan(x) ? "-" : string(round(Float64(x); sigdigits = 3))
nrminf(v) = isempty(v) ? zero(BF) : maximum(abs, v)
function certify(set, id, iters, err)
    (sol, ks) = LAST[]
    (m, pt, ms, T) = (sol.model, sol.point, sol.measures, typeof(sol.mu)); e = big(eps(T))
    (c, A, b, G, h) = (big.(Array(m.c)), big.(Matrix(m.A)), big.(Array(m.b)), big.(Matrix(m.G)), big.(Array(m.h)))
    t = big(pt.tau[]); (x, y, z, s) = (big.(pt.x) / t, big.(pt.y) / t, big.(pt.z) / t, big.(pt.s) / t)
    # c + rx, b + ry and h + rz are the nearby model that the point solves
    (rx, ry, rz) = (-(A' * y + G' * z + c), A * x - b, s + G * x - h)
    (p, d) = (dot(c, x), -dot(b, y) - dot(h, z)); (p2, d2) = (p + dot(rx, x), d - dot(ry, y) - dot(rz, z))
    (lo, hi) = extrema((p, d, p2, d2)); tol = big(sol.tol_feas); gtol = max(big(sol.tol_abs_opt), sol.tol_rel_opt * max(1, min(abs(p), abs(d))))
    exact = (nrminf(rx) / (1 + nrminf(c)) / tol, nrminf(ry) / (1 + nrminf(b)) / tol, nrminf(rz) / (1 + nrminf(h)) / tol, (hi - lo) / gtol)
    seen = (ms.x_feas / tol, ms.y_feas / tol, ms.z_feas / tol, ms.gap_t / t / gtol)
    terms = ((rx, abs.(A') * abs.(y) + abs.(G') * abs.(z) + abs.(c)), (ry, abs.(A) * abs.(x) + abs.(b)), (rz, abs.(s) + abs.(G) * abs.(x) + abs.(h)))
    back = maximum(maximum((iszero(r) ? zero(BF) : abs(r) / a for (r, a) in zip(rt...)); init = zero(BF)) for rt in terms) / e
    # what is over its tolerance: the change of its terms, in eps, that removes the excess, and the number of these terms.
    # A sum of n rounded terms can be wrong by about n eps of them
    lim = (tol * (1 + nrminf(c)), tol * (1 + nrminf(b)), tol * (1 + nrminf(h)))
    need = maximum(maximum((abs(r) > l ? (abs(r) - l) / a / e : zero(BF) for (r, a) in zip(rt...)); init = zero(BF)) for (rt, l) in zip(terms, lim))
    (cx, by, hz) = (dot(abs.(c), abs.(x)), dot(abs.(b), abs.(y)), dot(abs.(h), abs.(z)))
    size = cx + by + hz + dot(terms[1][2], abs.(x)) + dot(terms[2][2], abs.(y)) + dot(terms[3][2], abs.(z))
    needgap = max(hi - lo - gtol, 0) / size / e
    nterms = length(c) + length(b) + length(h)
    # s is in K and z in K*, or the opposite if the cone has the barrier of the dual
    kds = ks === nothing ? [(kd(k), HC.use_dual_barrier(k)) for k in m.cones] : [(Chk.KD(k.t, k.c, k.d, k.p), ud) for (k, ud) in zip(ks...)]
    (os, oz) = ((0.0, "-"), (0.0, "-"))
    inprim(k, hint) = v -> Chk.inK(k, v) ? :in : :out
    indual(k, hint) = v -> Chk.inD(k, v, hint)
    for ((k, ud), idx) in zip(kds, m.cone_idxs)
        (sk, zk) = (s[idx], z[idx])
        a = eps_outside((ud ? indual : inprim)(k, zk), sk, zk, e); b2 = eps_outside((ud ? inprim : indual)(k, sk), zk, sk, e)
        (isnan(a) || a > os[1]) && (os = (a, "$(k.t) $(length(idx))")); (isnan(b2) || b2 > oz[1]) && (oz = (b2, "$(k.t) $(length(idx))"))
    end
    val = fill("-", 5)
    if err !== nothing && err > 2
        val = try
            cones = ks === nothing ? HC.Cone{BF}[bigcone(k) for k in m.cones] : HC.Cone{BF}[hypatia(k, ud, BF) for (k, ud) in zip(ks...)]
            (r, st) = (nothing, "")
            for opts in ((;), (; rescale = false), (; tol_feas = big"1e-25", tol_rel_opt = big"1e-22", tol_abs_opt = big"1e-22")) # the first one that ends Optimal
                r = HS.Solver{BF}(; verbose = false, time_limit = 60, tol_feas = big"1e-35", tol_rel_opt = big"1e-30", tol_abs_opt = big"1e-30", opts...)
                HS.load(r, Hypatia.Models.Model{BF}(c, A, b, G, h, cones)); HS.solve(r); st = string(HS.get_status(r))
                st == "Optimal" && break
            end
            (x1, y1, z1, v) = (HS.get_x(r), HS.get_y(r), HS.get_z(r), HS.get_primal_obj(r))
            (low, up) = (d - dot(rx, x1), p + dot(ry, y1) + dot(rz, z1)) # weak duality with the optimal points
            room = gtol + tol * ((1 + nrminf(c)) * sum(abs, x1) + (1 + nrminf(b)) * sum(abs, y1; init = zero(BF)) + (1 + nrminf(h)) * sum(abs, z1))
            [string.(Float64.((v, low, up, room)))...; st]
        catch ex
            ["-", "-", "-", "-", "ERROR " * first(replace(sprint(showerror, ex), "|" => "/", "\n" => " "), 120)]
        end
    end
    # equations of the model as given that the preprocessing kept: dual ones (columns) and primal ones (rows of A)
    kept = "$(length(sol.x_keep_idxs)) of $(sol.orig_model.n), $(length(sol.y_keep_idxs)) of $(sol.orig_model.p)"
    println(CERT_OUT, join((set, replace(string(id), "|" => "/"), ENV["NAME"], iters, err === nothing ? "-" : g3(err), join(g3.(exact), ","), join(g3.(seen), ","), g3(back),
        "$(g3(os[1])),$(os[2])", "$(g3(oz[1])),$(oz[2])", Float64(p), Float64(d), val..., kept, "$(g3(need)),$(g3(needgap)),$nterms"), "|"))
end
