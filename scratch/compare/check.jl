# recompute the certificate or solution of a finished solve in BigFloat with 512 bits, outside the solver. One line for each solve:
#   key | status iterations | tau kappa | the final point in the units of the solver | the returned result in the units of the loaded model | is z in the dual cone, is s in the cone (point, result)
# where a point is given by |A'y + G'z|, -b'y - h'z, |y|, |z|, |A x; G x + s|, c'x, |x|, |s| (largest entries; without b, h and c in the residuals)
const BF = BigFloat
bigcone(c::C.Nonnegative) = C.Nonnegative{BF}(C.dimension(c)); bigcone(c::C.EpiNormEucl) = C.EpiNormEucl{BF}(C.dimension(c))
bigcone(c::C.EpiPerSquare) = C.EpiPerSquare{BF}(C.dimension(c)); bigcone(c::C.PosSemidefTri{T, T}) where {T} = C.PosSemidefTri{BF, BF}(C.dimension(c))
bigcone(c::C.HypoPerLog) = C.HypoPerLog{BF}(C.dimension(c)); bigcone(c::C.GeneralizedPower) = C.GeneralizedPower{BF}(BF.(c.α), c.n)
bigcone(c::C.EpiNormSpectral{T, T}) where {T} = C.EpiNormSpectral{BF, BF}(c.d1, c.d2)
bigcone(c) = nothing
function inside(cones, idxs, v, dual)
    for (c, i) in zip(cones, idxs)
        b = bigcone(c); isnothing(b) && return "?"
        w = v[i]; all(iszero, w) && continue # allowed for certificates of inconsistent equalities
        C.setup_data!(b); init = zeros(BF, length(i)); C.set_initial_point!(init, b); C.load_point(b, dual ? init : w); C.is_feas(b) || return "no"
        dual && (C.load_dual_point(b, w); C.is_dual_feas(b) || return "no")
    end
    return "yes"
end
nrm(v) = isempty(v) ? BF(0) : maximum(abs, v)
mat(M, m, n) = M isa LinearAlgebra.UniformScaling ? Matrix{BF}(BF(M.λ) * I, m, n) : M isa AbstractMatrix ? BF.(Matrix(M)) : BF.(M * Matrix{Float64}(I, n, n))
function values_of(c, A, b, G, h, x, y, z, s)
    (n, p, q) = (length(c), length(b), length(h)); (A, G) = (mat(A, p, n), mat(G, q, n)); (c, b, h, x, y, z, s) = map(v -> BF.(v), (c, b, h, x, y, z, s))
    v = (nrm(A' * y + G' * z), -dot(b, y) - dot(h, z), nrm(y), nrm(z), max(nrm(A * x), nrm(G * x + s)), dot(c, x), nrm(x), nrm(s))
    return join((string(Float64(u)) for u in v), ' ')
end
function check(io, key, s, out, model)
    line = try
        setprecision(BF, 512) do
            (m, idxs) = (s.model, model.cone_idxs); P = isdefined(s, :point) ? s.point : nothing; r = s.result; ok = s.has_result
            (a, tk, ca) = isnothing(P) ? ("none", "none", "none") : (values_of(m.c, m.A, m.b, m.G, m.h, P.x, P.y, P.z, P.s), "$(Float64(P.tau[])) $(Float64(P.kap[]))", inside(model.cones, idxs, BF.(P.z), true) * " " * inside(model.cones, idxs, BF.(P.s), false))
            (b, cb) = ok ? (values_of(model.c, model.A, model.b, model.G, model.h, r.x, r.y, r.z, r.s), inside(model.cones, idxs, BF.(r.z), true) * " " * inside(model.cones, idxs, BF.(r.s), false)) : ("none", "none")
            "$tk | $a | $b | $ca $cb"
        end
    catch err
        "check failed $(typeof(err))"
    end
    if isdefined(S, :CHECKS) # attempts, failed attempts and seconds of the test of the recovered result
        line *= " | " * join(S.CHECKS, ' '); S.CHECKS .= 0
    end
    println(io, "$key | $out | $line")
end
