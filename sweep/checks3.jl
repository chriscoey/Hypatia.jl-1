# checks of the dual form: cones in both orientations, dual of the dual, pivot magnitudes,
# modifications against fresh solves, and maximization and certificates through MOI
import Hypatia, Random; using LinearAlgebra, SparseArrays, Printf; import MathOptInterface as MOI
const S = Hypatia.Solvers; const C = Hypatia.Cones; const T = Float64; const M = Hypatia.Models.Model{T}; const PU = Hypatia.PolyUtils
println(pathof(Hypatia)); part = isempty(ARGS) ? "all" : ARGS[1]
bad = Ref(0); check(ok, msg) = (ok || (bad[] += 1); (!ok || get(ENV, "V", "") == "1") && println(ok ? "ok   " : "BAD  ", msg))
function sol(m, dual; opts...); s = S.Solver{T}(; verbose = false, use_dual_form = dual, opts...); S.load(s, m); S.solve(s); s; end
rel(a, b) = abs(a - b) / (1 + abs(b))
show_(s) = @sprintf("%-16s it %2d obj %.8e", s.status, s.num_iters, s.primal_obj)
# a model with a strictly feasible primal and dual, half of the variables pivots, and free variables
function random_model(cones; p = 1, free = 1, seed = 1)
    Random.seed!(seed); q = sum(C.dimension, cones); k = max(1, q ÷ 2); n = k + free
    (z, s) = S.initialize_cone_point(M(zeros(1), zeros(0, 1), T[], zeros(q, 1), zeros(q), cones))
    P = sort!(Random.randperm(q)[1:k]); G = zeros(q, n); d = -rand(k) .- 0.5
    for i in setdiff(1:q, P); G[i, :] = round.(randn(n), digits = 2); end
    for (j, i) in enumerate(P); G[i, j] = d[j]; end
    x = randn(n); x[1:k] = -s[P] ./ d; h = G * x + s; h[P] .= 0
    A = randn(p, n); y = randn(p)
    return M(-A' * y - G' * z, A, A * x, G, h, cones; obj_offset = 3.0)
end
basis(U, k) = [qr(randn(U, k)).Q[:, 1:k] |> Matrix]
function cone_list(dual)
    R = Float64; Z = ComplexF64; kw = (; use_dual = dual); Random.seed!(3)
    ps(n, d) = PU.interpolate(PU.BoxDomain{T}(-ones(n), ones(n)), d); (U, _, Ps) = ps(1, 2)
    (rows, cols) = ([1, 2, 2, 3, 4, 4], [1, 1, 2, 3, 3, 4]); As = [Matrix(1.0I, 3, 3), [0 1.0 0; 1 0 0; 0 0 1], [1.0 0 0; 0 -1 0; 0 0 0]]
    B(::Type{X}, d) where {X} = X
    l = Any[C.DoublyNonnegativeTri{T}(6; kw...), C.EpiNormInf{T, R}(4; kw...), C.EpiNormInf{T, Z}(5; kw...), C.EpiNormSpectralTri{T, R}(7; kw...), C.EpiNormSpectralTri{T, Z}(5; kw...),
        C.EpiNormSpectral{T, R}(2, 3; kw...), C.EpiNormSpectral{T, Z}(2, 2; kw...), C.MatrixEpiPerSquare{T, R}(2, 2; kw...), C.MatrixEpiPerSquare{T, Z}(2, 2; kw...),
        C.GeneralizedPower{T}([0.2, 0.5, 0.3], 2; kw...), C.HypoPowerMean{T}([0.3, 0.7]; kw...), C.HypoGeoMean{T}(4; kw...), C.HypoRootdetTri{T, R}(4; kw...), C.HypoRootdetTri{T, Z}(5; kw...),
        C.HypoPerLog{T}(4; kw...), C.HypoPerLogdetTri{T, R}(5; kw...), C.HypoPerLogdetTri{T, Z}(6; kw...), C.EpiRelEntropy{T}(5; kw...), C.EpiTrRelEntropyTri{T, R}(7; kw...), C.EpiTrRelEntropyTri{T, Z}(9; kw...),
        C.PosSemidefTriSparse{C.PSDSparseDense, T, R}(4, rows, cols; kw...), C.PosSemidefTriSparse{C.PSDSparseCholmod, T, R}(4, rows, cols; kw...), C.PosSemidefTriSparse{C.PSDSparseCholmod, T, Z}(4, rows, cols; kw...),
        C.LinMatrixIneq{T, R}(As; kw...), C.LinMatrixIneq{T, R}(sparse.(As); kw...),
        C.WSOSInterpNonnegative{T, R}(U, Ps; kw...), C.WSOSInterpPosSemidefTri{T}(2, U, Ps; kw...), C.WSOSInterpEpiNormOne{T}(2, U, Ps; kw...), C.WSOSInterpEpiNormEucl{T}(2, U, Ps; kw...)]
    for h in (C.NegLogSSF(), C.NegEntropySSF(), C.NegSqrtSSF(), C.NegPower01SSF(0.3), C.Power12SSF(1.5)), Q in (C.VectorCSqr{T}, C.MatrixCSqr{T, R}, C.MatrixCSqr{T, Z}); push!(l, C.EpiPerSepSpectral{Q, T}(h, 2; kw...)); end
    dual || append!(l, [C.Nonnegative{T}(4), C.EpiNormEucl{T}(4), C.EpiPerSquare{T}(5), C.PosSemidefTri{T, R}(6), C.PosSemidefTri{T, Z}(4)])
    return l
end
if part in ("all", "cones")
    seen = Set{Any}(); worst = 0.0
    for dual in (false, true), cone in cone_list(dual)
        name = "$(typeof(cone)) use_dual=$dual"; push!(seen, typeof(cone).name.name)
        m = random_model(C.Cone{T}[cone, C.Nonnegative{T}(2)]); a = sol(m, false); b = sol(m, true); w = rel(b.primal_obj, a.primal_obj); global worst = max(worst, w)
        dd = C.dual_cone(C.dual_cone(cone)); check(typeof(dd) == typeof(cone) && C.use_dual_barrier(dd) == C.use_dual_barrier(cone) && dd !== cone, "dual of dual cone $name")
        m2 = S.DualForm(m).model; d = sol(m2, true); d1 = sol(m2, false)
        check(a.status == b.status && w < 1e-6, "$name: $(show_(a)) | $(show_(b))")
        check(d.status == d1.status && rel(d.primal_obj, d1.primal_obj) < 1e-6 && rel(-d.primal_obj, a.primal_obj) < 1e-6, "dual of the dual $name: $(show_(d1)) | $(show_(d))")
    end
    allc = [string(nameof(t)) for t in (C.Nonnegative, C.PosSemidefTri)]; println("cones: $(length(seen)) types, largest relative objective difference $worst")
    println("cone types without a check: ", setdiff([n for n in names(C, all = true) if (x = getfield(C, n); x isa Type && x <: C.Cone && !isabstracttype(x) && x !== C.Cone)], seen))
    # a sparse PSD cone after a solve has CHOLMOD data; the cone is shared by the models
    cone = C.PosSemidefTriSparse{C.PSDSparseCholmod, T, Float64}(3, [1, 2, 2, 3], [1, 1, 2, 3]); m = random_model(C.Cone{T}[cone]); a = sol(m, false); b = sol(m, true); c = sol(m, false)
    check(a.primal_obj == c.primal_obj && rel(a.primal_obj, b.primal_obj) < 1e-6, "a cone reused in both forms"); GC.gc()
end
if part in ("all", "pivots")
    for ss in (S.QRCholDenseSystemSolver{T}, S.SymIndefDenseSystemSolver{T}), e in -24:3:24, mode in ("one", "spread", "with row")
        n = 4; d = mode == "one" ? [10.0^e, 1, 1, 1] : [10.0^(e * t) for t in range(0, 1, length = n)]
        # min sum(x) s.t. x_1 + 2 x_2 + 3 x_3 + 4 x_4 = 4, x >= 0: optimum 1
        (G, h) = (Matrix(-Diagonal(d)), zeros(n)); if mode == "with row"; G = vcat(G, ones(1, n)); h = vcat(h, 100.0); end
        cones = C.Cone{T}[C.Nonnegative{T}(size(G, 1))]; m = M(ones(n), [1.0 2 3 4], [4.0], G, h, cones)
        a = sol(m, false; syssolver = ss()); b = sol(m, true; syssolver = ss()); k = length(S.DualForm(m).u)
        opt(s) = string(s.status) in ("Optimal", "NearOptimal") ; tol(s) = s.status == S.Optimal ? 1e-6 : 1e-3
        wrong(s) = (opt(s) && rel(s.primal_obj, 1.0) > tol(s)) || occursin("Infeas", string(s.status)) || occursin("Incons", string(s.status))
        check(!wrong(b), "pivot 1e$e $mode $(nameof(ss)): $(show_(a)) | $(show_(b)) pivots $k")
        a.status == b.status || println("DIFF pivot 1e$e $mode $(nameof(ss)): $(show_(a)) | $(show_(b)) pivots $k")
    end
    for ss in (S.QRCholDenseSystemSolver{T}, S.SymIndefDenseSystemSolver{T}), g in (1e-18, 1e-9, 1e-3, 1.0, 1e3, 1e9, 1e18), H in (0.0, 1.0, 1e6, 1e12)
        m = M([1.0], [1.0;;], [1.0], [-g;;], [H], C.Cone{T}[C.Nonnegative{T}(1)]); a = sol(m, false; syssolver = ss()); b = sol(m, true; syssolver = ss())
        good = !(b.status in (S.Optimal, S.NearOptimal)) || rel(b.primal_obj, 1.0) < (b.status == S.Optimal ? 1e-6 : 1e-2)
        check(good && !occursin("Infeas", string(b.status)) && !occursin("Incons", string(b.status)), "x = 1, $g x >= -$H $(nameof(ss)): $(show_(a)) | $(show_(b))")
        a.status == b.status || println("DIFF x = 1, $g x >= -$H $(nameof(ss)): $(show_(a)) | $(show_(b))")
    end
end
if part in ("all", "modify")
    for ss in (S.QRCholDenseSystemSolver{T}, S.SymIndefDenseSystemSolver{T}, S.NaiveDenseSystemSolver{T}), seed in 1:4, before in (true, false)
        mk() = random_model(C.Cone{T}[C.EpiNormEucl{T}(4), C.Nonnegative{T}(4), C.HypoPerLog{T}(3)]; p = 2, seed)
        m = mk(); s = S.Solver{T}(; verbose = false, use_dual_form = true, syssolver = ss()); S.load(s, m); before || S.solve(s)
        P = S.DualForm(mk()).P; p1 = first(filter(>(4), P)); R1 = first(setdiff(5:8, P)); h0 = 0.0; steps = Any[]
        for (what, f) in (("c", () -> S.modify_c(s, m.c + 0.01 * randn(m.n) .* 0 .+ 0.01 * (m.A' * ones(2)))), ("c indexed", () -> S.modify_c(s, [1], [m.c[1] + 0.01])), ("b", () -> S.modify_b(s, 1.01 * m.b)), ("b indexed", () -> S.modify_b(s, [2], [m.b[2] + 0.01])),
                ("h", () -> S.modify_h(s, [R1], [m.h[R1] + 0.1])), ("offset", () -> S.modify_obj_offset(s, -7.0)), ("pivot h to 0.1", () -> S.modify_h(s, [p1], [0.1])), ("pivot h to 0", () -> S.modify_h(s, [p1], [0.0])), ("all", () -> (S.modify_c(s, 1.1 * m.c); S.modify_b(s, 1.1 * m.b); S.modify_h(s, 1.1 * m.h); S.modify_obj_offset(s, 2.0))))
            f(); reused = s.reuse_setup; S.solve(s); fresh = sol(copy(m), true; syssolver = ss()); prim = sol(copy(m), false; syssolver = ss())
            ok = s.status == fresh.status == prim.status && rel(s.primal_obj, fresh.primal_obj) < 1e-6 && rel(s.primal_obj, prim.primal_obj) < 1e-6
            check(ok, "modify $what $(nameof(ss)) seed $seed before=$before: $(show_(s)) | fresh $(show_(fresh)) | primal $(show_(prim))")
        end
    end
end
if part in ("all", "moi")
    F = MOI.ScalarAffineFunction{T}
    for sense in (MOI.MAX_SENSE, MOI.MIN_SENSE), dual in (true, false), case in ("optimal", "infeasible", "unbounded")
        sg = sense == MOI.MAX_SENSE ? 1.0 : -1.0; opt = MOI.instantiate(MOI.OptimizerWithAttributes(Hypatia.Optimizer, MOI.Silent() => true, MOI.RawOptimizerAttribute("use_dual_form") => dual), with_bridge_type = T, with_cache_type = T)
        x = MOI.add_variables(opt, 2); MOI.add_constraint.(opt, x, MOI.GreaterThan(0.0))
        c1 = case == "unbounded" ? nothing : MOI.add_constraint(opt, 1.0 * x[1] + 1.0 * x[2], MOI.EqualTo(case == "infeasible" ? -1.0 : 2.0))
        MOI.set(opt, MOI.ObjectiveSense(), sense); MOI.set(opt, MOI.ObjectiveFunction{F}(), sg * (3.0 * x[1] + 1.0 * x[2]) + 5.0); MOI.optimize!(opt)
        st = MOI.get(opt, MOI.TerminationStatus()); want = Dict("optimal" => MOI.OPTIMAL, "infeasible" => MOI.INFEASIBLE, "unbounded" => MOI.DUAL_INFEASIBLE)[case]; ok = st == want; info = "$st"
        if case == "optimal"
            (v, dv, y) = (MOI.get(opt, MOI.ObjectiveValue()), MOI.get(opt, MOI.DualObjectiveValue()), MOI.get(opt, MOI.ConstraintDual(), c1)); w = sg * 6 + 5; ok &= rel(v, w) < 1e-6 && rel(dv, w) < 1e-6 && rel(y, -3.0) < 1e-5; info *= " obj $v dual obj $dv y $y"
            MOI.modify(opt, MOI.ObjectiveFunction{F}(), MOI.ScalarConstantChange(-1.0)); MOI.optimize!(opt); v = MOI.get(opt, MOI.ObjectiveValue()); ok &= rel(v, sg * 6 - 1) < 1e-6; info *= " new constant $v"
        elseif case == "infeasible"; y = MOI.get(opt, MOI.ConstraintDual(), c1); ok &= MOI.get(opt, MOI.DualStatus()) == MOI.INFEASIBILITY_CERTIFICATE && y < 0; info *= " y $y"
        else; r = MOI.get(opt, MOI.VariablePrimal(), x); ok &= MOI.get(opt, MOI.PrimalStatus()) == MOI.INFEASIBILITY_CERTIFICATE && all(>=(-1e-6), r) && 3 * r[1] + r[2] > 0; info *= " ray $r"
        end
        check(ok, "MOI $sense $case dual=$dual: $info")
    end
end
println("finished, bad checks: ", bad[])
