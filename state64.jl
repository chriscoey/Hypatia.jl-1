# tiny models solved in many setups, with the bits of every result: state.jl <output>
import Hypatia, Random; using LinearAlgebra, SparseArrays; const S = Hypatia.Solvers; const C = Hypatia.Cones
println(pathof(Hypatia)); out = open(ARGS[1], "w"); num = Ref(0)
rec(name, s) = (num[] += 1; println(out, rpad(name, 90), rpad(s.status, 20), " it ", s.num_iters, " obj ", Float64(s.primal_obj), " ", Float64(s.dual_obj), " bits ", string(hash((S.get_x(s) .+ 0, S.get_y(s) .+ 0, S.get_z(s) .+ 0, S.get_s(s) .+ 0)), base = 16)))
function models(T)
    Random.seed!(1); A = T.(rand(-3:3, 2, 5)); x0 = T[1, 2, 1, 3, 1]; b = A * x0; G = Matrix{T}(-I, 5, 5); G[1, :] .= T[-1, 1, 0, -2, 1]; h = zeros(T, 5); h[1] = 6
    c = A' * T[1, -1] + T[1, 2, 3, 1, 2]; m(; c = c, A = A, b = b, G = G, h = h) = (c, A, b, G, h)
    A3 = vcat(A, A[1:1, :] + A[2:2, :]); b3 = vcat(b, b[1] + b[2]); drop = hcat(G[:, 1:4], G[:, 4]); Ad = hcat(A[:, 1:4], A[:, 4]); cd = vcat(c[1:4], c[4])
    return ("optimal" => m(), "sparse" => m(A = sparse(A), G = sparse(G)), "G = -I" => m(G = -I, h = zeros(T, 5)), "dependent" => m(A = A3, b = b3), "inconsistent" => m(A = A3, b = b3 .+ T[0, 0, 1]),
        "dropped column" => m(c = cd, A = Ad, b = Ad * x0, G = drop), "dual inconsistent" => m(c = cd + T[0, 0, 0, 0, 1], A = Ad, b = Ad * x0, G = drop), "infeasible" => m(A = T[1 1 1 1 1; 1 0 0 0 0], b = T[-1, 1], G = -I, h = zeros(T, 5)),
        "unbounded" => m(c = -ones(T, 5), A = T[1 -1 0 0 0; 0 0 1 -1 0], b = zeros(T, 2), G = -I, h = zeros(T, 5)), "A = I" => m(A = I, b = x0, G = -I, h = zeros(T, 5)), "singular G" => m(A = sparse(T[0 0 0 0 1; 1 1 0 0 0]), b = T[0, 3], c = T[1, 2, 3, 1, 0], G = Diagonal(T[-1, -1, -1, -1, 0]), h = zeros(T, 5)), "no equalities" => m(A = zeros(T, 0, 5), b = T[], c = T[1, 2, 3, 1, 2], G = -I, h = zeros(T, 5)), "zero rows" => m(A = zeros(T, 2, 5), b = zeros(T, 2), c = T[1, 2, 3, 1, 2], G = -I, h = zeros(T, 5)))
end
for T in (Float64,), (name, (c, A, b, G, h)) in models(T), ss in (T == Float64 ? (S.QRCholDenseSystemSolver, S.SymIndefDenseSystemSolver, S.SymIndefSparseSystemSolver, S.NaiveDenseSystemSolver) : (S.QRCholDenseSystemSolver, S.SymIndefDenseSystemSolver)), reduce in (true, false), pre in (true, false), rescale in (true, false)
    (!pre && (reduce || ss == S.QRCholDenseSystemSolver)) && continue; T == BigFloat && !rescale && continue
    s = S.Solver{T}(; verbose = false, reduce, rescale, preprocess = pre, syssolver = ss{T}(), (T == BigFloat ? (; tol_rel_opt = T(1e-15), tol_feas = T(1e-15), tol_abs_opt = T(1e-20), tol_infeas = T(1e-20)) : (;))...)
    key = "$T $name $(nameof(ss)) reduce=$reduce pre=$pre rescale=$rescale"
    try
        S.load(s, Hypatia.Models.Model{T}(copy(c), A, copy(b), G, copy(h), C.Cone{T}[C.Nonnegative{T}(2), C.EpiNormEucl{T}(3)])); S.solve(s); rec(key, s)
        S.modify_c(s, 2 * c); S.solve(s); rec(key * " c", s); S.modify_b(s, 3 * b); S.modify_h(s, 3 * h); S.solve(s); rec(key * " bh", s)
    catch e; println(out, rpad(key, 90), "threw ", typeof(e)); end
end
println("solves ", num[]); close(out)
