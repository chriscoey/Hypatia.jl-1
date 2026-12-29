# exponential, power and semidefinite models; f = 10^e
tri(M) = [M[i, j] for j in axes(M, 2) for i in 1:j]
sym(r, k) = (B = randn(r, k, k); Matrix(Symmetric(B + B') / 2))
for K in ("overlap", "sep"), V in ("x", "reg")
    fam("logreg_$(K)_$V", (V == "x" ? (-4:2:8) : (-12:2:4))) do m, T, e, r # features scaled by 10^e, or ridge weight 10^e
        X = [randn(r, 8, 2) .+ (K == "sep" ? 4 : 1); randn(r, 8, 2) .- (K == "sep" ? 4 : 1)]; l = [ones(8); -ones(8)]; g = V == "x" ? 10.0^e : 1.0
        @variables(m, begin w[1:2]; t[1:16]; z[1:16, 1:2]; end)
        for i in 1:16; a = -T(l[i]) * (T.(g * X[i, :])' * w); @constraint(m, [a - t[i], 1, z[i, 1]] in MOI.ExponentialCone()); @constraint(m, [-t[i], 1, z[i, 2]] in MOI.ExponentialCone()); @constraint(m, sum(z[i, :]) <= 1); end
        @objective(m, Min, V == "x" ? sum(t) : sum(t) + T(10.0^e) * (w' * w))
    end
end
fam("maxent", 0:1:8) do m, T, e, r # values of the random variable of size 10^e
    a = (1:8) .* 10.0^e; @variables(m, begin p[1:8] >= 0; t[1:8]; end); @constraint(m, [i in 1:8], [t[i], p[i], 1] in MOI.ExponentialCone()); @constraint(m, sum(p) == 1); @constraint(m, T.(a)' * p == T(3.2 * 10.0^e)); @objective(m, Max, sum(t))
end
fam("kl_counts", -6:2:10) do m, T, e, r # relative entropy of totals 10^e
    q = (rand(r, 6) .+ 0.1) * 10.0^e; A = rand(r, 2, 6); b = A * (q .* (0.5 .+ rand(r, 6))); @variables(m, begin x[1:6] >= 0; u; end)
    @constraint(m, [u; T.(q); x] in MOI.RelativeEntropyCone(13)); @constraint(m, T.(A) * x .== T.(b)); @objective(m, Min, u)
end
fam("gp", -8:2:10) do m, T, e, r # box: min 1/(xyz), area limits 10^e, in logarithms
    @variables(m, begin y[1:3]; z[1:3]; end); a = [1 1 0; 1 0 1; 0 1 1]; @constraint(m, [i in 1:3], [a[i, :]' * y - T(log(10.0^e)), 1, z[i]] in MOI.ExponentialCone()); @constraint(m, sum(z) <= 1); @objective(m, Min, -sum(y))
end
fam("gp_cost", -8:2:10) do m, T, e, r # min sum of c_i exp(a_i'y) with c = 10^e
    @variables(m, begin y[1:2]; z[1:3]; end); a = [1 1; -1 0; 0 -1]; @constraint(m, [i in 1:3], [a[i, :]' * y, 1, z[i]] in MOI.ExponentialCone()); @objective(m, Min, T(10.0^e) * sum(z))
end
for K in ("budget", "price")
    fam("logutility_$K", -8:2:12) do m, T, e, r
        w = rand(r, 5) .+ 0.1; p = (rand(r, 5) .+ 0.1) * (K == "price" ? 10.0^e : 1); B = K == "budget" ? 10.0^e : 1.0
        @variables(m, begin x[1:5] >= 0; t[1:5]; end); @constraint(m, T.(p)' * x <= T(B)); @constraint(m, [i in 1:5], [t[i], 1, x[i]] in MOI.ExponentialCone()); @objective(m, Max, T.(w)' * t)
    end
end
fam("waterfill", -8:2:8) do m, T, e, r # power budget 10^e
    n = rand(r, 5) .+ 0.1; @variables(m, begin x[1:5] >= 0; t[1:5]; end); @constraint(m, sum(x) <= T(10.0^e)); @constraint(m, [i in 1:5], [t[i], 1, 1 + x[i] / T(n[i])] in MOI.ExponentialCone()); @objective(m, Max, sum(t))
end
fam("poisson", 0:2:8) do m, T, e, r # regression with counts of size 10^e
    x = (1:8) / 8; k = round.(10.0^e * (1 .+ x) .* (1 .+ 0.2randn(r, 8))); @variables(m, begin a; b; z[1:8]; end); @constraint(m, [i in 1:8], [a + T(x[i]) * b, 1, z[i]] in MOI.ExponentialCone()); @objective(m, Min, sum(z) - sum(T(k[i]) * (a + T(x[i]) * b) for i in 1:8))
end
fam("exp_time", 0:1:6) do m, T, e, r # logistic model with an offset covariate (year)
    x = 10.0^e .+ (1:8); l = [-1, -1, 1, -1, 1, -1, 1, 1]; @variables(m, begin a; b; t[1:8]; z[1:8, 1:2]; end)
    for i in 1:8; @constraint(m, [-l[i] * (a + T(x[i]) * b) - t[i], 1, z[i, 1]] in MOI.ExponentialCone()); @constraint(m, [-t[i], 1, z[i, 2]] in MOI.ExponentialCone()); @constraint(m, sum(z[i, :]) <= 1); end
    @objective(m, Min, sum(t))
end
for (K, a) in (("p3", 3), ("p1.5", 1.5))
    fam("pnorm_$(K)_level", 0:1:10) do m, T, e, r
        y = 10.0^e .+ 2 * (1:9) / 9 + 0.3randn(r, 9); @variables(m, begin b0; b1; u; v[1:9]; end); @constraint(m, [i in 1:9], [v[i], u, T(y[i]) - b0 - T(i / 9) * b1] in MOI.PowerCone(1 / T(a))); @constraint(m, sum(v) == u); @objective(m, Min, u)
    end
end
for K in ("size", "geomean")
    fam("cobbdouglas_$K", -8:2:12) do m, T, e, r
        p = rand(r, 3) .+ 0.1; @variables(m, begin x[1:3] >= 0; u; w; end); @constraint(m, T.(p)' * x <= T(10.0^e))
        if K == "size"; @constraint(m, [x[1], x[2], w] in MOI.PowerCone(T(0.4))); @constraint(m, [w, x[3], u] in MOI.PowerCone(T(0.7))); else @constraint(m, [u; x] in MOI.GeometricMeanCone(4)); end
        @objective(m, Max, u)
    end
end
fam("maxcut", -8:2:10) do m, T, e, r
    W = abs.(sym(r, 5)) * 10.0^e; W -= Diagonal(W); L = Diagonal(vec(sum(W, dims = 2))) - W; @variable(m, X[1:5, 1:5], PSD); @constraint(m, [i in 1:5], X[i, i] == 1); @objective(m, Max, dot(T.(L / 4), X))
end
fam("mineig_shift", 0:1:10) do m, T, e, r # smallest eigenvalue of a matrix near 10^e I
    M = sym(r, 4) + 10.0^e * I; @variable(m, t); @constraint(m, Symmetric(T.(M) - t * Matrix{T}(I, 4, 4)) in PSDCone()); @objective(m, Max, t)
end
fam("maxeig_cancel", 0:1:10) do m, T, e, r # sum of the two extreme eigenvalues, 10^e cancels
    M = sym(r, 4) + 10.0^e * I; J = Matrix{T}(I, 4, 4); @variables(m, begin t; u; end); @constraint(m, Symmetric(T.(M) - t * J) in PSDCone()); @constraint(m, Symmetric(u * J - T.(M)) in PSDCone()); @objective(m, Min, u - t)
end
fam("nearcorr", -8:2:8) do m, T, e, r
    C = sym(r, 4) * 10.0^e; @variables(m, begin X[1:4, 1:4], PSD; u; end); @constraint(m, [i in 1:4], X[i, i] == 1); @constraint(m, [u; vec(X - T.(C))] in SecondOrderCone()); @objective(m, Min, u)
end
fam("nearpsd_level", 0:1:9) do m, T, e, r # nearest semidefinite matrix, entries 10^e, distance about 1
    v = randn(r, 4); C = 10.0^e * v * v' + sym(r, 4); @variables(m, begin X[1:4, 1:4], PSD; u; end); @constraint(m, [u; vec(X - T.(C))] in SecondOrderCone()); @objective(m, Min, u)
end
fam("mintrace", -8:2:10) do m, T, e, r # low-rank completion with entries 10^e
    v = randn(r, 5); C = 10.0^e * v * v'; @variable(m, X[1:5, 1:5], PSD); @constraint(m, [i in 1:5, j in i:5; (i + j) % 3 > 0], X[i, j] == T(C[i, j])); @objective(m, Min, tr(X))
end
fam("lyapunov", 0:1:8) do m, T, e, r # stability margin 10^-e, solution of size 10^e
    A = [0.0 1 0; -1 0 1; 0 0 0] - 10.0^-e * I; @variable(m, P[1:3, 1:3], PSD); A = T.(A); @constraint(m, Symmetric(-(A' * P + P * A) - Matrix{T}(I, 3, 3)) in PSDCone()); @objective(m, Min, tr(P))
end
fam("theta_c5", -6:3:9) do m, T, e, r
    f = T(10.0^e); @variable(m, X[1:5, 1:5], PSD); @constraint(m, tr(X) == 1); @constraint(m, [i in 1:5], X[i, mod1(i + 1, 5)] == 0); @objective(m, Max, f * sum(X))
end
fam("sos_shift", 0:1:7) do m, T, e, r # min of (x - f)^2 + 1 by sums of squares
    f = T(10.0^e); @variables(m, begin g; end); @constraint(m, Symmetric([f^2 + 1 - g -f; -f 1]) in PSDCone()); @objective(m, Max, g); return 1
end
fam("sos_quartic", 0:1:4) do m, T, e, r # x^4 - 2 f x^2 + x + f^2
    f = T(10.0^e); @variables(m, begin g; a; end); @constraint(m, Symmetric([f^2-g T(0.5) a; T(0.5) -2f-2a 0; a 0 1]) in PSDCone()); @objective(m, Max, g)
end
fam("logdet_cov", -6:2:8) do m, T, e, r # likelihood of a covariance of size 10^e
    B = randn(r, 3, 6); Q = Matrix(Symmetric(B * B' / 6)) * 10.0^e; @variables(m, begin X[1:3, 1:3], Symmetric; t; end); @constraint(m, [t; 1; [X[i, j] for j in 1:3 for i in 1:j]] in MOI.LogDetConeTriangle(3)); @objective(m, Min, dot(T.(Q), X) - t)
end
for K in ("lp", "soc", "psd", "exp", "pow")
    fam("feas_$K", -8:2:12) do m, T, e, r # no objective, data of size 10^e
        f = 10.0^e; @variable(m, x[1:5]); A = randn(r, 9, 5); g = A * randn(r, 5) * f
        if K == "lp"; @constraint(m, T.(A) * x .<= T.(g .+ f * rand(r, 9)))
        elseif K == "soc"; @constraint(m, [T(f * 0.5) + T(g[1]) - T.(A[1, :])' * x; T.(g[2:9]) - T.(A[2:9, :]) * x] in SecondOrderCone())
        elseif K == "psd"; @variable(m, X[1:4, 1:4], PSD); B = randn(r, 4, 4); C = B * B' * f; @constraint(m, [i in 1:4], X[i, i] == T(C[i, i])); @constraint(m, X[1, 2] == T(C[1, 2])); @constraint(m, X[3, 4] == T(C[3, 4]))
        elseif K == "exp"; @constraint(m, [i in 1:3], [x[i], T(f), x[4]] in MOI.ExponentialCone()); @constraint(m, sum(x[1:3]) == T(2f)); @constraint(m, x[5] == x[4])
        else @constraint(m, [i in 1:3], [x[i], x[4], T(f)] in MOI.PowerCone(T(0.3))); @constraint(m, x[5] == x[4]); @constraint(m, sum(x[1:3]) <= T(9f)); end
        return 0
    end
end
