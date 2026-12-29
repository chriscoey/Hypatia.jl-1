# LP, second-order cone and quadratic models as people write them; f = 10^e
const N = 12
line(r) = (t = collect(1:N) / N; (t, 2t .+ 0.3 * randn(r, N)))
fam("lad_level", 0:2:12) do m, T, e, r # least absolute deviations, data far from zero
    (t, y) = line(r); y .+= 10.0^e
    @variables(m, begin b0; b1; u[1:N]; end)
    @constraint(m, [i in 1:N], T(y[i]) - b0 - T(t[i]) * b1 <= u[i]); @constraint(m, [i in 1:N], T(y[i]) - b0 - T(t[i]) * b1 >= -u[i])
    @objective(m, Min, sum(u))
end
fam("linf_level", 0:2:12) do m, T, e, r
    (t, y) = line(r); y .+= 10.0^e
    @variables(m, begin b0; b1; u; end)
    @constraint(m, [u; T.(y) .- b0 .- T.(t) * b1] in MOI.NormInfinityCone(N + 1)); @objective(m, Min, u)
end
fam("lsq_level", 0:1:12) do m, T, e, r
    (t, y) = line(r); y .+= 10.0^e
    @variables(m, begin b0; b1; u; end)
    @constraint(m, [u; T.(y) .- b0 .- T.(t) * b1] in SecondOrderCone()); @objective(m, Min, u)
end
fam("qp_level", 0:1:8) do m, T, e, r
    (t, y) = line(r); y .+= 10.0^e
    @variables(m, begin b0; b1; end)
    @objective(m, Min, sum((T(y[i]) - b0 - T(t[i]) * b1)^2 for i in 1:N))
end
fam("qp_level_resid", 0:1:8) do m, T, e, r # residuals as variables, no constant term
    (t, y) = line(r); y .+= 10.0^e
    @variables(m, begin b0; b1; v[1:N]; end)
    @constraint(m, v .== T.(y) .- b0 .- T.(t) * b1); @objective(m, Min, sum(v .^ 2))
end
fam("lsq_time", 0:1:10) do m, T, e, r # covariate such as a year (1e3) or an epoch time (1e9)
    y = 5 .+ 0.5 * (1:N) .+ 0.3 * randn(r, N); t = 10.0^e .+ (1:N)
    @variables(m, begin b0; b1; u; end)
    @constraint(m, [u; T.(y) .- b0 .- T.(t) * b1] in SecondOrderCone()); @objective(m, Min, u)
end
fam("circle_shift", 0:1:10) do m, T, e, r # smallest enclosing circle
    P = 10.0^e .+ randn(r, N, 2); @variables(m, begin x[1:2]; R; end)
    @constraint(m, [i in 1:N], [R; T.(P[i, :]) .- x] in SecondOrderCone()); @objective(m, Min, R)
end
fam("median_shift", 0:1:10) do m, T, e, r # facility location: sum of distances
    P = 10.0^e .+ randn(r, N, 2); @variables(m, begin x[1:2]; R[1:N]; end)
    @constraint(m, [i in 1:N], [R[i]; T.(P[i, :]) .- x] in SecondOrderCone()); @objective(m, Min, sum(R))
end
fam("cheb_shift", 0:1:10) do m, T, e, r # largest ball in a polygon
    th = range(0, 2pi, length = 8)[1:7]; a = [cos.(th) sin.(th)]; b = a * fill(10.0^e, 2) .+ 1 .+ 0.3 * rand(r, 7)
    @variables(m, begin x[1:2]; R >= 0; end); @constraint(m, T.(a) * x .+ R .<= T.(b)); @objective(m, Max, R)
end
fam("inventory", 0:2:12) do m, T, e, r # stock level 10^e that must be kept, cost of production only
    d = 1 .+ rand(r, N); p = 1 .+ rand(r, N); f = T(10.0^e)
    @variables(m, begin q[1:N] >= 0; I[0:N] >= f; end); fix(I[0], f + 1; force = true)
    @constraint(m, [t in 1:N], I[t] == I[t - 1] + q[t] - T(d[t])); @constraint(m, q .<= 3); @objective(m, Min, sum(T(p[t]) * q[t] for t in 1:N))
end
fam("cash_unused", 0:2:12) do m, T, e, r # a balance of size 10^e without a cost
    d = 1 .+ rand(r, N); p = 1 .+ rand(r, N); f = T(10.0^e)
    @variables(m, begin q[1:N] >= 0; C[0:N] >= 0; end); @constraint(m, C[0] == f)
    @constraint(m, [t in 1:N], C[t] == C[t - 1] - T(p[t]) * q[t]); @constraint(m, [t in 1:N], sum(q[1:t]) >= T(sum(d[1:t]))); @objective(m, Min, sum(T(p[t]) * q[t] for t in 1:N))
end
fam("bigM_fixed", 0:2:12) do m, T, e, r # relaxation of fixed charge costs
    (f, c, cap) = (1 .+ 5rand(r, 6), rand(r, 6), 1 .+ rand(r, 6)); M = T(10.0^e)
    @variables(m, begin x[1:6] >= 0; 0 <= u[1:6] <= 1; end); @constraint(m, sum(x) >= 5); @constraint(m, x .<= M * u); @constraint(m, x .<= T.(cap)); @objective(m, Min, T.(f)' * u + T.(c)' * x)
end
fam("bigM_off", 0:2:20) do m, T, e, r # constraints switched off by a constant M
    A = randn(r, 8, 5); M = T(10.0^e); c = -A' * (rand(r, 8) .+ 0.1)
    @variable(m, x[1:5]); @constraint(m, T.(A) * x .<= 1); @constraint(m, T.(randn(r, 8, 5)) * x .<= 1 + M); @objective(m, Min, T.(c)' * x)
end
for K in ("lp", "soc", "qp")
    fam("bigbound_$K", 0:2:20) do m, T, e, r # bounds +-10^e that mean "no bound"
        A = randn(r, 8, 5); f = T(10.0^e) * 10; b = 1 .+ rand(r, 8); @variable(m, -f <= x[1:5] <= f)
        if K == "lp"; c = -A' * (rand(r, 8) .+ 0.1); @constraint(m, T.(A) * x .<= T.(b)); @objective(m, Min, T.(c)' * x)
        elseif K == "soc"; @variable(m, 0 <= u <= f); @constraint(m, [u; T.(b) - T.(A) * x] in SecondOrderCone()); @objective(m, Min, u)
        else; v = T.(b) - T.(A) * x; @objective(m, Min, v' * v); end
    end
end
for act in (false, true), K in ("lin", "quad")
    fam("penalty_$(K)_$(act ? "active" : "zero")", 0:2:12) do m, T, e, r
        A = rand(r, 4, 6); c = 1 .+ rand(r, 6); w = T(10.0^e)
        @variables(m, begin 0 <= x[1:6] <= 1; v[1:4] >= 0; end); b = A * fill(0.5, 6); act && (b[1] = sum(A[1, :]) + 1)
        @constraint(m, T.(A) * x + v .>= T.(b)); @objective(m, Min, T.(c)' * x + w * (K == "lin" ? sum(v) : v' * v))
    end
end
fam("penalty_eq_quad", 0:1:10) do m, T, e, r # (x - a)^2 + w (sum x - 1)^2
    a = randn(r, 5); w = T(10.0^e); @variable(m, x[1:5]); @objective(m, Min, sum((x .- T.(a)) .^ 2) + w * (sum(x) - 1)^2)
end
fam("nearpar_eq", 0:1:12) do m, T, e, r # x + y = 2, x + (1 + 10^-e) y = 2 + 10^-e
    d = T(2.0^-round(Int, e * log2(10))); @variables(m, begin x >= 0; y >= 0; end)
    @constraint(m, x + y == 2); @constraint(m, x + (1 + d) * y == 2 + d); @objective(m, Min, x + 2y); return 3
end
fam("nearpar_ineq", 0:1:12) do m, T, e, r # min y over a thin cone with vertex (1, 1)
    d = T(2.0^-round(Int, e * log2(10))); @variables(m, begin x; y <= 10; end)
    @constraint(m, x + y <= 2); @constraint(m, x + (1 + d) * y >= 2 + d); @objective(m, Min, y); return 1
end
fam("nearpar_rand", 0:1:12) do m, T, e, r # last row nearly the sum of two others
    A = randn(r, 5, 8); A[5, :] = A[1, :] + A[2, :] + 10.0^-e * randn(r, 8); x0 = rand(r, 8) .+ 0.1; c = rand(r, 8)
    @variable(m, x[1:8] >= 0); @constraint(m, T.(A) * x .== T.(A * x0)); @objective(m, Min, T.(c)' * x)
end
fam("tiny_coef", 0:1:12) do m, T, e, r # min y, y + 10^-e x >= 2, 0 <= x <= 10^e (units)
    f = T(10.0^e); d = T(10.0^-e); @variables(m, begin 0 <= x <= f; y; end); @constraint(m, y + d * x >= 2); @objective(m, Min, y)
end
fam("tiny_coef_cost", 0:1:12) do m, T, e, r # diet model where one variable has the unit 10^-e
    A = rand(r, 4, 6); c = 1 .+ rand(r, 6); A[:, 1] *= 10.0^-e; c[1] *= 10.0^-e
    @variable(m, x[1:6] >= 0); @constraint(m, T.(A) * x .>= 1); @objective(m, Min, T.(c)' * x)
end
fam("redundant", -8:2:8) do m, T, e, r # each constraint repeated with another scale
    A = randn(r, 8, 5); c = -A' * (rand(r, 8) .+ 0.1); f = T(10.0^e); @variable(m, x[1:5])
    @constraint(m, T.(A) * x .<= 1); @constraint(m, f * T.(A) * x .<= f); @constraint(m, T.(A) * x .<= 1); @objective(m, Min, T.(c)' * x)
end
for K in ("size", "shift")
    fam("eq2ineq_$K", 0:1:10) do m, T, e, r # equalities as two inequalities
        A = rand(r, -5:5, 3, 7); x0 = rand(r, 1:9, 7); c = rand(r, 1:9, 7); f = T(10)^e
        @variable(m, x[1:7]); b = K == "size" ? f * (A * x0) : A * x0 .+ f * vec(sum(A, dims = 2))
        lo = K == "size" ? zero(T) : f; @constraint(m, x .>= lo); @constraint(m, A * x .<= b); @constraint(m, A * x .>= b)
        @objective(m, Min, c' * x - (K == "shift" ? 0 : 0))
    end
end
fam("eq2ineq_smallobj", 0:1:10) do m, T, e, r # the same with levels 10^e and an objective of the changes only
    A = rand(r, -5:5, 3, 7); x0 = rand(r, 1:9, 7); c = rand(r, 1:9, 7); f = T(10)^e
    @variables(m, begin x[1:7]; y[1:7] >= 0; end); @constraint(m, x .== y .+ f); b = A * x0 .+ f * vec(sum(A, dims = 2))
    @constraint(m, A * x .<= b); @constraint(m, A * x .>= b); @objective(m, Min, c' * y)
end
fam("margin", 0:2:12) do m, T, e, r # large revenue and cost, small profit
    f = T(10.0^e); k = 1 .+ rand(r, 6); g = rand(r, 6); A = rand(r, 3, 6)
    @variables(m, begin x[1:6] >= 0; rev; cost; end); @constraint(m, rev == sum(T(k[i] + g[i] / 10.0^e) * x[i] for i in 1:6)); @constraint(m, cost == T.(k)' * x)
    @constraint(m, T.(A) * x .<= f); @objective(m, Max, rev - cost)
end
fam("small_margin", 0:2:12) do m, T, e, r
    A = rand(r, 3, 6); g = rand(r, 6) * 10.0^-e; @variable(m, x[1:6] >= 0); @constraint(m, T.(A) * x .<= T(10.0^e)); @objective(m, Max, T.(g)' * x)
end
for K in ("l1", "soc", "qp")
    fam("exactfit_$K", 0:2:10) do m, T, e, r # optimal value zero
        A = rand(r, -5:5, 9, 4); b = T(10)^e * (A * rand(r, 1:9, 4)); @variable(m, x[1:4]); v = A * x - b
        if K == "qp"; @objective(m, Min, v' * v)
        else @variable(m, u); @constraint(m, [u; v] in (K == "l1" ? MOI.NormOneCone(10) : SecondOrderCone())); @objective(m, Min, u); end
        return 0
    end
end
fam("maxviolation_zero", 0:2:12) do m, T, e, r # smallest violation of constraints that can be met
    A = randn(r, 8, 5); b = 10.0^e * (A * randn(r, 5)); @variables(m, begin x[1:5]; v >= 0; end); @constraint(m, T.(A) * x .<= T.(b) .+ v .+ 1); @objective(m, Min, v); return 0
end
fam("offset", 0:2:16) do m, T, e, r
    A = randn(r, 8, 5); c = -A' * (rand(r, 8) .+ 0.1); @variable(m, x[1:5]); @constraint(m, T.(A) * x .<= 1); @objective(m, Min, T.(c)' * x + T(10.0^e))
end
fam("transport", 0:2:12) do m, T, e, r
    C = rand(r, 1:9, 3, 4); f = T(10)^e; @variable(m, x[1:3, 1:4] >= 0); @constraint(m, [i in 1:3], sum(x[i, :]) <= 8f); @constraint(m, [j in 1:4], sum(x[:, j]) >= 5f); @objective(m, Min, sum(C .* x))
end
for K in ("wealth", "riskscale")
    fam("portfolio_$K", 0:2:12) do m, T, e, r
        B = randn(r, 6, 6); Q = B * B' / 6 + 0.1I; mu = rand(r, 6); f = 10.0^e; (W, g) = K == "wealth" ? (f, 1.0) : (1.0, 1 / f)
        @variable(m, x[1:6] >= 0); @constraint(m, sum(x) == T(W)); @constraint(m, T.(mu)' * x >= T(0.5W)); @objective(m, Min, x' * T.(Matrix(Symmetric(Q)) * g) * x)
    end
end
for K in ("C", "x")
    fam("svm_$K", -6:2:8) do m, T, e, r # soft margin, weight C or the features scaled
        X = [randn(r, 10, 2) .+ 1; randn(r, 10, 2) .- 1]; l = [ones(10); -ones(10)]; (C, g) = K == "C" ? (10.0^e, 1.0) : (1.0, 10.0^e)
        @variables(m, begin w[1:2]; b; v[1:20] >= 0; end); @constraint(m, T.(l) .* (T.(g * X) * w .+ b) .>= 1 .- v); @objective(m, Min, sum(w .^ 2) / 2 + T(C) * sum(v))
    end
end
fam("ridge", -10:2:10) do m, T, e, r
    A = randn(r, 10, 4); b = randn(r, 10); @variable(m, x[1:4]); v = T.(A) * x - T.(b); @objective(m, Min, v' * v + T(10.0^e) * (x' * x))
end
fam("lasso", -10:2:10) do m, T, e, r
    A = randn(r, 10, 4); b = randn(r, 10); @variables(m, begin x[1:4]; u; end); v = T.(A) * x - T.(b); @constraint(m, [u; x] in MOI.NormOneCone(5)); @objective(m, Min, v' * v + T(10.0^e) * u)
end
fam("quadcon", -8:1:8) do m, T, e, r # x'x <= 10^e
    c = randn(r, 5); @variable(m, x[1:5]); Main.quadle!(m, T, x, T(10.0^e)); @objective(m, Min, T.(c)' * x)
end
