# second round: the families that differ, on the range where people use them, more seeds
# quadratic objectives written with @objective, whose bridge puts the constant term into a constraint
for NN in (12, 60, 200)
    fam("qpfit_N$NN", [0, 1, 1.5, 2, 2.5, 3, 4]; seeds = 1:6) do m, T, e, r # least squares line, data near 10^e
        t = collect(1:NN) / NN; y = 10.0^e .+ 2t .+ 0.3randn(r, NN); @variables(m, begin b0; b1; end)
        @objective(m, Min, sum((T(y[i]) - b0 - T(t[i]) * b1)^2 for i in 1:NN))
    end
end
fam("qpfit_rel", [0, 1, 2, 3, 4]; seeds = 1:6) do m, T, e, r # noise 1% of the data
    t = collect(1:20) / 20; y = 10.0^e * (1 .+ 0.5t .+ 0.01randn(r, 20)); @variables(m, begin b0; b1; end); @objective(m, Min, sum((T(y[i]) - b0 - T(t[i]) * b1)^2 for i in 1:20))
end
fam("project", [0, 1, 1.5, 2, 2.5, 3, 4]; seeds = 1:6) do m, T, e, r # nearest point with a changed sum, x near 10^e
    a = 10.0^e .+ randn(r, 8); @variable(m, x[1:8] >= 0); @constraint(m, sum(x) == T(sum(a) + 1)); @objective(m, Min, sum((x[i] - T(a[i]))^2 for i in 1:8))
end
fam("tracking", [0, 1, 1.5, 2, 2.5, 3, 4]; seeds = 1:6) do m, T, e, r # control to a set point 10^e, bounded steps
    f = 10.0^e; @variables(m, begin x[0:10]; -1 <= u[1:10] <= 1; end); @constraint(m, x[0] == T(f - 4)); d = 0.2randn(r, 10)
    @constraint(m, [t in 1:10], x[t] == x[t - 1] + u[t] + T(d[t])); @objective(m, Min, sum((x[t] - T(f))^2 for t in 1:10) + T(0.1) * sum(u .^ 2))
end
fam("isotonic", [0, 1, 1.5, 2, 2.5, 3, 4]; seeds = 1:6) do m, T, e, r # monotone fit of data near 10^e
    y = 10.0^e .+ (1:15) / 5 + randn(r, 15); @variable(m, x[1:15]); @constraint(m, [i in 1:14], x[i] <= x[i + 1]); @objective(m, Min, sum((x[i] - T(y[i]))^2 for i in 1:15))
end
fam("penaltyqp", [0, 1, 2, 3, 4, 5, 6]; seeds = 1:6) do m, T, e, r
    a = randn(r, 5); @variable(m, x[1:5]); @objective(m, Min, sum((x .- T.(a)) .^ 2) + T(10.0^e) * (sum(x) - 1)^2)
end
fam("nnls_exact", [0, 1, 2, 3]; seeds = 1:6) do m, T, e, r # exact fit, value zero, by @objective
    A = rand(r, -5:5, 9, 4); b = T(10)^e * (A * rand(r, 1:9, 4)); @variable(m, x[1:4] >= 0); v = A * x - b; @objective(m, Min, v' * v); return 0
end
fam("lsq_big", 4:1:9; seeds = 1:4) do m, T, e, r # 100 points, 5 covariates and a level 10^e, as a norm
    X = randn(r, 100, 5); y = 10.0^e .+ X * randn(r, 5) + randn(r, 100); @variables(m, begin b[1:5]; b0; u; end); @constraint(m, [u; T.(y) - T.(X) * b .- b0] in SecondOrderCone()); @objective(m, Min, u)
end
fam("lad_big", 4:1:9; seeds = 1:4) do m, T, e, r
    X = randn(r, 60, 3); y = 10.0^e .+ X * randn(r, 3) + randn(r, 60); @variables(m, begin b[1:3]; b0; u; end); @constraint(m, [u; T.(y) - T.(X) * b .- b0] in MOI.NormOneCone(61)); @objective(m, Min, u)
end
fam("circle_big", 4:1:9; seeds = 1:4) do m, T, e, r # 60 points in metres, coordinates 10^e
    P = 10.0^e .+ 5randn(r, 60, 2); @variables(m, begin x[1:2]; R; end); @constraint(m, [i in 1:60], [R; T.(P[i, :]) .- x] in SecondOrderCone()); @objective(m, Min, R)
end
fam("units", 0:1:8; seeds = 1:6) do m, T, e, r # an activity in units of 10^-e, bounded, without a cost
    a = 0.5 + rand(r); c = 1 .+ rand(r, 3); @variables(m, begin 0 <= x <= T(10.0^e); y[1:3] >= 0; end); @constraint(m, sum(y) + T(a * 10.0^-e) * x >= 2); @constraint(m, y[1] + 2y[2] >= 1); @objective(m, Min, T.(c)' * y)
end
fam("diet_units", 0:1:8; seeds = 1:6) do m, T, e, r
    A = rand(r, 4, 6); c = 1 .+ rand(r, 6); A[:, 1] *= 10.0^-e; c[1] *= 10.0^-e; @variable(m, x[1:6] >= 0); @constraint(m, T.(A) * x .>= 1); @objective(m, Min, T.(c)' * x)
end
fam("logutil", 0:1:8; seeds = 1:6) do m, T, e, r # budget 10^e
    w = rand(r, 5) .+ 0.1; p = rand(r, 5) .+ 0.1; @variables(m, begin x[1:5] >= 0; t[1:5]; end); @constraint(m, T.(p)' * x <= T(10.0^e)); @constraint(m, [i in 1:5], [t[i], 1, x[i]] in MOI.ExponentialCone()); @objective(m, Max, T.(w)' * t)
end
fam("smallprofit", 0:1:8; seeds = 1:6) do m, T, e, r # margins 10^-e, quantities 10^e
    A = rand(r, 3, 6); g = rand(r, 6) * 10.0^-e; @variable(m, x[1:6] >= 0); @constraint(m, T.(A) * x .<= T(10.0^e)); @objective(m, Max, T.(g)' * x)
end
fam("feasexp", 6:1:12; seeds = 1:6) do m, T, e, r # feasible, no objective
    @variable(m, x[1:5]); @constraint(m, [i in 1:3], [x[i], T(10.0^e), x[4]] in MOI.ExponentialCone()); @constraint(m, sum(x[1:3]) == T((1 + rand(r)) * 10.0^e)); @constraint(m, x[5] == x[4]); return 0
end
