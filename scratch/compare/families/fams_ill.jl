# no interior point, or an optimal value that is not attained; f = 10^e
tri(M) = [M[i, j] for j in axes(M, 2) for i in 1:j]
fam("ua_hyperbola_soc", -8:2:8) do m, T, e, r # min x, x y >= f^2
    f = T(10)^e; @variables(m, begin x; y; end); @constraint(m, [x, y, f] in RotatedSecondOrderCone()); @objective(m, Min, x); return 0
end
fam("ua_hyperbola_psd", -8:2:8) do m, T, e, r
    f = T(10)^e; @variables(m, begin x; y; end); @constraint(m, Symmetric([x f; f y]) in PSDCone()); @objective(m, Min, x); return 0
end
fam("ua_psd3", -4:2:4) do m, T, e, r
    f = T(10)^e; @variable(m, X[1:3, 1:3], PSD); @constraint(m, X[1, 2] == f); @constraint(m, X[2, 3] == 1); @objective(m, Min, X[1, 1] + X[3, 3]); return 0
end
fam("ua_exp", -8:2:8) do m, T, e, r # inf of f exp(x)
    @variables(m, begin x; t; end); @constraint(m, [x, 1, t] in MOI.ExponentialCone()); @objective(m, Min, T(10)^e * t); return 0
end
fam("ua_exp_sum", -8:2:8) do m, T, e, r # inf of f (exp(x) + exp(y)) + z^2-like term, value f
    @variables(m, begin x; y; t[1:2]; end); @constraint(m, [x, 1, t[1]] in MOI.ExponentialCone()); @constraint(m, [y - x, 1, t[2]] in MOI.ExponentialCone()); @constraint(m, y >= 0); @objective(m, Min, T(10)^e * (t[1] + t[2]))
end
fam("ua_pow", -8:2:8) do m, T, e, r
    @variables(m, begin x; y; end); @constraint(m, [x, y, T(10)^e] in MOI.PowerCone(T(0.3))); @objective(m, Min, x); return 0
end
fam("ua_softmin", -6:2:6) do m, T, e, r # inf of sqrt(1 + x^2) - x
    f = T(10)^e; @variables(m, begin x; u; end); @constraint(m, [u, x, f] in SecondOrderCone()); @objective(m, Min, u - x); return 0
end
fam("ua_dual_psd", -8:2:8) do m, T, e, r # X11 = 0 forces X12 = 0, dual value not attained
    @variable(m, X[1:3, 1:3], PSD); @constraint(m, X[1, 1] == 0); @constraint(m, X[2, 2] == T(10)^e); @constraint(m, X[3, 3] == 1); @objective(m, Min, X[1, 2] + X[2, 3])
end
fam("ua_dual_psd_ineq", -8:2:8) do m, T, e, r
    @variable(m, X[1:3, 1:3], PSD); @constraint(m, X[1, 1] <= 0); @constraint(m, X[2, 2] <= T(10)^e); @constraint(m, X[3, 3] <= 1); @objective(m, Min, X[1, 2] + X[2, 3])
end
fam("balls_touch", -12:1:0) do m, T, e, r # two unit balls that overlap by 10^e
    c = rand(r, 1:9, 2); d = T(10)^e; @variable(m, x[1:2]); @constraint(m, [1 + d; x] in SecondOrderCone()); @constraint(m, [1; x - [2, 0]] in SecondOrderCone()); @objective(m, Min, c' * x)
end
fam("balls_point", 0:1:6) do m, T, e, r # balls of radius 10^e that touch in one point
    c = rand(r, 1:9, 2); f = T(10)^e; @variable(m, x[1:2]); @constraint(m, [f; x] in SecondOrderCone()); @constraint(m, [f; x - [2f, 0]] in SecondOrderCone()); @objective(m, Min, c' * x); return c[1] * 10.0^e
end
fam("cone_ray", -4:1:6) do m, T, e, r # norm(x) <= x1 allows only a ray
    f = T(10)^e; @variable(m, x[1:3]); @constraint(m, [x[1]; x] in SecondOrderCone()); @constraint(m, x[1] <= f); @objective(m, Min, -x[1] - x[2]); return -10.0^e
end
fam("point_lp", -8:2:8) do m, T, e, r # x >= 0, sum x <= 0 and other variables of size f
    c = rand(r, -5:5, 6); @variables(m, begin x[1:3] >= 0; 0 <= y[1:3] <= T(10)^e; end); @constraint(m, sum(x) <= 0); @objective(m, Min, c[1:3]' * x + c[4:6]' * y); return 10.0^e * sum(min.(c[4:6], 0))
end
fam("quadcon_zero", -14:2:0) do m, T, e, r # x'x <= 10^e, almost no interior
    c = rand(r, 1:9, 3); @variables(m, begin x[1:3]; 0 <= y <= 1; end); Main.quadle!(m, T, x, T(10)^e); @objective(m, Min, c' * x - y)
end
fam("quadcon_fixed", 0:2:10) do m, T, e, r # x'x <= 0 fixes x = 0
    c = rand(r, 1:9, 3); @variables(m, begin x[1:3]; 0 <= y <= 1; end); Main.quadle!(m, T, x, zero(T)); @objective(m, Min, c' * x - T(10)^e * y); return -10.0^e
end
fam("face_psd", -6:2:6) do m, T, e, r # v'X v = 0, as in relaxations of assignments
    k = 5; C = rand(r, -5:5, k, k); C = T(10)^e * (C + C'); @variable(m, X[1:k, 1:k], PSD); @constraint(m, sum(X) == 0); @constraint(m, tr(X) == 1); @objective(m, Min, dot(C, X))
end
fam("qap_relax", -4:2:4) do m, T, e, r # lifted 0-1 model with equalities squared
    k = 4; C = rand(r, 1:9, k, k); C = T(10)^e * (C + C'); @variable(m, Y[1:(k + 1), 1:(k + 1)], PSD); @constraint(m, Y[1, 1] == 1); @constraint(m, [i in 1:k], Y[1, i + 1] == Y[i + 1, i + 1]); @constraint(m, sum(Y[1, 2:end]) == 2); @constraint(m, sum(Y[2:end, 2:end]) == 4); @objective(m, Min, dot(C, Y[2:end, 2:end]))
end
fam("gap_psd", -4:2:4) do m, T, e, r # primal value f, dual value 0
    f = T(10)^e; @variables(m, begin x; y; end); @constraint(m, Symmetric([f+x 0 0; 0 y x; 0 x 0]) in PSDCone()); @objective(m, Min, x); return 0
end
fam("prob_zero", -12:2:0) do m, T, e, r # entropy with a probability forced to 10^e
    @variables(m, begin p[1:5] >= 0; t[1:5]; end); @constraint(m, [i in 1:5], [t[i], p[i], 1] in MOI.ExponentialCone()); @constraint(m, sum(p) == 1); @constraint(m, p[1] + p[2] <= T(10)^e); @objective(m, Max, sum(t))
end
fam("prob_exact_zero", 1:1) do m, T, e, r
    @variables(m, begin p[1:5] >= 0; t[1:5]; end); @constraint(m, [i in 1:5], [t[i], p[i], 1] in MOI.ExponentialCone()); @constraint(m, sum(p) == 1); @constraint(m, p[1] + p[2] <= 0); @objective(m, Max, sum(t))
end
for K in ("soc", "psd", "exp")
    fam("noint_eq2ineq_$K", 0:1:8) do m, T, e, r # an equality as two inequalities beside a cone
        f = T(10)^e; c = rand(r, 1:9, 4); @variable(m, x[1:4]); @constraint(m, sum(x) <= 2f); @constraint(m, sum(x) >= 2f)
        if K == "soc"; @constraint(m, [2f; x] in SecondOrderCone()); elseif K == "psd"; @constraint(m, Symmetric([x[1] x[2]; x[2] x[3]]) in PSDCone()); @constraint(m, x[4] >= 0); @constraint(m, x[2] >= -f); else @constraint(m, [x[1], f, x[2]] in MOI.ExponentialCone()); @constraint(m, x[1:4] .>= -f); end
        @objective(m, Min, c' * x)
    end
end
