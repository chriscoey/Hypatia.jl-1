# random conic models with known strictly feasible primal and dual points; one size varied by 10^e
tri(M) = [M[i, j] for j in axes(M, 2) for i in 1:j]
tri2(M) = [(i == j ? 1 : 2) * M[i, j] for j in axes(M, 2) for i in 1:j]
rpd(r, k) = (B = randn(r, k, k); Symmetric(B * B' / k + 0.2I))
function parts(cone, r) # vector of (set, interior primal, interior dual)
    if cone == "lp"; return [(MOI.Nonnegatives(10), rand(r, 10) .+ 0.1, rand(r, 10) .+ 0.1)]
    elseif cone == "soc"
        g() = (v = randn(r, 4); [norm(v) + rand(r) + 0.1; v])
        return [(MOI.SecondOrderCone(5), g(), g()) for _ in 1:2]
    elseif cone == "psd"
        return [(MOI.PositiveSemidefiniteConeTriangle(4), tri(rpd(r, 4)), tri2(rpd(r, 4)))]
    elseif cone == "exp"
        return [((a, b) = (randn(r), rand(r) + 0.5); w = randn(r); (MOI.ExponentialCone(), [a, b, b * exp(a / b) + rand(r) + 0.1], [-1.0, w, exp(-w - 1) + rand(r) + 0.1])) for _ in 1:4]
    else
        return [(MOI.PowerCone(0.3), [1 + rand(r), 1 + rand(r), randn(r) / 3], [1 + rand(r), 1 + rand(r), randn(r) / 3]) for _ in 1:4]
    end
end
function rc(m, T, cone, var, e, r)
    P = parts(cone, r); q = sum(length(p[2]) for p in P); (n, p) = (6, 2); f = 10.0^e
    (A, G) = (randn(r, p, n), randn(r, q, n)); (x0, y0) = (randn(r, n), randn(r, p))
    s0 = reduce(vcat, [p[2] for p in P]); z0 = reduce(vcat, [p[3] for p in P])
    if var in ("c", "cbh"); y0 *= f; z0 *= f; end
    if var in ("bh", "cbh"); x0 *= f; s0 *= f; end
    b0 = A * x0
    if var == "dshift"; w = [b0[2], -b0[1]] / norm(b0); y0 += f * w; end
    c = -A' * y0 - G' * z0
    if var == "shift"; v = nullspace([A; c'])[:, 1]; x0 += f * v; end
    b = var == "shift" ? b0 : A * x0; h = G * x0 + s0
    @variable(m, x[1:n]); @objective(m, Min, T.(c)' * x); @constraint(m, T.(A) * x .== T.(b))
    k = 0
    for (set, s1, _) in P
        I = k .+ (1:length(s1)); k += length(s1)
        @constraint(m, T.(h[I]) - T.(G[I, :]) * x in set)
    end
    return nothing
end
for cone in ("lp", "soc", "psd", "exp", "pow"), var in ("c", "bh", "cbh", "shift", "dshift")
    fam("r_$(cone)_$(var)", var in ("shift", "dshift") ? (2:2:12) : (-8:2:12)) do m, T, e, r; rc(m, T, cone, var, e, r); end
end
