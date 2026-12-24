# infeasible, unbounded and feasible LPs and SOCPs with few rows, small integer data and known status
include("common.jl")
const S = Solvers; const C = Cones
nonneg(T, dims) = C.Cone{T}[C.Nonnegative{T}(k) for k in dims]
function solve_row(T, set, name, truth, c, A, b, G, h, cones; options...)
    s = S.Solver{T}(; verbose = false, options...)
    reset_study()
    t = @elapsed try
        S.load(s, Models.Model{T}(T.(c), T.(A), T.(b), T.(G), T.(h), cones))
        S.solve(s)
    catch err
        println("ERR,$name,", first(sprint(showerror, err), 100)); return
    end
    row("$set$T", name, 0, s.status, s.num_iters, NaN, Int(string(s.status) != truth), t)
end
for T in (Float64, BigFloat), dims in ([4], [1, 1, 1, 1], [2, 2]), resc in (true, false), relax in (1, 4), d in (-6.5, -7, -7.5, -8, -9, -10, -20, -100)
    G = [2 -3; 0 1; -1 0; 0 -1]
    solve_row(T, "one", "d=$d dims=$(length(dims)) rescale=$resc relax=$relax", "PrimalInfeasible", [1, 0], zeros(0, 2), [], G, [d, 2, 0, 0], nonneg(T, dims); rescale = resc, default_tol_relax = relax)
end
for T in (Float64, BigFloat), seed in 1:150, kind in ("PrimalInfeasible", "DualInfeasible", "Optimal")
    rng = MersenneTwister(seed)
    (n, q) = (rand(rng, 1:4), rand(rng, 5:8))
    G = rand(rng, -3:3, q, n)
    x = rand(rng, -3:3, n)
    (s, z) = (rand(rng, 1:5, q), rand(rng, 1:5, q))
    (c, h) = (-G' * z, G * x + s)
    if kind == "PrimalInfeasible" # G' z = 0 and h' z < 0
        G = [G; -(z' * G)]; h = [h; -dot(h, z) - rand(rng, 1:5)]
        c = -G' * [rand(rng, 1:5, q); 1] # dual feasible
    elseif kind == "DualInfeasible" # G d <= 0 and c' d < 0 for a last column d
        G = [G -s]; c = [c; -rand(rng, 1:5)]
    end
    solve_row(T, "random", "$kind seed=$seed", kind, c, zeros(0, length(c)), [], G, h, nonneg(T, [length(h)]))
end
