# NaN in the linear system: every system solver that uses the inverse Hessians gets NaN for one cone or for all cones from a
# given iteration on. Each solve must end in a status, without an exception.
include("gen.jl")
using SparseArrays, Logging
println("PATH ", pathof(Hypatia), " Julia ", VERSION)
const CUR = Ref{Any}(); const AT = Ref(0); const ONLY = Ref(0); const HITS = Ref(0)
function inject(H, cone)
    s = CUR[]
    (s.num_iters >= AT[] && (ONLY[] == 0 || cone === s.model.cones[ONLY[]])) || return H
    HITS[] += 1
    N = fill(eltype(H)(NaN), size(H))
    return H isa Diagonal ? Diagonal(diag(N)) : H isa Symmetric ? Symmetric(N, Symbol(H.uplo)) : N
end
@eval Hypatia.Cones function inv_hess(cone::Cone)
    H = (cone.inv_hess_updated ? cone.inv_hess : update_inv_hess(cone))
    return Main.inject(H, cone)
end
# the solvers use the Hessian for a cone with the dual barrier
@eval Hypatia.Cones function hess(cone::Cone)
    H = (cone.hess_updated ? cone.hess : update_hess(cone))
    return use_dual_barrier(cone) ? Main.inject(H, cone) : H
end
const S = Hypatia.Solvers
dense = (S.SymIndefDenseSystemSolver, S.NaiveElimDenseSystemSolver); sparse_ = (S.SymIndefSparseSystemSolver, S.NaiveElimSparseSystemSolver)
lmi(T) = Models.Model{T}(T[1, 1], zeros(T, 0, 2), T[], T[-1 0; 0 -1; 0 0], T[0, 0, 1], Cones.Cone{T}[Cones.LinMatrixIneq{T, T}([Matrix{T}(I, 3, 3), T[1 1 0; 1 0 0; 0 0 1], T[2 0 0; 0 3 0; 0 0 1]])])
# bound of the absolute value of a quadratic polynomial on [-1, 1]
wsos(T, use_dual) = Models.Model{T}(T[1], zeros(T, 0, 1), T[], T[-1; -1; -1; 0; 0; 0;;], T[0, 0, 0, 0.3, -1, 0.7],
    Cones.Cone{T}[Cones.WSOSInterpEpiNormOne{T}(2, 3, [T[1 -1; 1 0; 1 1], T[0; 1; 0;;]]; use_dual)])
# the Hessian at the initial point is singular
function singular(T, cone)
    Cones.setup_data!(cone); point = zeros(T, Cones.dimension(cone)); Cones.set_initial_point!(point, cone)
    return Models.Model{T}(T[1], zeros(T, 0, 1), T[], -point[:, :], point, Cones.Cone{T}[cone])
end
# minimize a sum of the variables over norm cones with a sparse G and one equality
function big_model(T, k)
    rng = MersenneTwister(k); n = 3k; q = 4k; G = -sprand(rng, q, n, 0.03) - sparse(1:n, 1:n, 1.0, q, n)
    return Models.Model{T}(ones(T, n), sparse(ones(T, 1, n)), T[n], SparseMatrixCSC{T}(G), T.(repeat([5.0, 0, 0, 0], k)), Cones.Cone{T}[Cones.EpiNormEucl{T}(4) for _ in 1:k])
end
function models(T)
    ms = Any[("lmi", lmi(T)), ("wsos", wsos(T, false)), ("wsos dual", wsos(T, true))]
    for k in kinds, seed in 1:(T == BigFloat ? 1 : 3); push!(ms, ("$k $seed", conic(MersenneTwister(seed), T, k; asize = 2.0).model)); end
    for k in (T == BigFloat ? (5,) : (5, 20, 60)); push!(ms, ("norms $k", big_model(T, k))); end
    return ms
end
counts = Dict{String, Int}(); num_bad = 0
for T in (Float32, Float64, BigFloat), sy in (T == Float64 ? (dense..., sparse_...) : dense), stepper in (S.CombinedStepper{T}, S.PredOrCentStepper{T})
    for (name, model) in models(T), at in (0, 1, 3), only in unique((0, 1, length(model.cones)))
        s = S.Solver{T}(; verbose = false, syssolver = sy{T}(), stepper = stepper())
        S.load(s, model); CUR[] = s; AT[] = at; ONLY[] = only; HITS[] = 0
        r = with_logger(NullLogger()) do; redirect_stdout(devnull) do
            try S.solve(s); string(s.status) catch e; "THROWS " * first(replace(sprint(showerror, e), "\n" => " "), 90); end
        end; end
        key = join((T, nameof(sy), at == 0 ? "from the start" : "later", HITS[] == 0 ? "no NaN used" : "NaN", r), " | "); counts[key] = get(counts, key, 0) + 1
        if startswith(r, "THROWS"); global num_bad += 1; println("bad: ", join((T, nameof(sy), nameof(stepper), name, "at $at", "cone $only", "iteration $(s.num_iters)", r), " | ")); end
    end
    flush(stdout)
end
println("singular Hessians at the initial point, without a change of the solver")
AT[] = typemax(Int)
for T in (Float32, Float64, BigFloat), sy in (T == Float64 ? (dense..., sparse_...) : dense), stepper in (S.CombinedStepper{T}, S.PredOrCentStepper{T}), use_dual in (false, true),
    (name, cone) in (
        ("equal matrices", Cones.LinMatrixIneq{T, T}(fill(Matrix{T}(I, 4, 4), 2); use_dual)),
        ("almost equal matrices", Cones.LinMatrixIneq{T, T}([Matrix{T}(I, 4, 4), Matrix{T}(I, 4, 4) + eps(T)^T(1.2) * ones(T, 4, 4)]; use_dual)),
        ("wsos 2 4", Cones.WSOSInterpEpiNormOne{T}(2, 4, fill(ones(T, 4, 1), 2); use_dual)),
        ("wsos 3 2", Cones.WSOSInterpEpiNormOne{T}(3, 2, [ones(T, 2, 1)]; use_dual)))
    s = S.Solver{T}(; verbose = false, syssolver = sy{T}(), stepper = stepper()); CUR[] = s
    r = with_logger(NullLogger()) do; redirect_stdout(devnull) do
        S.load(s, singular(T, cone))
        try S.solve(s); string(s.status) catch e; global num_bad += 1; "THROWS " * first(replace(sprint(showerror, e), "\n" => " "), 90); end
    end; end
    println("singular ", join((T, nameof(sy), nameof(stepper), name, "use_dual $use_dual", r, s.num_iters), " | ")); flush(stdout)
end
foreach(println, sort(["$k => $v" for (k, v) in counts])); println("exceptions: ", num_bad)
