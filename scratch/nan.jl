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

# solves that reuse the setup and the symbolic factorization of an earlier solve
attempt(s) = with_logger(NullLogger()) do; redirect_stdout(devnull) do
    try S.solve(s); string(s.status) catch e; global num_bad += 1; "THROWS " * first(replace(sprint(showerror, e), "\n" => " "), 90); end
end; end
again = Dict{String, Int}()
for T in (Float32, Float64, BigFloat), sy in (T == Float64 ? (dense..., sparse_...) : dense), use_dual in (false, true)
    for (name, cone) in (
        ("equal matrices", Cones.LinMatrixIneq{T, T}(fill(Matrix{T}(I, 4, 4), 2); use_dual)),
        ("one matrix 0", Cones.LinMatrixIneq{T, T}([Matrix{T}(I, 4, 4), zeros(T, 4, 4)]; use_dual)),
        ("wsos 2 4", Cones.WSOSInterpEpiNormOne{T}(2, 4, fill(ones(T, 4, 1), 2); use_dual)),
        ("wsos 3 2", Cones.WSOSInterpEpiNormOne{T}(3, 2, [ones(T, 2, 1)]; use_dual)))
        AT[] = typemax(Int); s = S.Solver{T}(; verbose = false, syssolver = sy{T}()); CUR[] = s; S.load(s, singular(T, cone)); r = [attempt(s)]
        for c in (2, 3); S.modify_c(s, T[c]); push!(r, attempt(s)); end
        println("again ", join((T, nameof(sy), name, "use_dual $use_dual", join(r, ", ")), " | "))
    end
end
# the first solve has no NaN, the others have
for T in (Float32, Float64, BigFloat), sy in (T == Float64 ? (dense..., sparse_...) : dense), (name, model) in models(T), only in unique((0, 1, length(model.cones)))
    AT[] = typemax(Int); ONLY[] = only; s = S.Solver{T}(; verbose = false, syssolver = sy{T}()); CUR[] = s; S.load(s, model); r = [attempt(s)]
    AT[] = 0
    for f in (2, 3); S.modify_c(s, f * model.c); push!(r, attempt(s)); end
    any(startswith("THROWS"), r) && println("bad again: ", join((T, nameof(sy), name, "cone $only", join(r, ", ")), " | "))
    key = join((T, nameof(sy), "again", r[2:end]...), " | "); again[key] = get(again, key, 0) + 1
end
foreach(println, sort(["$k => $v" for (k, v) in again])); println("exceptions: ", num_bad)
# the LU cache alone
for (name, A) in (("triangular", sparse([1, 2, 2, 3, 3], [1, 1, 2, 2, 3], [1.0, 2, 1, 1, 4], 3, 3)), ("full", sparse([2.0 1 1; 1 3 1; 1 1 4])), ("random 30", sprand(MersenneTwister(1), 30, 30, 0.1) + 1.0I))
    N = copy(A); N.nzval .*= NaN; M = copy(A); M.nzval[end] = NaN
    for (what, B) in (("all NaN", N), ("last entry NaN", M))
        c = Hypatia.UMFPACKNonSymCache{Float64}(); r = Any[]
        for X in (B, B, A, B, A); push!(r, try Hypatia.update_fact(c, X) catch e; sprint(showerror, e) end); end
        println("cache ", name, ", ", what, ": ", join(r, ", "))
    end
end
# the sequence of the test "singular sparse matrix", then NaN in all entries
let cache = Hypatia.UMFPACKNonSymCache{Float64}()
    matrix(d) = sparse([1, 2, 2, 3, 3], [1, 1, 2, 2, 3], [1.0, 2, 1, 1, d], 3, 3)
    (nonsingular, singular) = (matrix(4), matrix(0))
    for A in (singular, nonsingular, singular, singular, nonsingular); Hypatia.update_fact(cache, A); Hypatia.inv_prod(cache, zeros(3), A, [1.0, 3, 5]); end
    println("sequence of the test: ", [try Hypatia.update_fact(cache, X) catch e; sprint(showerror, e) end for X in (NaN * nonsingular, NaN * nonsingular, nonsingular, NaN * singular)])
end
