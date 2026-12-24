# small models with known answers for the step search study
using LinearAlgebra, Random, Printf
import Hypatia
import Hypatia.Solvers
import Hypatia.Cones
import Hypatia.Models
println("Hypatia at ", pathof(Hypatia))

const VARIANTS = [
    "max" => (; rule = :max),
    "maxrow" => (; rule = :maxrow),
    "sum" => (; rule = :sum),
    "geo" => (; rule = :sum, search = :geo),
    "half" => (; rule = :sum, search = :geo, ratio = 0.5),
    "narrow" => (; rule = :sum, search = :geo, prox_bound = :narrow),
    "one" => (; rule = :sum, search = :geo, prox_bound = :one),
    "bisect" => (; rule = :sum, search = :bisect),
    "maxbis" => (; rule = :max, search = :bisect),
    "maxgeo" => (; rule = :max, search = :geo),
    "warm" => (; rule = :sum, search = :warm),
    "phi" => (; rule = :phi, search = :geo),
    "geo25" => (; rule = :sum, search = :geo, prox_bound = 0.25),
    "geo50" => (; rule = :sum, search = :geo, prox_bound = 0.5),
    "geo70" => (; rule = :sum, search = :geo, prox_bound = 0.7),
    "bis25" => (; rule = :sum, search = :bisect, prox_bound = 0.25),
    "bis38" => (; rule = :sum, search = :bisect, prox_bound = :narrow),
    "bis50" => (; rule = :sum, search = :bisect, prox_bound = 0.5),
    "bis70" => (; rule = :sum, search = :bisect, prox_bound = 0.7),
    "shift" => (; rule = :sum, search = :shift),
    "shift38" => (; rule = :sum, search = :shift, prox_bound = :narrow),
    "maxshift" => (; rule = :max, search = :shift),
    "phis" => (; rule = :phi, search = :shift),
    "phis50" => (; rule = :phi, search = :shift, prox_bound = 0.5),
    "phis25" => (; rule = :phi, search = :shift, prox_bound = 0.25),
    "phis200" => (; rule = :phi, search = :shift, prox_bound = 2),
    "phid1" => (; rule = :phi, search = :shift, damp = 1),
    "phid2" => (; rule = :phi, search = :shift, damp = 2),
    "merit" => (; rule = :phi, search = :merit, prox_bound = Inf),
    "w" => (; rule = :maxrow, search = :shift, prox_bound = :one, guar = true, stop = :half, wide = true),
    "wg" => (; rule = :maxrow, search = :shift, prox_bound = :one, guar = true, stop = :half, wide = true, gate = :mu),
    "wsum" => (; rule = :sum, search = :shift, prox_bound = :one, guar = true, stop = :half, wide = true),
    "wphi" => (; rule = :phi, search = :shift, guar = true, stop = :half, wide = true),
    "wq" => (; rule = :maxrow, search = :shift, prox_bound = :one, guar = true, stop = :half, wide = true, gate = :rel),
    "wqinj" => (; rule = :maxrow, search = :shift, prox_bound = :one, guar = true, stop = :half, wide = true, gate = :rel, inject = 4),
    "w2" => (; rule = :maxrow, search = :shift, prox_bound = :one, guar = true, stop = :half, wide = true, gate = :rel, once = true),
    "w2inj" => (; rule = :maxrow, search = :shift, prox_bound = :one, guar = true, stop = :half, wide = true, gate = :rel, once = true, inject = 4),
    "winj" => (; rule = :maxrow, search = :shift, prox_bound = :one, guar = true, stop = :half, wide = true, gate = :mu, inject = 4),
    "g50" => (; rule = :sum, search = :shift, prox_bound = 0.5, guar = true),
    "g50s" => (; rule = :sum, search = :shift, prox_bound = 0.5, guar = true, stop = :half),
    "g38s" => (; rule = :sum, search = :shift, prox_bound = :narrow, guar = true, stop = :half),
    "g50r5" => (; rule = :sum, search = :shift, ratio = 0.5, prox_bound = 0.5, guar = true, stop = :half),
    "d1" => (; rule = :sum, search = :shift, prox_bound = 0.5, guar = true, stop = :half, damp = 1),
    "d2" => (; rule = :sum, search = :shift, prox_bound = 0.5, guar = true, stop = :half, damp = 2),
    "d99" => (; rule = :sum, search = :shift, damp = 1),
    "shift50" => (; rule = :sum, search = :shift, prox_bound = 0.5),
    "shift70" => (; rule = :sum, search = :shift, prox_bound = 0.7),
]

function make_stepper(T, opts; perturb = 0)
    o = Dict{Symbol, Any}(pairs(opts))
    if get(o, :prox_bound, nothing) == :narrow
        o[:prox_bound] = (3 - sqrt(T(5))) / 2
    elseif get(o, :prox_bound, nothing) == :one
        o[:prox_bound] = one(T)
    elseif haskey(o, :prox_bound)
        o[:prox_bound] = T(o[:prox_bound])
    end
    if perturb != 0
        o[:alpha_sched] = Solvers.default_alpha_sched(T) .* (1 - perturb * T(1e-13))
        o[:alpha_top] = T(0.9999) * (1 - perturb * T(1e-13))
    end
    return Solvers.CombinedStepper{T}(; o...)
end

struct Mod{T}
    c::Vector{T}
    A::Matrix{T}
    b::Vector{T}
    G::Matrix{T}
    h::Vector{T}
    cones::Function
    obj::Union{Nothing, T} # known optimal value
end
Mod(T, c, A, b, G, h, cones, obj) =
    Mod{T}(T.(c), T.(A), T.(b), T.(G), T.(h), cones, isnothing(obj) ? nothing : T(obj))

# LP min c'x, A x = b, x >= 0 with a known complementary pair, so the value is known
function lp(T, m, n, seed, blocks)
    rng = MersenneTwister(seed)
    A = randn(rng, m, n)
    x = zeros(n)
    s = zeros(n)
    basic = randperm(rng, n)
    for (i, j) in enumerate(basic)
        i <= m ? (x[j] = rand(rng) + 0.1) : (s[j] = rand(rng) + 0.1)
    end
    y = randn(rng, m)
    b = A * x
    c = A' * y + s
    sizes = fill(div(n, blocks), blocks)
    sizes[end] += n - sum(sizes)
    return Mod(T, c, A, b, -Matrix(1.0I, n, n), zeros(n),
        () -> Cones.Cone{T}[Cones.Nonnegative{T}(k) for k in sizes], c' * x)
end

# LP min c'x, G x <= h with a known complementary pair
function lpdual(T, n, q, seed, blocks)
    rng = MersenneTwister(seed)
    G = randn(rng, q, n)
    x = randn(rng, n)
    active = randperm(rng, q)[1:n]
    z = zeros(q)
    z[active] = rand(rng, n) .+ 0.1
    s = rand(rng, q) .+ 0.1
    s[active] .= 0
    c = -G' * z
    sizes = fill(div(q, blocks), blocks)
    sizes[end] += q - sum(sizes)
    return Mod(T, c, zeros(0, n), zeros(0), G, G * x + s,
        () -> Cones.Cone{T}[Cones.Nonnegative{T}(k) for k in sizes], c' * x)
end

# K small cones: min sum of u_k with u_k at least the norm of w_k, and linear equalities on w
function socs(T, K, seed)
    rng = MersenneTwister(seed)
    d = 3
    n = d * K
    m = K
    A = zeros(m, n)
    for i in 1:m, j in 1:n
        (j % d == 1) || (A[i, j] = randn(rng))
    end
    x = randn(rng, n)
    b = A * x
    c = [j % d == 1 ? 1.0 : 0.0 for j in 1:n]
    return Mod(T, c, A, b, -Matrix(1.0I, n, n), zeros(n),
        () -> Cones.Cone{T}[Cones.EpiNormEucl{T}(d) for _ in 1:K], nothing)
end

# K exponential cones: max sum of u_k with u_k <= log w_k (v_k = 1) and sum a_k w_k = 1; the
# value is -sum log(K a_k)
function exps(T, K, seed)
    rng = MersenneTwister(seed)
    a = 0.5 .+ rand(rng, K)
    # variables u, w
    c = [-ones(K); zeros(K)]
    A = [zeros(1, K) a']
    b = [1.0]
    G = zeros(3K, 2K)
    h = zeros(3K)
    for k in 1:K
        G[3k - 2, k] = -1
        h[3k - 1] = 1
        G[3k, K + k] = -1
    end
    return Mod(T, c, A, b, G, h, () -> Cones.Cone{T}[Cones.HypoPerLog{T}(3) for _ in 1:K],
        sum(log.(K .* a)))
end

# largest eigenvalue of K matrices of side d, one PSD cone each: min sum t_k, t_k I - M_k psd
function psds(T, K, d, seed)
    rng = MersenneTwister(seed)
    sd = Cones.svec_length(d)
    G = zeros(K * sd, K)
    h = zeros(K * sd)
    val = 0.0
    for k in 1:K
        M = Symmetric(randn(rng, d, d))
        idx = ((k - 1) * sd + 1):(k * sd)
        @views Cones.smat_to_svec!(h[idx], -Matrix(M), sqrt(2.0))
        @views Cones.smat_to_svec!(G[idx, k], -Matrix(1.0I, d, d), sqrt(2.0))
        val += eigmax(M)
    end
    return Mod(T, ones(K), zeros(0, K), zeros(0), G, h,
        () -> Cones.Cone{T}[Cones.PosSemidefTri{T, T}(sd) for _ in 1:K], val)
end

# relative entropy of w in one cone: min u, (u, v, w) with v fixed and sum w = 1
function relent(T, d, seed)
    rng = MersenneTwister(seed)
    v = 0.5 .+ rand(rng, d)
    n = 1 + d
    G = zeros(1 + 2d, n)
    h = zeros(1 + 2d)
    G[1, 1] = -1
    h[2:(d + 1)] = v
    for i in 1:d
        G[1 + d + i, 1 + i] = -1
    end
    return Mod(T, [1.0; zeros(d)], [0.0 ones(1, d)], [1.0], G, h,
        () -> Cones.Cone{T}[Cones.EpiRelEntropy{T}(1 + 2d)], -log(sum(v)))
end

# large solution: min M x, x >= M, and a second free row, with value M^2
large_lp(T, M) = Mod(T, [M, 1.0], zeros(0, 2), zeros(0), [-1.0 0; 0 -1; 0 1], [-M, 0, 1],
    () -> Cones.Cone{T}[Cones.Nonnegative{T}(3)], M^2)
# second order cone with a solution of size M: min -x, |(x, 1)| <= t, t <= M
large_soc(T, M) = Mod(T, [0.0, -1.0], zeros(0, 2), zeros(0),
    [-1.0 0; 0 -1; 0 0; 1 0], [0, 0, 1, M],
    () -> Cones.Cone{T}[Cones.EpiNormEucl{T}(3), Cones.Nonnegative{T}(1)], -sqrt(T(M)^2 - 1))

function run_model(m::Mod{T}, opts; perturb = 0, hook = nothing, options...) where {T}
    stepper = make_stepper(T, opts; perturb)
    solver = Solvers.Solver{T}(; verbose = false, iter_limit = 500, stepper, options...)
    model = Models.Model{T}(copy(m.c), copy(m.A), copy(m.b), copy(m.G), copy(m.h), m.cones())
    Solvers.load(solver, model)
    Solvers.step_hook[] = hook
    try
        Solvers.solve(solver)
    finally
        Solvers.step_hook[] = nothing
    end
    return solver
end

obj_err(m, solver) =
    isnothing(m.obj) ? NaN : Float64(abs(solver.primal_obj - m.obj) / (1 + abs(m.obj)))

# iterations that improve by less than half of the step length, the longest run of them, and
# the longest run of iterations that improve by less than 1e-3
function progress(name, variant, status, solver)
    longest(test) = begin
        (best, now) = (0, 0)
        for p in Solvers.progress_log
            now = test(p) ? now + 1 : 0
            best = max(best, now)
        end
        best
    end
    log = Solvers.progress_log
    s = solver.stepper.searcher
    println("SAFE,$name,$variant,$status,restores=$(s.restores),fallback=", count(l -> l.mode == "comb", s.log), ",steps=$(s.steps),gate=$(s.gate_rejects)")
    # accepted steps on the main curve for which mu, or the residual factor squared over mu, does
    # not fall by half of the step length, and the smallest tau kappa / mu
    main = filter(l -> l.mode == "comb-adj", s.log)
    viol_mu = count(l -> l.mu_cand > (1 - l.alpha / 2) * l.mu, main)
    viol_rel = count(l -> l.mu_cand * (1 - l.alpha / 2) < abs2(1 - l.alpha) * l.mu, main)
    taukap = isempty(s.log) ? NaN : Float64(minimum(l.tau * l.kap / l.mu for l in s.log))
    println("GATE,$name,$variant,$status,$(length(main)),$viol_mu,$viol_rel,$taukap,$(s.gate_rejects)")
    println("PROG,$name,$variant,$status,$(length(log)),", count(p -> p[1] < p[2] / 2, log), ",",
        longest(p -> p[1] < p[2] / 2), ",", longest(p -> p[1] < 1e-3), ",", isempty(log) ? 0 : minimum(last, log))
end

const REASONS = ["tau", "sz<0", "minprox", "cheap", "primal", "dual", "screen", "numerics", "exact"]

function row(name, variant, solver, err)
    s = solver.stepper.searcher
    log = s.log
    n = length(log)
    modes = join(["$(count(l -> l.mode == k, log))$k" for k in ("comb", "cent-adj", "cent") if any(l -> l.mode == k, log)], "+")
    @printf("ROW,%s,%s,%s,%d,%d,%d,%d,%.3f,%.3f,%.1e,%s,%s\n", name, variant, solver.status,
        solver.num_iters, s.trials, s.cone_checks, s.exact_checks,
        n == 0 ? 0 : Float64(maximum(l.d_sum for l in log)),
        n == 0 ? 0 : Float64(maximum(l.d_max for l in log)), err,
        isempty(modes) ? "-" : modes, join(s.reasons, " "))
    progress(name, variant, solver.status, solver)
    flush(stdout)
    return
end
