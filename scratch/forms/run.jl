# Does the path of (z, s, tau, kappa) depend on the form in which a model is solved?
# Part 1 (BigFloat): the first iterations of the default solver on the native test models, against
#   startx: another starting x; cols: columns and equalities rescaled;
#   dual: the dualized model, with the barrier kept on the same vector;
#   plain: the dualized model, with the barrier on its slack (only if all cones are self-dual)
#   inside: the default stepper with the smaller elimination in the system solver; then every
#   other stepper with and without that elimination
# Part 2 (Float64): status and number of iterations of the model and of the dualized model
using LinearAlgebra, Random, Printf
const FILE = joinpath(@__DIR__, "..", "..", "test", "nativeinstances.jl")
include(FILE)

struct Captured <: Exception end
const DATA = Ref{Any}()
function build_solve_check(
    c::Vector{T}, A, b::Vector{T}, G, h::Vector{T}, cones::Vector{Cone{T}}, tol::Real;
    obj_offset::T = zero(T),
    solver::Solvers.Solver{T} = Solvers.Solver{T}(),
    already_loaded::Bool = false,
) where {T <: Real}
    DATA[] = (c, A, b, G, h, cones)
    throw(Captured())
end

const FLIPPED = IdDict{Any, Bool}()
Cones.use_dual_barrier(c::Cones.Nonnegative) = haskey(FLIPPED, c)
Cones.use_dual_barrier(c::Cones.EpiNormEucl) = haskey(FLIPPED, c)
Cones.use_dual_barrier(c::Cones.EpiPerSquare) = haskey(FLIPPED, c)
Cones.use_dual_barrier(c::Cones.PosSemidefTri) = haskey(FLIPPED, c)
has_flag(cone) = hasfield(typeof(cone), :use_dual_barrier)
function flip(cones)
    for cone in cones
        has_flag(cone) ? (cone.use_dual_barrier = !cone.use_dual_barrier) : (FLIPPED[cone] = true)
    end
    return cones
end

dense(::Type{T}, M, m, n) where {T} = M isa UniformScaling ? Matrix{T}(M, m, n) : Matrix{T}(M)

# (y, z) = w0 tau + N v holds for all (y, z) with A'y + G'z = -c tau
function dualized(c::Vector{T}, A, b, G, h) where {T}
    (n, p) = (length(c), length(b))
    F = qr([A; G])
    Q = F.Q * Matrix{T}(I, size(G, 1) + p, size(G, 1) + p)
    w0 = Q[:, 1:n] * (UpperTriangular(F.R[1:n, 1:n])' \ -c)
    N = Q[:, (n + 1):end]
    return (N' * [b; h], zeros(T, 0, size(N, 2)), T[], -N[(p + 1):end, :], w0[(p + 1):end])
end

const S = Solvers
include("dualchol.jl") # the smaller elimination inside the system solver
inconsistent = (S.PrimalInconsistent, S.DualInconsistent)
function path(data, cones::Vector{Cone{T}}, iters::Int; shift::Bool = false, options...) where {T}
    solver = S.Solver{T}(; verbose = false, rescale = false, options...)
    S.load(solver, Hypatia.Models.Model{T}(data..., cones))
    S.check_options(solver)
    solver.config = S.resolve_options(solver)
    S.setup_solver(solver)
    S.setup_loaded(solver)
    solver.status in inconsistent && return nothing
    S.initialize_point(solver)
    S.setup_stepping(solver)
    # never stop
    solver.tol_feas = solver.tol_infeas = solver.tol_rel_opt = solver.tol_abs_opt = -1
    solver.tol_illposed = -1
    solver.tol_slow = -T(10)^30
    pt = solver.point
    shift && (pt.x .+= T.(randn(length(pt.x))); pt.y .+= T.(randn(length(pt.y))))
    out = [(copy(pt.s), copy(pt.z), pt.tau[], pt.kap[])]
    for _ in 1:iters
        S.step_and_check(solver) && break
        push!(out, (copy(pt.s), copy(pt.z), pt.tau[], pt.kap[]))
    end
    return out
end
reldiff(a, b) = Float64(norm(a - b) / max(norm(a), norm(b)))
# largest relative difference over the iterations that both have
function compare(ref, other; swap = false)
    isnothing(other) && return "none"
    k = min(length(ref), length(other))
    d = maximum(1:k) do i
        (s, z, tau, kap) = other[i]
        swap && ((s, z) = (z, s))
        maximum(reldiff.(ref[i], (s, z, tau, kap)))
    end
    return @sprintf("%.0e/%d", d, k - 1)
end

function outcome(data, cones::Vector{Cone{T}}; options...) where {T}
    solver = S.Solver{T}(; verbose = false, rescale = false, options...)
    S.load(solver, Hypatia.Models.Model{T}(data..., cones))
    S.solve(solver)
    return string(S.get_status(solver)), S.get_num_iters(solver)
end
# every kind of step and of system solver, each new for every solve
others(::Type{T}) where {T} = [
    "pred" => () -> (; stepper = S.PredOrCentStepper{T}()),
    "pred-lines" => () -> (; stepper = S.PredOrCentStepper{T}(use_curve_search = false)),
    "pred-noadj" => () -> (; stepper = S.PredOrCentStepper{T}(use_adjustment = false, use_curve_search = false)),
    "comb-shift" => () -> (; stepper = S.CombinedStepper{T}(shift_sched = 1)),
    "comb-sum" => () -> (; stepper = S.CombinedStepper{T}(use_max_prox = false)),
]
const SWAP = Dict("PrimalInfeasible" => "DualInfeasible", "DualInfeasible" => "PrimalInfeasible",
    "NearPrimalInfeasible" => "NearDualInfeasible", "NearDualInfeasible" => "NearPrimalInfeasible")

function get_model(name, ::Type{T}) where {T}
    try
        Base.invokelatest(getfield(Main, name), T)
    catch e
        e isa Captured || rethrow()
    end
    (c, A, b, G, h, cones) = DATA[]
    (A isa AbstractMatrix || A isa UniformScaling) && (G isa AbstractMatrix || G isa UniformScaling) || return nothing
    (n, p, q) = length.((c, b, h))
    return ((c, dense(T, A, p, n), b, dense(T, G, q, n), h), cones)
end
independent(M) = isempty(M) || (R = qr(Float64.(M), ColumnNorm()).R; d = abs.(diag(R)); size(M, 1) >= size(M, 2) && minimum(d) > 1e-9 * maximum(d))

(shard, shards) = parse.(Int, split(ARGS[1], "/"))
all_names = [Symbol(m[1]) for m in eachmatch(r"^function (\w+)\(T; options"m, read(FILE, String))]
filter!(s -> !startswith(string(s), r"modify|indirect"), all_names)
println("model | cones | m d | startx cols dual plain | Float64: model, dualized | seconds"); flush(stdout)
for (i, name) in enumerate(all_names)
    i % shards == shard % shards || continue
    t = time()
    try
        found = get_model(name, BigFloat)
        isnothing(found) && (println(name, " | skipped, operators"); continue)
        ((c, A, b, G, h), cones) = found
        (n, p, q) = length.((c, b, h))
        (m, d) = (n - p, p + q - n)
        if d < 1 || !independent(Matrix(A')) || !independent([A; G])
            println(name, " | skipped, m $m d $d or dependent equalities"); continue
        end
        kinds = join(unique(string(nameof(typeof(k))) for k in cones), ",")
        Random.seed!(i)
        fresh() = Cone{BigFloat}[deepcopy(k) for k in cones]
        ref = path((c, A, b, G, h), fresh(), 10)
        startx = compare(ref, path((c, A, b, G, h), fresh(), 10, shift = true))
        (dc, db) = (BigFloat.(exp10.(2 .* rand(n) .- 1)), BigFloat.(exp10.(2 .* rand(p) .- 1)))
        cols = compare(ref, path((c ./ dc, A ./ db ./ dc', b ./ db, G ./ dc', h), fresh(), 10))
        dd = dualized(c, A, b, G, h)
        dual = compare(ref, path(dd, flip(fresh()), 10), swap = true)
        plain = any(has_flag, cones) ? "-" : compare(ref, path(dd, fresh(), 10), swap = true)
        rest = map(others(BigFloat)) do (label, options)
            a = try path((c, A, b, G, h), fresh(), 6; options()...) catch e; nothing end
            z = try path((c, A, b, G, h), fresh(), 6; options()..., syssolver = DualChol{BigFloat}(:qr)) catch e; nothing end
            isnothing(a) || isnothing(z) ? "$label none" : string(label, " ", compare(a, z))
        end
        inside = compare(ref, path((c, A, b, G, h), fresh(), 10; syssolver = DualChol{BigFloat}(:qr)))
        rest = ["inside $inside"; rest]
        println("    ", name, ": ", join(rest, ", "))
        (f, fcones) = get_model(name, Float64)
        ffresh() = Cone{Float64}[deepcopy(k) for k in fcones]
        (st, it) = outcome(f, ffresh())
        (dst, dit) = outcome(dualized(f...), flip(ffresh()))
        inner = outcome(f, ffresh(); syssolver = DualChol{Float64}(:qr))
        dst = get(SWAP, dst, dst)
        println(name, " | ", kinds, " | ", m, " ", d, " | ", join((startx, cols, dual, plain), " "), " | ",
            st, " ", it, ", ", dst, " ", dit, ", inside ", inner..., st == dst == inner[1] ? "" : "  <-- status", " | ", round(time() - t, digits = 1))
    catch e
        println(name, " | ERROR ", first(sprint(showerror, e, catch_backtrace()), 1500))
    end
    flush(stdout)
end
