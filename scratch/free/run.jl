# Choices that should change the speed but not the path: the smaller elimination, how the matrix
# is built with few equalities, and how often it is rebuilt. Also two starting points, which do change the path.
# Every variant solves the model that the default solver iterates on (scaled, equalities eliminated).
include(joinpath(@__DIR__, "../../examples/Examples.jl"))
import Hypatia
import Hypatia.Cones
using Main.Examples
using LinearAlgebra, Printf
const S = Hypatia.Solvers
const Models = Hypatia.Models
include("dualpiv.jl") # the smaller elimination inside the system solver
const T = Float64

# take the model from the example instead of solving it
struct Captured <: Exception end
const CAPTURE = Ref(false)
const MODEL = Ref{Any}(nothing)
function S.check_options(solver::S.Solver)
    if CAPTURE[] && isdefined(solver, :orig_model) # also called by the constructor
        MODEL[] = solver.orig_model
        throw(Captured())
    end
    return
end

# the barrier stays on the same vector when s and z are exchanged
const FLIPPED = IdDict{Any, Bool}()
Cones.use_dual_barrier(c::Cones.Nonnegative) = haskey(FLIPPED, c)
Cones.use_dual_barrier(c::Cones.EpiNormEucl) = haskey(FLIPPED, c)
Cones.use_dual_barrier(c::Cones.EpiPerSquare) = haskey(FLIPPED, c)
Cones.use_dual_barrier(c::Cones.PosSemidefTri) = haskey(FLIPPED, c)
function flip(cones)
    for c in cones
        hasfield(typeof(c), :use_dual_barrier) ? (c.use_dual_barrier = !c.use_dual_barrier) :
        (FLIPPED[c] = true)
    end
    return cones
end

# rebuild the system: 1 = every iteration, k = every k-th iteration, 0 = when the corrections
# since the last time cost as many operations as rebuilding
const POLICY = Ref(1)
mutable struct State
    age::Int # iterations since the system was built
    since::Float64 # corrections since then
    fresh::Bool
    steps::Int # all corrections
    builds::Int
    Z::Vector{Vector{T}}
    W::Vector{Vector{T}}
end
const ST = State(0, 0, false, 0, 0, [], [])
function reset_state()
    ST.age = ST.steps = ST.builds = 0
    ST.since = 0
    ST.fresh = false
    empty!(ST.Z)
    empty!(ST.W)
    return
end
# G'HG in the columns of the model with its equalities, then projected with the reflectors of
# the QR of A', instead of from the dense product G Q2
const PROJECT = Ref{Any}(nothing)
function projected_build(ss, solver)
    (G, Q, r, HG, M) = PROJECT[]
    (q, n) = size(G)
    model = solver.model
    fill!(M, 0)
    rows = 0
    for (cone, idxs) in zip(model.cones, model.cone_idxs)
        arr = view(G, idxs, :)
        Cones.use_sqrt_hess_oracles(n, cone) || continue
        prod = view(HG, rows .+ (1:length(idxs)), :)
        rows += length(idxs)
        Cones.use_dual_barrier(cone) ? Cones.inv_sqrt_hess_prod!(prod, arr, cone) : Cones.sqrt_hess_prod!(prod, arr, cone)
    end
    rows > 0 && @views S.outer_prod!(HG[1:rows, :], M, true, false)
    for (cone, idxs) in zip(model.cones, model.cone_idxs)
        Cones.use_sqrt_hess_oracles(n, cone) && continue
        arr = view(G, idxs, :)
        prod = view(HG, idxs, :)
        S.block_hess_prod!(prod, arr, cone)
        mul!(M, arr', prod, true, true)
    end
    LinearAlgebra.copytri!(M, 'U')
    lmul!(Q', M)
    rmul!(M, Q)
    @views copyto!(ss.lhs_sub.data, M[(r + 1):n, (r + 1):n])
    solver.time_upfact += @elapsed ss.fact = S.posdef_fact_copy!(ss.lhs_sub_fact, ss.lhs_sub)
    return
end
function build(ss, solver)
    if !isempty(ss.Q2div)
        isnothing(PROJECT[]) ? S.update_lhs_fact(ss, solver) : projected_build(ss, solver)
    end
    ST.builds += 1
    ST.age = 0
    ST.since = 0
    ST.fresh = true
    return
end
function solve_const(ss, solver)
    model = solver.model
    for (k, cone_k) in enumerate(model.cones)
        @views S.block_hess_prod!(ss.rhs_const.z_views[k], model.h[model.cone_idxs[k]], cone_k)
    end
    S.solve_subsystem3(ss, solver, ss.sol_const, ss.rhs_const)
    empty!(ST.Z)
    empty!(ST.W)
    return
end
function S.update_lhs(ss::S.QRCholDenseSystemSolver{R}, solver::S.Solver{R}) where {R <: Real}
    (m, q) = (solver.model.n - solver.model.p, solver.model.q)
    rebuild_cost = (q * m^2 + m^3 / 3) / (8 * q * m + 2 * m^2)
    ST.age += 1
    ST.fresh = false
    if ST.builds == 0 || (POLICY[] > 0 ? ST.age >= POLICY[] : ST.since >= rebuild_cost)
        build(ss, solver)
    end
    solve_const(ss, solver)
    return ss
end

# as in the package
function original_directions(stepper, solver)
    dir = stepper.dir
    best = stepper.refinement.best
    S.solve_system(solver.syssolver, solver, dir, stepper.rhs)
    copyto!(best, dir.vec)
    res_norm = S.update_residual(stepper, solver)
    if isnan(res_norm)
        solver.status = S.NumericalFailure
        return false
    end
    is_slow = false
    while res_norm > solver.res_norm_cutoff && !is_slow
        S.refine_direction(stepper, solver)
        res_norm_new = S.update_residual(stepper, solver)
        if !(res_norm_new < res_norm)
            copyto!(dir.vec, best)
            break
        end
        copyto!(best, dir.vec)
        is_slow = (res_norm_new > res_norm / 10)
        res_norm = res_norm_new
    end
    solver.worst_dir_res = max(solver.worst_dir_res, res_norm)
    return true
end
# corrections by the same method, but kept for all directions of the iteration, which have the
# same matrix; the system is rebuilt if they do not reach the cutoff
const MAX_CORRECTIONS = 60
function kept_directions(stepper, solver)
    (dir, temp, rhs, ss) = (stepper.dir, stepper.temp, stepper.rhs, solver.syssolver)
    res_norm = T(NaN)
    while true
        S.solve_system(ss, solver, dir, rhs)
        S.apply_lhs(stepper, solver)
        sol = copy(dir.vec)
        res = rhs.vec - temp.vec
        for (z, w) in zip(ST.Z, ST.W)
            a = dot(w, res)
            axpy!(a, z, sol)
            axpy!(-a, w, res)
        end
        res_norm = norm(res, Inf)
        last_norm = res_norm
        here = 0
        while res_norm > solver.res_norm_cutoff && length(ST.W) < MAX_CORRECTIONS
            copyto!(temp.vec, res)
            S.solve_system(ss, solver, dir, temp)
            S.apply_lhs(stepper, solver)
            (z, w) = (copy(dir.vec), copy(temp.vec))
            for _ in 1:2, i in eachindex(ST.W)
                a = dot(ST.W[i], w)
                axpy!(-a, ST.W[i], w)
                axpy!(-a, ST.Z[i], z)
            end
            n = norm(w)
            (isfinite(n) && n > 0) || break
            z ./= n
            w ./= n
            push!(ST.Z, z)
            push!(ST.W, w)
            a = dot(w, res)
            axpy!(a, z, sol)
            axpy!(-a, w, res)
            res_norm = norm(res, Inf)
            here += 1
            ST.steps += 1
            ST.since += 1
            if here % 5 == 0
                ST.fresh && res_norm > last_norm / 10 && break
                last_norm = res_norm
            end
        end
        copyto!(dir.vec, sol)
        (ST.fresh || res_norm <= solver.res_norm_cutoff) && break
        build(ss, solver)
        solve_const(ss, solver)
    end
    if isnan(res_norm)
        solver.status = S.NumericalFailure
        return false
    end
    solver.worst_dir_res = max(solver.worst_dir_res, res_norm)
    return true
end
const KEPT = Ref(false)
function S.get_directions(stepper::S.Stepper{R}, solver::S.Solver{R}) where {R <: Real}
    return KEPT[] ? kept_directions(stepper, solver) : original_directions(stepper, solver)
end

new_solver(; options...) = S.Solver{T}(; verbose = false, time_limit = 2400, options...)
model_of(c, G, h, cones) = Models.Model{T}(c, zeros(T, 0, length(c)), T[], G, h, cones)

# the scaled model without equalities on which the default solver iterates
function reduced(o)
    solver = new_solver()
    S.load(solver, Models.Model{T}(o.c, o.A, o.b, o.G, o.h, deepcopy(o.cones)))
    solver.config = S.resolve_options(solver)
    S.setup_solver(solver)
    S.setup_loaded(solver)
    m = solver.model
    iszero(m.p) || error("equalities left")
    G = Matrix{T}(m.G)
    project = nothing
    if !isnothing(solver.reduction)
        Gs = Matrix{T}(o.G) ./ solver.h_scale ./ solver.c_scale'
        Q = solver.Ap_fact.Q
        r = o.n - length(m.c)
        GQ = rmul!(copy(Gs), Q)
        if norm(GQ[:, (r + 1):end] - G) <= 1e-9 * norm(G)
            project = (Gs, Q, r, zeros(T, size(Gs)), zeros(T, o.n, o.n))
        else
            println("# not projected: ", size(GQ), " ", size(G))
        end
    end
    return (copy(m.c), G, copy(m.h)), project
end

min_norm_z(F, c, q) = F.Q * [F.R' \ -c; zeros(T, q - length(c))]
function dual_qr(c, G, h)
    (q, m) = size(G)
    F = qr(G)
    N = F.Q * [zeros(T, m, q - m); Matrix{T}(I, q - m, q - m)]
    return (N' * h, -N, min_norm_z(F, c, q))
end
function dual_lu(c, G, h) # as many unit columns as possible
    (q, m) = size(G)
    F = lu(G)
    (L1, L2) = (UnitLowerTriangular(F.L[1:m, 1:m]), F.L[(m + 1):q, 1:m])
    N = zeros(T, q, q - m)
    N[F.p, :] = [-(L1' \ L2'); Matrix{T}(I, q - m, q - m)]
    z = zeros(T, q)
    z[F.p[1:m]] = L1' \ (UpperTriangular(F.U)' \ -c)
    return (N' * h, -N, z)
end

# starting scale of each cone from the least squares slack and dual point
function start_scale(c, G, h, cones, global_scale::Bool)
    (q, m) = size(G)
    F = qr(G)
    s = h - G * (F \ h)
    z = min_norm_z(F, c, q)
    (a, b) = (norm(s), norm(z)) ./ sqrt(q)
    (a > 1e-8 && b > 1e-8) || return nothing
    d = ones(T, q)
    idx = 0
    for cone in cones
        idxs = (idx + 1):(idx + Cones.dimension(cone))
        idx = last(idxs)
        if cone isa Cones.Nonnegative
            @views @. d[idxs] = sqrt((abs(s[idxs]) + a) / (abs(z[idxs]) + b))
        else
            k = sqrt(length(idxs))
            @views d[idxs] .= sqrt((norm(s[idxs]) / k + a) / (norm(z[idxs]) / k + b))
        end
    end
    w = global_scale ? sqrt(a * b) : one(T)
    return (c ./ w, G ./ d, h ./ d ./ w), w^2
end

function run(inst, label, data, cones; policy = 1, kept = false, build_time = 0.0, factor = 1.0, project = nothing, syssolver = nothing)
    (POLICY[], KEPT[], PROJECT[]) = (policy, kept, project)
    local solver
    for limit in (2, 1000)
        reset_state()
        extra = isnothing(syssolver) ? (;) : (; syssolver = syssolver())
        solver = new_solver(; rescale = false, iter_limit = limit, extra...)
        S.load(solver, model_of(data..., deepcopy(cones)))
        label[1] == 'd' && flip(solver.orig_model.cones)
        GC.gc()
        S.solve(solver)
        empty!(FLIPPED)
    end
    t = solver
    setup = t.time_rescale + t.time_initx + t.time_inity + t.time_loadsys
    @printf("%d,%s,%s,%d,%.8e,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%d,%d,%.3f\n", inst, label, t.status, t.num_iters,
        t.primal_obj * factor, t.solve_time, setup, t.time_upsys - t.time_upfact, t.time_upfact,
        t.time_uprhs + t.time_getdir, t.time_search, ST.steps, ST.builds, build_time)
    flush(stdout)
    return
end

test_insts = Examples.get_test_instances()
insts = Examples.include(joinpath(@__DIR__, "../../benchmarks/standard/instances.jl"))
println("inst,variant,status,iters,obj,time,setup,form,factorize,directions,search,corrections,builds,build_time")
for i in parse.(Int, split(ENV["INSTANCES"]))
    (model_type, example, inst) = insts[i]
    ex_type = first(test_insts[model_type][example]){T}
    MODEL[] = nothing
    CAPTURE[] = true
    try
        Examples.run_instance(ex_type, inst...; default_options = (; verbose = false), test = false, verbose = false)
    catch e
        e isa Captured || println("# $i ", first(sprint(showerror, e), 300))
    end
    CAPTURE[] = false
    isnothing(MODEL[]) && (println("# $i no model"); continue)
    o = MODEL[]
    cones = deepcopy(o.cones)
    function attempt(f, label)
        try
            f()
        catch e
            println("# $i $label ", first(sprint(showerror, e, catch_backtrace()), 900))
        end
        flush(stdout)
        return
    end
    (data, project) = (nothing, nothing)
    attempt("reduce") do
        (data, project) = reduced(o)
    end
    isnothing(data) && continue
    (q, m) = size(data[2])
    println("# $i $example m $m d $(q - m) q $q")
    attempt(() -> run(i, "base", data, cones), "base")
    attempt(() -> run(i, "every2", data, cones, policy = 2, kept = true), "every2")
    isnothing(project) || attempt(() -> run(i, "project", data, cones; project), "project")
    if q - m < m
        attempt(() -> run(i, "inside-qr", data, cones, syssolver = () -> DualChol{T}(:qr)), "inside-qr")
        attempt(() -> run(i, "inside-piv", data, cones, syssolver = () -> DualPiv{T}()), "inside-piv")
        q > m && attempt("dual-qr") do
            t = @elapsed d = dual_qr(data...)
            run(i, "dual-qr", d, cones, build_time = t)
        end
    end
    for (label, g) in (("start", false), ("start-global", true))
        attempt(label) do
            r = start_scale(data..., cones, g)
            isnothing(r) || run(i, label, r[1], cones, factor = r[2])
        end
    end
end
