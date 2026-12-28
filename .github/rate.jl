# how often instances do not end as with unchanged data if their data change by rounding. args: names, seed, seconds for each
using Test, LinearAlgebra, SparseArrays, Random, Hypatia, DynamicPolynomials
import Hypatia: Solvers, Cones, Models, PolyUtils
import Hypatia.Cones: Cone
const T = Float64
const (NAMES, SEED, LIMIT) = (split(ARGS[1], ','), parse(Int, ARGS[2]), parse(Float64, ARGS[3]))
include(joinpath(pkgdir(Hypatia), "test", "nativeinstances.jl"))
const MODEL = Ref{Any}(nothing)
function build_solve_check(c::Vector{T}, A, b::Vector{T}, G, h::Vector{T}, cones::Vector{Cone{T}}, tol::Real; obj_offset::T = zero(T), kwargs...)
    MODEL[] = (c, A, b, G, h, cones, obj_offset)
    return error("grabbed")
end
change(rng, M::Union{Array, SparseMatrixCSC}) = (N = float.(copy(M)); v = (N isa Array ? N : N.nzval); v .*= (1 .+ 4 * eps(T) .* (2 .* rand(rng, T, size(v)...) .- 1)); N)
change(rng, M) = M
# ways to handle the equalities; "by hand" eliminates them before the solver sees the model
const HAS_REDUCE = :reduce in fieldnames(Solvers.Solver)
variants = HAS_REDUCE ? ["default" => (;), "SymIndefDense, eliminated" => (; reduce = true, syssolver = Solvers.SymIndefDenseSystemSolver{T}), "SymIndefDense, kept" => (; reduce = false, syssolver = Solvers.SymIndefDenseSystemSolver{T}), "by hand" => (;)] :
    ["default" => (;), "dual form" => (; syssolver = () -> Solvers.QRCholDenseSystemSolver{T}(use_dual_form = true)), "SymIndefDense, kept" => (; syssolver = Solvers.SymIndefDenseSystemSolver{T}), "by hand" => (;)]
function run((c, A, b, G, h, cones, off), kind, opts; verbose = false)
    kw = haskey(opts, :syssolver) ? merge(opts, (; syssolver = opts.syssolver())) : opts
    s = Solvers.Solver{T}(; verbose, kw...)
    if kind == "by hand" # A x = 0 means that all entries of x are equal
        (c, G, A, b) = ([sum(c)], sum(G; dims = 2), zeros(T, 0, 1), T[])
    end
    Solvers.load(s, Models.Model{T}(c, A, b, G, h, cones; obj_offset = off))
    Solvers.solve(s)
    return (string(Solvers.get_status(s)), Solvers.get_num_iters(s))
end
function main()
    try wsosinterpepinormeucl1(T) catch end
    (c, A, b, G, h, cones, off) = MODEL[]
    (same, counts, num) = (Dict(), Dict(k => 0 for (k, _) in variants), 0)
    for (k, o) in variants; same[k] = run(MODEL[], k, o); end
    (rng, t0) = (MersenneTwister(SEED), time())
    while time() - t0 < LIMIT # the same changed data for all variants
        data = (change(rng, c), A, b, change(rng, G), change(rng, h), cones, off)
        num += 1
        for (k, o) in variants; counts[k] += (run(data, k, o)[1] != "Optimal"); end
    end
    for (k, _) in variants
        println("RATE ", ENV["TAG"], " ", VERSION, " ", Sys.CPU_NAME, " ", rpad(k, 26), " same ", same[k][1], " ", same[k][2], " | ", num, " bad ", counts[k], " ", round(100 * counts[k] / num; digits = 2), "%")
    end
    if same["default"][1] != "Optimal"
        println("RATE trace of the unchanged data"); run(MODEL[], "default", (;); verbose = true)
    end
end
main()
