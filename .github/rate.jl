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
function run((c, A, b, G, h, cones, off))
    s = Solvers.Solver{T}(; verbose = false)
    Solvers.load(s, Models.Model{T}(c, A, b, G, h, cones; obj_offset = off))
    Solvers.solve(s)
    return (string(Solvers.get_status(s)), Solvers.get_num_iters(s))
end
function rate(name)
    MODEL[] = nothing
    try getfield(Main, Symbol(name))(T) catch end
    isnothing(MODEL[]) && return println("RATE ", name, " no model")
    (c, A, b, G, h, cones, off) = MODEL[]
    rng = MersenneTwister(SEED)
    same = run(MODEL[])
    (counts, iters, num, t0) = (Dict{String, Int}(), 0, 0, time())
    while time() - t0 < LIMIT * (name == "wsosinterpepinormeucl1" ? 4 : 1)
        (st, it) = run((change(rng, c), A, b, change(rng, G), change(rng, h), cones, off))
        counts[st] = get(counts, st, 0) + 1
        iters += it
        num += 1
    end
    return println("RATE ", ENV["TAG"], " ", VERSION, " ", Sys.CPU_NAME, " ", name, " same ", same[1], " ", same[2], " | ", num, " ", join(("$k=$v" for (k, v) in sort(collect(counts))), " "), " iters ", round(iters / num; digits = 2))
end
foreach(rate, NAMES)
