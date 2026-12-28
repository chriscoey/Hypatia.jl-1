# how often one instance does not end with Optimal if its data change by rounding. args: name, seed, seconds
using Test, LinearAlgebra, SparseArrays, Random, Hypatia, DynamicPolynomials
import Hypatia: Solvers, Cones, Models, PolyUtils
import Hypatia.Cones: Cone
const T = Float64
const (NAME, SEED, LIMIT) = (ARGS[1], parse(Int, ARGS[2]), parse(Float64, ARGS[3]))
include(joinpath(pkgdir(Hypatia), "test", "nativeinstances.jl"))
const MODEL = Ref{Any}(nothing)
function build_solve_check(c::Vector{T}, A, b::Vector{T}, G, h::Vector{T}, cones::Vector{Cone{T}}, tol::Real; obj_offset::T = zero(T), kwargs...)
    MODEL[] = (c, A, b, G, h, cones, obj_offset)
    return error("grabbed")
end
try getfield(Main, Symbol(NAME))(T) catch end
const (c, A, b, G, h, cones, off) = MODEL[]
change(rng, M) = float.(copy(M)) .* (1 .+ 4 * eps(T) .* (2 .* rand(rng, T, size(M)...) .- 1))
function run(c, G, h)
    s = Solvers.Solver{T}(; verbose = false)
    Solvers.load(s, Models.Model{T}(c, A, b, G, h, cones; obj_offset = off))
    Solvers.solve(s)
    return (string(Solvers.get_status(s)), Solvers.get_num_iters(s))
end
rng = MersenneTwister(SEED)
first_run = run(c, G, h)
(counts, iters, num, t0) = (Dict{String, Int}(), 0, 0, time())
while time() - t0 < LIMIT
    (st, it) = run(change(rng, c), change(rng, G), change(rng, h))
    counts[st] = get(counts, st, 0) + 1
    global iters += it
    global num += 1
end
println("RATE ", ENV["SHA"][1:8], " ", VERSION, " ", Sys.CPU_NAME, " same data: ", first_run, " | changed data: ", num, " solves, ", sort(collect(counts)), " iterations ", round(iters / num; digits = 2))
