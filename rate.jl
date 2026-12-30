# args: seed seconds. a native instance with the default options, data unchanged and changed by at most 4 eps
using Test, LinearAlgebra, SparseArrays, Random, Printf, Hypatia
import Hypatia: Solvers, Cones, Models, PolyUtils
const T0 = time();
const T = Float64;
include(joinpath(pkgdir(Hypatia), "test", "nativeinstances.jl"))
const MODEL = Ref{Any}(nothing)
function build_solve_check(c::Vector{T}, A, b::Vector{T}, G, h::Vector{T}, cones::Vector{Cone{T}}, tol::Real; kwargs...) where {T <: Float64}
    MODEL[] = (c, A, b, G, h, cones)
    return error("grabbed")
end
rng = MersenneTwister(parse(Int, ARGS[1]));
pert(M) = M .* (1 .+ 4 * eps(T) .* (2 .* rand(rng, T, size(M)...) .- 1))
println("# ", VERSION, " ", pkgdir(Hypatia))
for name in (wsosinterpepinormeucl1, wsosinterpepinormeucl2, wsosinterpepinormone1)
    try
        name(T)
    catch
    end
    (c, A, b, G, h, cones) = MODEL[]
    function run(c, G, h)
        s = Solvers.Solver{T}(; verbose = false)
        Solvers.load(s, Models.Model{T}(c, A, b, G, h, cones))
        Solvers.solve(s)
        return (string(Solvers.get_status(s)), Solvers.get_num_iters(s))
    end
    println(name, " unchanged ", run(c, G, h))
    count = Dict{String, Int}()
    t = time()
    while time() - t < parse(Int, ARGS[2]) / 3
        r = first(run(pert(c), pert(Matrix{T}(G)), pert(h)))
        count[r] = get(count, r, 0) + 1
    end
    println(name, " ", sort(collect(count)))
end
