# compare forms of the sparse symmetric system solver with a factorization that pivots
# env: VARIANT = before | after
using Test
import LinearAlgebra, Hypatia
LinearAlgebra.BLAS.set_num_threads(1)
const S = Hypatia.Solvers
const T = Float64
const VARIANT = ENV["VARIANT"]
if get(ENV, "CACHE", "pardiso") == "pardiso"
    @eval import Pardiso
    const Cache = Base.get_extension(Hypatia, :PardisoExt).PardisoSymCache
else
    const Cache = Hypatia.CHOLMODSymCache{Float64}
end
if VARIANT == "before"
    @eval Hypatia.diag_min(::$Cache) = sqrt(eps())
    @eval S diag_shifts(triplets, num_data::Int, dim::Int, shift::T) where {T <: Real} = fill(shift, dim)
    @eval S shift_diag!(::SparseMatrixCSC{T}, ::Vector{T}, cone_blocks) where {T} = nothing
    @eval S function solve_s(sys::SymIndefSparseSystemSolver, model::Models.Model, sol::Point, rhs::Point)
        @. sol.s = model.h * sol.tau[] - rhs.z
        mul!(sol.s, model.G, sol.x, -1, true)
        return
    end
end
println("RES # shift ", Hypatia.diag_min(Cache()))
include(joinpath(pkgdir(Hypatia), "examples", "Examples.jl"))
const NAMES = split(get(ENV, "EXAMPLES", "classicalquantum densityest discretemaxlikelihood experimentdesign lotkavolterra maxvolume norminf portfolio robustgeomprog signomialmin sparselmi matrixcompletion"))
list = Any[]
for (mod, insts) in Examples.get_test_instances(), (ex, (type, sets)) in insts
    string(ex) in NAMES && string(mod) == "JuMP" || continue
    for set in ("minimal", "fast"), inst in get(sets, set, [])
        x = (ex, type{T}, filter(a -> !(a isa NamedTuple), collect(Any, inst)))
        x in list || push!(list, x)
    end
end
for k in 2:5
    pushfirst!(list, ("lotkavolterra", Examples.LotkaVolterraJuMP{T}, Any[(k,), :SOCExpPSD]))
end
limit = parse(Int, get(ENV, "MAXN", "1000"))
t0 = time()
for (i, (ex, type, inst)) in enumerate(first(list, limit))
    time() - t0 > 1000 && break
    opts = (; verbose = false, time_limit = 40, iter_limit = 200, syssolver = S.SymIndefSparseSystemSolver{T}(fact_cache = Cache()))
    r = try
        Examples.run_instance(type, inst...; default_options = opts, test = false, verbose = false)
    catch e
        first(sprint(showerror, e), 80)
    end
    println("RES ", i, " ", ex, " ", replace(join(inst, " "), "Main.Examples." => "") |> x -> replace(x, " " => ""), " | ", r isa String ? replace(r, "\n" => " ") : join([r.status, r.iters, r.n, r.p, r.q, r.x_viol, r.z_viol], " "))
    flush(stdout)
end
