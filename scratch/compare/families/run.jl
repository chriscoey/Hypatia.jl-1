# usage: julia run.jl <family file> [tag key=value ...]. Models as people write them, through JuMP
using JuMP, Hypatia, LinearAlgebra, Random
import MathOptInterface as MOI
include(joinpath(@__DIR__, "..", "row.jl"))
struct Fam; name::String; f::Function; exps::Vector; seeds; end
const FAMS = Fam[]
fam(f, name, exps; seeds = 1:2) = push!(FAMS, Fam(name, f, collect(exps), seeds))
include(joinpath(@__DIR__, "fams_$(ARGS[1]).jl"))
const T = Float64
const TAG = length(ARGS) > 1 ? ARGS[2] : ""
const OPTS = (; (Symbol(split(a, "=")[1]) => parse(Float64, split(a, "=")[2]) for a in ARGS[3:end])...)
const TOL = get(OPTS, :tol_rel_opt, 2.0^-26) * get(OPTS, :default_tol_relax, 1.0)
# values of the same models solved in BigFloat
const REF = Dict(Tuple(a[1:3]) => parse(BigFloat, a[4]) for a in (split(l, "|") for l in eachline(joinpath(@__DIR__, "ref.txt"))))
quadle!(m, T, x, f) = @constraint(m, x' * x <= f)
for F in FAMS, e in F.exps, sd in F.seeds
    id = join((ARGS[1], TAG, F.name, e, sd), " ")
    set = isempty(TAG) ? "families" : "options"
    m = GenericModel{T}(() -> Hypatia.Optimizer{T}(; verbose = false, time_limit = 25, OPTS...))
    try
        k = Base.invokelatest(F.f, m, T, e, Xoshiro(1000sd + 7))
        optimize!(m)
        s = unsafe_backend(m).solver
        (p, d) = isnothing(s.measures) ? (NaN, NaN) : (s.primal_obj, s.dual_obj)
        sg = objective_sense(m) == MAX_SENSE ? -1 : 1
        v = k isa Real && isfinite(k) ? sg * big(k) : get(REF, (F.name, string(e), string(sd)), nothing)
        status = string(s.status)
        err = v === nothing ? nothing : errtol(p, d, v, TOL)
        row(set, id, status, s.num_iters, p, d, err, "-")
    catch err
        row(set, id, "ERROR", 0, NaN, NaN, nothing, "-")
        println(id, ": ", first(sprint(showerror, err), 200))
    end
end
