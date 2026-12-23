# all example instances as Hypatia models: foreach_model(f, chunk, nchunks) calls f(name, model)
using LinearAlgebra, SparseArrays, Printf
include(joinpath(ENV["HYP_TREE"], "examples", "Examples.jl"))
const E = Examples
import Hypatia
const S = Hypatia.Solvers
const M = Hypatia.Models
const C = Hypatia.Cones
println(pathof(Hypatia)); println(VERSION, " ", BLAS.get_config())
BLAS.set_num_threads(1)
function build_model(mod, ty, inst)
    if mod == "JuMP"
        ext = length(inst) > 1 ? inst[2] : nothing
        jm = E.setup_model(ty{Float64}, inst[1], ext, (; verbose = false), Hypatia.Optimizer)[1]
        o = E.JuMP.backend(jm).optimizer.model
        while !(o isa Hypatia.Optimizer)
            o = hasproperty(o, :model) ? o.model : o.optimizer
        end
        return o.solver.orig_model
    end
    E.Random.seed!(1)
    return E.build(ty{Float64}(inst[1]...))
end
fresh(m) = M.Model{Float64}(copy(m.c), m.A, copy(m.b), m.G, copy(m.h), deepcopy(m.cones); obj_offset = m.obj_offset)
function foreach_model(f, chunk, nchunks)
    k = 0
    for (mod, exs) in E.get_test_instances(), (ex, (ty, sets)) in exs, (set, insts) in sets, (j, inst) in enumerate(insts)
        set in ("minimal", "fast", "various") || continue
        k += 1
        mod1(k, nchunks) == chunk || continue
        name = "$mod:$ex:$set:$j"
        try
            t = @elapsed m = Base.invokelatest(build_model, mod, ty, inst)
            t > 60 && println("SLOWBUILD $name $t")
            Base.invokelatest(f, name, m)
        catch e
            println("ERR $name ", first(sprint(showerror, e), 300))
        end
        flush(stdout)
    end
end
