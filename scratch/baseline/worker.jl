# usage: julia --project=ENV worker.jl MODELDIR FAMILY WARM...   (FAMILY: hypatia or other)
# reads "lib name config" lines from stdin and prints one ROW line (tab separated key=value) for each
using LinearAlgebra, SparseArrays, Printf
import JuMP
const MOI = JuMP.MOI
const MODELDIR = ARGS[1]
const FAMILY = ARGS[2]
BLAS.set_num_threads(1)
if FAMILY == "hypatia"
    import Hypatia
else
    import Clarabel, ECOS
end
include("accuracy.jl")

const LIMIT = 120.0

path(lib, name) = joinpath(MODELDIR, lib == "cblib" ? "$name.cbf.gz" : "$name.dat-s")

# the file as an MOI model, without integer constraints
function read_model(lib, name)
    file = JuMP.backend(JuMP.read_from_file(path(lib, name)))
    src = MOI.Utilities.UniversalFallback(MOI.Utilities.Model{Float64}())
    MOI.copy_to(src, file)
    for S in (MOI.Integer, MOI.ZeroOne)
        cis = MOI.get(src, MOI.ListOfConstraintIndices{MOI.VariableIndex, S}())
        isempty(cis) || MOI.delete(src, cis)
    end
    # as affine constraints, so that every solver's wrapper returns their duals
    for ci in MOI.get(src, MOI.ListOfConstraintIndices{MOI.VectorOfVariables, MOI.Zeros}())
        f = MOI.get(src, MOI.ConstraintFunction(), ci)
        set = MOI.get(src, MOI.ConstraintSet(), ci)
        MOI.delete(src, ci)
        MOI.add_constraint(src, convert(MOI.VectorAffineFunction{Float64}, f), set)
    end
    return src
end

function factory(config, iter_limit)
    if FAMILY == "hypatia"
        sparse = startswith(config, "hs")
        tols = endswith(config, "8") ?
            (; tol_feas = 1e-8, tol_rel_opt = 1e-8, tol_abs_opt = 1e-8, tol_infeas = 1e-8) : (;)
        return () -> Hypatia.Optimizer{Float64}(;
            iter_limit = something(iter_limit, 1000),
            time_limit = LIMIT,
            (sparse ? (; syssolver = Hypatia.Solvers.SymIndefSparseSystemSolver{Float64}()) : (;))...,
            tols...,
        )
    elseif config == "clarabel"
        return MOI.OptimizerWithAttributes(
            Clarabel.Optimizer{Float64},
            "max_threads" => 1,
            "time_limit" => LIMIT,
            "max_iter" => something(iter_limit, 1000),
        )
    end
    return isnothing(iter_limit) ? ECOS.Optimizer : MOI.OptimizerWithAttributes(ECOS.Optimizer, "maxit" => iter_limit)
end

function raw_optimizer(o)
    while true
        if o isa MOI.Bridges.AbstractBridgeOptimizer
            o = o.model
        elseif o isa MOI.Utilities.CachingOptimizer
            o = o.optimizer
        else
            return o
        end
    end
end

clean(s) = first(replace(string(s), r"\s+" => " "), 200)

function timers(opt)
    out = Pair{String, Any}[]
    try
        r = raw_optimizer(opt)
        if FAMILY == "hypatia"
            s = r.solver
            for f in (:rescale, :initx, :inity, :loadsys, :upsys, :upfact, :uprhs, :getdir, :search)
                push!(out, "t_$f" => getfield(s, Symbol(:time_, f)))
            end
            push!(out, "status_raw" => string(s.status))
            m = s.orig_model
            push!(out, "n" => m.n, "p" => m.p, "q" => m.q)
        elseif r isa Clarabel.Optimizer
            to = r.solver.timers
            sec(t) = Clarabel.TimerOutputs.time(t) / 1e9
            push!(out, "t_setup" => sec(to["setup!"]))
            ip = to["solve!"]["IP iteration"]
            for (k, key) in (("t_scale", "scale cones"), ("t_kktupdate", "kkt update"), ("t_kktsolve", "kkt solve"))
                haskey(ip, key) && push!(out, k => sec(ip[key]))
            end
        end
    catch e
        push!(out, "timer_error" => clean(sprint(showerror, e)))
    end
    return out
end

function get_or(f, default)
    try
        return f()
    catch
        return default
    end
end

function solve(src, config; iter_limit = nothing)
    opt = MOI.instantiate(factory(config, iter_limit); with_bridge_type = Float64, with_cache_type = Float64)
    MOI.set(opt, MOI.Silent(), true)
    t_copy = @elapsed idx = MOI.copy_to(opt, src)
    cache = opt isa MOI.Bridges.AbstractBridgeOptimizer ? opt.model : opt
    # ECOS has no copy_to, its wrapper takes the whole model in optimize!
    t_attach = config == "ecos" ? 0.0 : @elapsed MOI.Utilities.attach_optimizer(cache)
    t_opt = @elapsed MOI.optimize!(opt)
    return (opt, idx, t_copy, t_attach, t_opt)
end

function row(lib, name, config, src)
    (opt, idx, t_copy, t_attach, t_opt) = solve(src, config)
    out = Pair{String, Any}[
        "status" => string(MOI.get(opt, MOI.TerminationStatus())),
        "raw" => clean(get_or(() -> MOI.get(opt, MOI.RawStatusString()), "")),
        "iters" => get_or(() -> Int(MOI.get(opt, MOI.BarrierIterations())), -1),
        "own" => get_or(() -> MOI.get(opt, MOI.SolveTimeSec()), NaN),
        "t_copy" => t_copy,
        "t_attach" => t_attach,
        "t_opt" => t_opt,
    ]
    append!(out, timers(opt))
    t_acc = @elapsed try
        append!(out, accuracy(src, opt, idx))
    catch e
        push!(out, "acc_error" => clean(sprint(showerror, e)))
    end
    push!(out, "t_acc" => t_acc)
    return out
end

emit(tag, lib, name, config, out) =
    (println(join([tag, lib, name, config, ("$k=$v" for (k, v) in out)...], '\t')); flush(stdout))

const CONFIGS = FAMILY == "hypatia" ? ["hd8", "hs8", "hddef", "hsdef"] : ["clarabel", "ecos"]

# compile on small models of each combination of cones
for spec in ARGS[3:end]
    (lib, name, cones) = split(spec, ':')
    for config in CONFIGS
        config == "ecos" && occursin(r"PosSemidef|Power", cones) && continue
        try
            src = read_model(lib, name)
            row(lib, name, config, src)
        catch e
            println(stderr, "warm $name $config: ", clean(sprint(showerror, e)))
        end
    end
end
println("READY"); flush(stdout)

const LAST = Ref{Any}((nothing, nothing))
for line in eachline(stdin)
    (lib, name, config) = String.(split(line))
    out = try
        if LAST[][1] != name
            LAST[] = (nothing, nothing)
            t_read = @elapsed src = read_model(lib, name)
            LAST[] = (name, src)
        end
        src = LAST[][2]
        GC.gc()
        r = row(lib, name, config, src)
        push!(r, "rss_gb" => round(Sys.maxrss() / 2^30, digits = 1))
    catch e
        Pair{String, Any}["status" => "ERROR", "raw" => clean(sprint(showerror, e))]
    end
    emit("ROW", lib, name, config, out)
end
