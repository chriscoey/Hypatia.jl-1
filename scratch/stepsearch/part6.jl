# instances of the standard set, and rounding-level changes of the step lengths
include(joinpath(@__DIR__, "study.jl"))
root = ENV["REPO"]
include(joinpath(root, "examples/Examples.jl"))
using Main.Examples
wanted = split(ENV["VARIANTS"])
test_insts = Examples.get_test_instances()
insts = Examples.include(joinpath(@__DIR__, "instances.jl"))
for i in parse.(Int, split(ENV["INSTANCES"])), k in parse.(Int, split(ENV["KS"])), (v, opts) in VARIANTS
    v in wanted || continue
    (model_type, example, inst) = insts[i]
    ex_type = first(test_insts[model_type][example]){Float64}
    stepper = make_stepper(Float64, opts; perturb = k)
    try
        r = Examples.run_instance(ex_type, inst...; default_options = (; verbose = false, iter_limit = 400,
                time_limit = 300, stepper), test = false, verbose = false)
        s = stepper.searcher
        log = s.log
        modes = join(["$(count(l -> l.mode == m, log))$m" for m in ("comb", "cent-adj", "cent") if any(l -> l.mode == m, log)], "+")
        @printf("ROW,%d-%s%s,%s,%s,%d,%d,%d,%d,%.3f,%.3f,%.1e,%s,%s\n", i, example, k == 0 ? "" : "-k$k", v, r.status, r.iters,
            s.trials, s.cone_checks, s.exact_checks, maximum(l.d_sum for l in log), maximum(l.d_max for l in log), r.rel_obj_diff,
            isempty(modes) ? "-" : modes, join(s.reasons, " "))
        progress("$i-$example-$k", v, r.status, (; stepper))
        l = last(log)
        println("LAST,$i,$k,$v,$(r.status),alpha=$(l.alpha),floor=$(l.floor),mu=$(l.mu_cand),tau=$(l.tau),kap=$(l.kap),dsum=$(l.d_sum)")
    catch err
        println("ERR,$i,$k,$v,", first(sprint(showerror, err), 200))
    end
    flush(stdout)
end
