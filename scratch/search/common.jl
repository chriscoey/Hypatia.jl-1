using LinearAlgebra, Random, Printf, SparseArrays
import Hypatia
import Hypatia.Solvers, Hypatia.Cones, Hypatia.Models
println("Hypatia at ", pathof(Hypatia))
const ARM = ENV["ARM"]
const STUDY = Solvers.STUDY
function reset_study(k = 0)
    STUDY.k[] = k
    STUDY.trials[] = STUDY.checks[] = STUDY.exact[] = 0
    empty!(STUDY.steps)
    return
end
# ROW,set,arm,name,k,status,iterations,trials,cone checks,exact distances,fallback steps,objective,error,seconds
function row(set, name, k, status, iters, obj, err, time)
    num_fall = count(s -> s[2] || s[3], STUDY.steps)
    println("ROW,$set,$ARM,$name,$k,$status,$iters,$(STUDY.trials[]),$(STUDY.checks[]),$(STUDY.exact[]),$num_fall,$obj,$err,$(round(time, digits = 3))")
    flush(stdout)
    return
end
