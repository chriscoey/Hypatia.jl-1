# zero columns: structure of every example instance, and whole solves with one group (as
# before), with groups, and with one group per cone; interleaved
using LinearAlgebra, SparseArrays, Printf, Random
(tree, mod, shard, nshards) = (ARGS[1], ARGS[2], parse(Int, ARGS[3]), parse(Int, ARGS[4]))
sets = ["minimal", "fast", "various"]
include(joinpath(tree, "examples", "Examples.jl"))
const E = Examples
import Hypatia
import Hypatia: Cones, Models, Solvers
const C = Cones; const S = Solvers; const T = Float64
println("pathof ", pathof(Hypatia), " threads ", BLAS.get_num_threads(), " julia ", VERSION, " cpu ", Sys.cpu_info()[1].model)
const ARM = Ref(:groups)
# the package's function with a switch
function S.group_cones(GQ2::AbstractMatrix{T}, cone_idxs::Vector{UnitRange{Int}}) where {T <: Real}
    n = size(GQ2, 2)
    ARM[] == :one && return [S.ConeGroup(collect(eachindex(cone_idxs)), collect(1:n), GQ2, cone_idxs)]
    D = Dict{Tuple{Int, Vector{Int}}, Vector{Int}}()
    for (k, idxs) in enumerate(cone_idxs)
        cols = findall(j -> any(!iszero, view(GQ2, idxs, j)), 1:n)
        push!(get!(D, (ARM[] == :single ? k : 0, cols), Int[]), k)
    end
    first_ks = Int[]; groups = S.ConeGroup{T}[]
    for ((_, cols), ks) in D
        q = sum(length, cone_idxs[ks])
        if (q + 25) * abs2(length(cols)) >= q * abs2(n)
            append!(first_ks, ks)
        elseif !isempty(cols)
            rows = reduce(vcat, cone_idxs[ks])
            push!(groups, S.ConeGroup(ks, cols, GQ2[rows, cols], S.stack_idxs(cone_idxs[ks])))
        end
    end
    sort!(groups, by = g -> first(g.cone_idxs)); sort!(first_ks)
    return pushfirst!(groups, S.ConeGroup(first_ks, collect(1:n), GQ2, cone_idxs[first_ks]))
end
function getmodel(ty, inst)
    if mod == "JuMP"
        ext = length(inst) > 1 ? inst[2] : nothing
        mm = E.setup_model(ty{T}, inst[1], ext, (; verbose = false), Hypatia.Optimizer)[1]
        o = E.JuMP.backend(mm).optimizer.model
        while !(o isa Hypatia.Optimizer); o = hasproperty(o, :model) ? o.model : o.optimizer; end
        return o.solver.orig_model
    end
    E.Random.seed!(1); return E.build(ty{T}(inst[1]...))
end
function run1(m, arm)
    ARM[] = arm
    s = S.Solver{T}(; verbose = false, iter_limit = 250, time_limit = 100.0); S.load(s, m); GC.gc(false)
    t = @elapsed S.solve(s)
    return (t, s)
end
c = Ref(0)
for (ex, (ty, ex_insts)) in E.get_test_instances()[mod], set in sets
    haskey(ex_insts, set) || continue
    for (i, inst) in enumerate(ex_insts[set])
        c[] += 1; mod1(c[], nshards) == shard || continue
        try
            m = getmodel(ty, inst); tag = "$mod $ex $set $i"
            (t, s) = run1(deepcopy(m), :groups)
            isdefined(s.syssolver, :cone_groups) || (println("SKIP $tag ", s.status); continue)
            sm = s.model
            G = s.syssolver.GQ2; H = Dict{UInt, Int}()
            for (k, idxs) in enumerate(sm.cone_idxs)
                cols = findall(j -> any(!iszero, view(G, idxs, j)), axes(G, 2))
                id = get!(H, hash(cols), k)
                @printf("K %s k %d %s q %d side %d nz %d same %d\n", tag, k, nameof(typeof(sm.cones[k])), length(idxs), hasproperty(sm.cones[k], :side) ? sm.cones[k].side : 0, length(cols), id)
            end
            ng = length(s.syssolver.cone_groups)
            @printf("I %s n %d cones %d groups %d t %.4f upsys %.4f it %d %s\n", tag, size(G, 2), length(sm.cones), ng, t, s.time_upsys, s.num_iters, s.status)
            ng == 1 && continue
            arms = (:one, :groups, :single)
            R = Dict(a => Any[] for a in arms)
            reps = t < 0.5 ? 5 : t < 6 ? 3 : 1
            foreach(a -> run1(deepcopy(m), a), reps > 1 ? arms : ())
            for r in 1:reps, a in (isodd(r) ? arms : reverse(arms))
                push!(R[a], run1(deepcopy(m), a))
            end
            b(a) = R[a][argmin(first.(R[a]))]
            (t0, s0) = b(:one)
            @printf("Z %s n %d groups %d t %.4f upsys %.4f setup %.4f it %d %s |", tag, size(G, 2), ng, t0, s0.time_upsys, s0.time_loadsys, s0.num_iters, s0.status)
            for a in (:groups, :single)
                (t1, s1) = b(a)
                @printf(" %s %.2fx t %.4f upsys %.4f setup %.4f it %d %s objdiff %.0e |", a, t0 / t1, t1, s1.time_upsys, s1.time_loadsys, s1.num_iters, s1.status, abs(s1.primal_obj - s0.primal_obj) / (1 + abs(s0.primal_obj)))
            end
            println()
        catch err
            println("FAIL $mod $ex $set $i ", sprint(showerror, err)[1:min(end, 200)])
        end
        flush(stdout)
    end
end
