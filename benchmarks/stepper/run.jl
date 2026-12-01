#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
run stepper benchmarks
see stepper/README.md
=#

module LadderBenchmark
using LinearAlgebra, Random, SHA
import CSV, DataFrames, DoubleFloats, Hypatia
const C = Hypatia.Cones
const S = Hypatia.Solvers
const root = normpath(joinpath(@__DIR__,"../.."))
include(joinpath(root,"examples","Examples.jl"))
const configs = string.([0:7; "fifth"; "transport"; "exact"])
const reals = Dict("Float64"=>Float64,"Double64"=>DoubleFloats.Double64)
const cblib_names = split("expdesign_D_8_4 port_12_9_3_a_1 tls4 ck_n25_m10_o1_1 rsyn0805h 2x3_3bars HMCR-n20-m400 classical_20_0 achtziger_stolpe06-6.1flowc LogExpCR-n100-m400")
function cases()
    jobs = NamedTuple[]
    for mod in Examples.model_types, ex in Examples.model_type_examples(mod)
        if ex == "CBLIB"
            for name in cblib_names
                push!(jobs,(;id="CBLIB/$name",typ=Examples.CBLIBJuMP{Float64},args=((name,),)))
            end
            continue
        end
        typ,sets = Examples.get_test_instances(mod,ex)
        for (i,args) in enumerate(get(sets,"various",[]))
            push!(jobs,(;id="$mod/$ex/$i",typ=typ{Float64},args))
        end
    end
    return jobs
end
function build(j)
    Random.seed!(1)
    if j.typ <: Examples.ExampleInstanceNative
        return Examples.build(j.typ(j.args[1]...)),1
    end
    ext = get(j.args,2,nothing)
    model,_ = Examples.setup_model(j.typ,j.args[1],ext,(;verbose=false),Hypatia.Optimizer)
    sign = Examples.JuMP.objective_sense(model)==Examples.MOI.MAX_SENSE ? -1 : 1
    return Examples.JuMP.unsafe_backend(model).solver.orig_model,sign
end
# Rebuild a Float64 native model at precision T from its data; the barriers keep their dual flags.
rk(T,c) = typeof(c).parameters[2] <: Complex ? Complex{T} : T
wrap(c) = Base.typename(typeof(c)).wrapper
promotecone(T,c) = error("no $T promotion for $(typeof(c))")
promotecone(T,c::Union{C.Nonnegative,C.EpiNormEucl,C.EpiPerSquare}) = wrap(c){T}(c.dim)
promotecone(T,c::Union{C.EpiRelEntropy,C.HypoGeoMean,C.HypoPerLog,C.DoublyNonnegativeTri}) =
    wrap(c){T}(c.dim;use_dual=c.use_dual_barrier)
promotecone(T,c::C.PosSemidefTri) = wrap(c){T,rk(T,c)}(c.dim)
promotecone(T,c::Union{C.EpiNormInf,C.EpiNormSpectralTri}) = wrap(c){T,rk(T,c)}(c.dim;use_dual=c.use_dual_barrier)
promotecone(T,c::Union{C.EpiNormSpectral,C.MatrixEpiPerSquare}) =
    wrap(c){T,rk(T,c)}(c.d1,c.d2;use_dual=c.use_dual_barrier)
promotecone(T,c::C.GeneralizedPower) = C.GeneralizedPower{T}(T.(c.α),c.n;use_dual=c.use_dual_barrier)
# The sparse LinMatrixIneq oracles need CHOLMOD, which has no Double64 method, so the dense path is used.
promotecone(T,c::C.LinMatrixIneq) = C.LinMatrixIneq{T,rk(T,c)}(
    [Matrix(rk(T,c).(A)) for A in (c.is_sparse ? c.sparseAs : c.denseAs)];use_dual=c.use_dual_barrier)
promotecone(T,c::C.WSOSInterpNonnegative) =
    C.WSOSInterpNonnegative{T,rk(T,c)}(c.dim,[rk(T,c).(P) for P in c.Ps];use_dual=!c.use_dual_barrier)
promotecone(T,c::Union{C.WSOSInterpPosSemidefTri,C.WSOSInterpEpiNormEucl}) =
    wrap(c){T}(c.R,c.U,[T.(P) for P in c.Ps];use_dual=!c.use_dual_barrier)
function promotemodel(T,m)
    T===Float64 && return m
    cv(A) = A isa UniformScaling ? UniformScaling(T(A.λ)) : T.(A)
    return Hypatia.Models.Model{T}(T.(m.c),cv(m.A),T.(m.b),cv(m.G),T.(m.h),
        C.Cone{T}[promotecone(T,c) for c in m.cones];obj_offset=T(m.obj_offset))
end
function options(args)
    o = Dict("configs"=>join(configs,","),"tolerances"=>"default,1e-10",
        "output"=>"ladder.csv","shard"=>"1/1","cblib"=>get(ENV,"HYPATIA_CBLIB_DIR",""),
        "instances"=>"","time-limit"=>"","real"=>"Float64")
    flags = Set{String}()
    i = 1
    while i<=length(args)
        key = args[i]
        if key in ("--list","--counts-only")
            push!(flags,key)
        else
            startswith(key,"--") && haskey(o,key[3:end]) && i<length(args) ||
                error("unknown option or missing value: $key")
            i+=1; o[key[3:end]]=args[i]
        end
        i+=1
    end
    return o,flags
end
function stepper(T,id,profile)
    o = S.ladder_rung(id)
    return S.CombinedStepper{T}(;profile_ladder=profile,
        (k=>getproperty(o,k) for k in fieldnames(typeof(o)))...)
end
function digest()
    # Hash the inputs as checked out, including uncommitted edits and example data.
    # Ignore generated manifests, CSV results, local scripts and unrelated files.
    names = split(read(`git -C $root ls-files -z -- Project.toml src ext examples benchmarks/stepper/run.jl`, String), '\0'; keepempty=false)
    hashes = [name * ":" * bytes2hex(sha256(read(joinpath(root,name)))) for name in names]
    return bytes2hex(sha256(join(hashes,"\n")))
end
# Float64 options are the reference: other precisions get the same tolerance values, not their own eps-based defaults.
const real_options = (:tol_feas,:tol_rel_opt,:tol_abs_opt,:tol_infeas,:tol_tau_infeas,:tol_illposed,
    :tol_slow,:near_factor,:init_tol_qr,:tol_inconsistent)
function newsolver(T,st,custom,opts)
    ref=S.Solver{Float64}(;custom...,verbose=false,opts...)
    same=T===Float64 ? opts : merge(opts,(; (f=>T(getproperty(ref,f)) for f in real_options)...))
    return S.Solver{T}(;custom...,stepper=st,verbose=false,same...)
end
function runone(T,j,id,tol,profile,m,sign,build_error,time_limit="")
    st=stepper(T,id,profile)
    m===nothing && return (;status="BuildError",iterations=missing,solve_s=missing,setup_s=missing,
        corrector_s=missing,division_s=missing,objective=missing,cones="",detail=build_error)
    cones=join(sort!(unique(string(nameof(typeof(c))) for c in m.cones)),"+")
    opts=tol=="default" ? (;) : (;tol_feas=1e-10,tol_rel_opt=1e-10,tol_abs_opt=1e-10)
    isempty(time_limit) || (opts=(;opts...,time_limit=parse(Float64,time_limit)))
    # Preserve structural solver options; the two requested tolerance policies take precedence.
    custom=last(j.args) isa NamedTuple ? last(j.args) : (;)
    custom=(; (k=>v for (k,v) in pairs(custom) if !startswith(string(k),"tol_") && k!=:default_tol_relax)...)
    slv=newsolver(T,st,custom,opts)
    start = UInt64(0)
    try
        S.load(slv,deepcopy(m))
        profile && (start=time_ns())
        S.solve(slv)
        status=string(slv.status)
        obj=sign*Float64(S.get_primal_obj(slv))
        detail=slv.status in (S.NumericalFailure,S.NearOptimal,S.SlowProgress) ? st.ladder_stage : ""
        return (;status,iterations=slv.num_iters,solve_s=profile ? slv.solve_time : missing,
            setup_s=profile ? st.setup_time : missing,corrector_s=profile ? st.corrector_time-st.division_time : missing,
            division_s=profile ? st.division_time : missing,objective=obj,cones,detail)
    catch err
        err isa InterruptException && rethrow()
        return (;status="Error",iterations=slv.num_iters,
            solve_s=profile && !iszero(start) ? (time_ns()-start)*1e-9 : missing,
            setup_s=profile ? st.setup_time : missing,
            corrector_s=profile ? st.corrector_time-st.division_time : missing,
            division_s=profile ? st.division_time : missing,objective=missing,cones,
            detail=st.ladder_stage*" "*sprint(showerror,err))
    end
end
function main(args=ARGS)
    Threads.nthreads()==1 || error("start Julia with -t1")
    BLAS.set_num_threads(1)
    realpath(dirname(dirname(pathof(Hypatia))))==realpath(root) || error("instantiate the checkout environment")
    o,flags=options(args)
    jobs=cases()
    if "--list" in flags
        foreach(j->println(j.id,"\t",j.args),jobs); return
    end
    ids=unique(split(o["configs"],",")); all(in(configs),ids) || error("unknown configuration")
    tols=unique(split(o["tolerances"],",")); all(in(["default","1e-10"]),tols) || error("unknown tolerance")
    haskey(reals,o["real"]) || error("unknown real type")
    T=reals[o["real"]]
    part,total=parse.(Int,split(o["shard"],"/")); 1<=part<=total || error("invalid shard")
    if !isempty(o["instances"])
        wanted=split(o["instances"],","); all(in(getproperty.(jobs,:id)),wanted) || error("unknown instance")
        filter!(j->j.id in wanted,jobs)
    end
    jobs=jobs[part:total:end]
    if any(j->j.typ==Examples.CBLIBJuMP{Float64},jobs)
        dir=abspath(o["cblib"]); Core.eval(Examples,:(cblib_dir=$dir))
        for j in jobs
            j.typ==Examples.CBLIBJuMP{Float64} || continue
            isfile(joinpath(dir,only(j.args[1])*".cbf.gz")) || error("missing $(j.id) in $dir")
        end
    end
    profile=!("--counts-only" in flags)
    file=abspath(o["output"])
    if total>1
        stem,ext=splitext(file);file="$stem.$part-of-$total$ext"
    end
    mkpath(dirname(file))
    sha=readchomp(`git -C $root rev-parse HEAD`)
    source=digest()
    key(r)=(r.git_sha,r.source,r.instance,string(r.config),r.tolerance,r.profile,r.real)
    df=isfile(file) ? CSV.read(file,DataFrames.DataFrame;types=Dict(:config=>String,:tolerance=>String)) : DataFrames.DataFrame()
    for r in eachrow(df)
        (r.git_sha,r.source,r.profile)==(sha,source,profile) ||
            error("existing CSV has different source or measurement mode; choose a new --output")
    end
    done=Set(key(r) for r in eachrow(df))
    for j in jobs
        todo=[(v,t) for t in tols for v in ids if !((sha,source,j.id,v,t,profile,o["real"]) in done)]
        isempty(todo) && continue
        m,sign,msg=try
            model,sgn=Base.invokelatest(build,j);(promotemodel(T,model),sgn,"")
        catch err
            err isa InterruptException && rethrow()
            (nothing,1,sprint(showerror,err))
        end
        for (v,t) in todo
            record=(;git_sha=sha,source,instance=j.id,config=String(v),tolerance=String(t),profile,real=o["real"],
                runone(T,j,v,t,profile,m,sign,msg,o["time-limit"])...)
            push!(df,record;cols=:union,promote=true)
            temp=file*".tmp";CSV.write(temp,df);Base.Filesystem.rename(temp,file)
            push!(done,key(record))
            println(j.id," ",v," ",t," ",record.status," ",record.iterations);flush(stdout)
        end
    end
end
end

using Test, Printf
import CSV, DataFrames, Hypatia
import Hypatia.Solvers
using .LadderBenchmark.Examples

function legacy_stepper_benchmark()
    # path to write results DataFrame to CSV
    results_path = joinpath(mkpath(joinpath(@__DIR__, "raw")), "bench.csv")

    # script verbosity
    script_verbose = false

    # default options to solvers
    default_options = (
        verbose = false,
        # verbose = true,
        default_tol_relax = 10,
        iter_limit = 10000,
        time_limit = 10000,
    )

    # stepper option sets to run
    porc = Solvers.PredOrCentStepper{Float64}
    comb = Solvers.CombinedStepper{Float64}
    stepper_options = [
        "basic" => porc(
            use_adjustment = false,
            use_curve_search = false,
            use_max_prox = false,
            prox_bound = 0.2844,
        ),
        "prox" => porc(use_adjustment = false, use_curve_search = false),
        "toa" => porc(use_adjustment = true, use_curve_search = false),
        "curve" => porc(use_adjustment = true, use_curve_search = true),
        "comb" => comb(shift_sched = 0),
        "prox_val2" =>
            porc(use_adjustment = false, use_curve_search = false, prox_bound = 0.2844),
        "prox_val3" =>
            porc(use_adjustment = false, use_curve_search = false, prox_bound = 0.5),
        "prox_val4" =>
            porc(use_adjustment = false, use_curve_search = false, prox_bound = 0.9),
        "prox_val5" =>
            porc(use_adjustment = false, use_curve_search = false, prox_bound = 0.9999),
        "comb_val2" => comb(shift_sched = 0, prox_bound = 0.2844),
        "comb_val3" => comb(shift_sched = 0, prox_bound = 0.5),
        "comb_val4" => comb(shift_sched = 0, prox_bound = 0.9),
        "comb_val5" => comb(shift_sched = 0, prox_bound = 0.9999),
    ]

    # instance sets and real types to run and corresponding time limits (seconds)
    inst_sets = [
        # "minimal",
        # "fast",
        "compile",
        "various",
    ]

    time_all = time()

    @testset "examples tests" begin
        test_insts = Examples.get_test_instances()
        perf = Examples.setup_benchmark_dataframe()
        CSV.write(results_path, perf)

        @testset "$mod, $ex" for (mod, mod_insts) in test_insts,
            (ex, (ex_type, ex_insts)) in mod_insts

            @testset "$inst_set" for inst_set in inst_sets
                if inst_set == "compile"
                    haskey(ex_insts, "various") || continue
                    ex_insts["compile"] = ex_insts["various"]
                end
                haskey(ex_insts, inst_set) || continue
                inst_subset = ex_insts[inst_set]
                isempty(inst_subset) && continue

                for (step_name, stepper) in stepper_options
                    info_perf = (;
                        inst_set,
                        :example => ex,
                        :model_type => mod,
                        :real_T => Float64,
                        :solver_options => (step_name,),
                    )
                    new_default_options = (; default_options..., stepper = stepper)

                    str = "$mod $ex $inst_set $step_name"
                    println("\nstarting $str")
                    @testset "$str" begin
                        Examples.run_instance_set(
                            inst_subset,
                            ex_type{Float64},
                            info_perf,
                            new_default_options,
                            script_verbose,
                            perf,
                            results_path,
                        )
                    end
                end
            end
        end

        println("\n")
        DataFrames.show(perf, allrows = true, allcols = true)
        println("\n")
        flush(stdout)
        flush(stderr)
    end

    @printf("\nbenchmarks total time: %8.2e seconds\n\n", time() - time_all)
end

if abspath(PROGRAM_FILE) == @__FILE__
    if isempty(ARGS)
        legacy_stepper_benchmark()
    else
        LadderBenchmark.main()
    end
elseif isinteractive() && isempty(PROGRAM_FILE)
    legacy_stepper_benchmark()
end
