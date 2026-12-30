# usage: julia --project=ENV solve.jl FILE NAME VERSION SOLVER LIMIT
# Solve one model with one version of the solver, and print one line with the status, the times and the
# memory. SOLVER is `default` or the name of a system solver
using LinearAlgebra, SparseArrays, Printf
import JuMP, Hypatia
const MOI = JuMP.MOI
const S = Hypatia.Solvers
const T = Float64
const (FILE, NAME, VERSION_NAME, SOLVER) = ARGS[1:4]
const LIMIT = parse(Float64, ARGS[5])
BLAS.set_num_threads(1)

# the model in the form of the solver, without integer constraints
function native(path)
    model = JuMP.read_from_file(path)
    for set in (MOI.Integer, MOI.ZeroOne)
        JuMP.delete.(model, JuMP.all_constraints(model, JuMP.VariableRef, set))
    end
    JuMP.set_optimizer(model, () -> Hypatia.Optimizer(; verbose = false))
    MOI.Utilities.attach_optimizer(JuMP.backend(model))
    bridged = JuMP.backend(model).optimizer
    MOI.Bridges.final_touch(bridged)
    MOI.Utilities.attach_optimizer(bridged.model)
    return bridged.model.optimizer.solver.orig_model
end

function new_solver(model; options...)
    syssolver = (SOLVER == "default" ? (;) : (; syssolver = getfield(S, Symbol(SOLVER, :SystemSolver)){T}()))
    solver = S.Solver{T}(; verbose = false, time_limit = LIMIT, syssolver..., options...)
    S.load(solver, model)
    return solver
end

# processor time of this process in seconds
function cpu_time()
    ts = zeros(Clong, 2)
    ccall(:clock_gettime, Cint, (Cint, Ptr{Clong}), Sys.isapple() ? 12 : 2, ts)
    return ts[1] + ts[2] / 1e9
end

# counters of instructions and cycles in user mode, if the machine has them
function open_counter(config)
    Sys.islinux() || return Cint(-1)
    attr = zeros(UInt8, 112)
    attr[5:8] = reinterpret(UInt8, [UInt32(112)])
    attr[9:16] = reinterpret(UInt8, [UInt64(config)])
    attr[41] = 0x60 # exclude the kernel and the hypervisor
    return Cint(ccall(:syscall, Clong, (Clong, Ptr{UInt8}, Cint, Cint, Cint, Culong), 298, attr, 0, -1, -1, 0))
end
const COUNTERS = (open_counter(1), open_counter(0))
function read_counter(fd)
    fd < 0 && return NaN
    out = zeros(UInt64, 1)
    ccall(:read, Cssize_t, (Cint, Ptr{UInt64}, Csize_t), fd, out, 8) == 8 || return NaN
    return Float64(out[1])
end

function measure(solver)
    GC.gc()
    a = (time(), cpu_time(), read_counter.(COUNTERS)...)
    S.solve(solver)
    b = (time(), cpu_time(), read_counter.(COUNTERS)...)
    return b .- a
end

rss() = Sys.islinux() ? parse(Int, split(read("/proc/self/statm", String))[2]) * 4096 : Sys.maxrss()
function used_name(solver)
    s = hasfield(typeof(solver), :used_syssolver) ? solver.used_syssolver : solver.syssolver
    return S.solver_name(s)
end

out = Pair{String, Any}[]
add(pairs...) = append!(out, pairs)
try
    model = native(FILE)
    cones = Dict{String, Vector{Int}}()
    for cone in model.cones
        push!(get!(cones, string(nameof(typeof(cone))), Int[]), Hypatia.Cones.dimension(cone))
    end
    add("n" => model.n, "p" => model.p, "q" => model.q)
    add("cones" => join(("$k:$(length(v)):$(maximum(v))" for (k, v) in sort(collect(cones); by = first)), ","))
    add("nnzA" => count(!iszero, model.A), "nnzG" => count(!iszero, model.G))
    GC.gc()
    before = rss()
    # compile
    on = S.Timers.ON
    for is_on in (false, true)
        on[] = is_on
        S.solve(new_solver(model; iter_limit = 2))
    end
    on[] = false
    solver = new_solver(model)
    (wall, cpu, instr, cycles) = measure(solver)
    status = S.get_status(solver)
    iters = S.get_num_iters(solver)
    add("used" => used_name(solver), "status" => status, "iters" => iters)
    add("wall" => wall, "cpu" => cpu, "ginstr" => instr / 1e9, "gcycles" => cycles / 1e9)
    add("pobj" => S.get_primal_obj(solver), "dobj" => S.get_dual_obj(solver))
    add("mem_mb" => (Sys.maxrss() - before) / 1e6, "rss_mb" => Sys.maxrss() / 1e6)
    # again with timers. Only the first iterations if it takes long
    S.Timers.reset()
    on[] = true
    solver = new_solver(model; iter_limit = (wall > 120 ? min(iters, 15) : 1000))
    (wall, cpu) = measure(solver)
    on[] = false
    (; PHASES, ORACLES, NS, CALLS, CONE_NS, CONE_CALLS) = S.Timers
    add("t_status" => S.get_status(solver), "t_iters" => S.get_num_iters(solver), "t_wall" => wall)
    add("phases" => join(("$(PHASES[i]):$(@sprintf("%.6g", NS[i] / 1e9)):$(CALLS[i])" for i in eachindex(NS) if CALLS[i] > 0), ","))
    add("oracles" => join(("$(ORACLES[i])/$(PHASES[j]):$(@sprintf("%.6g", CONE_NS[i, j] / 1e9)):$(CONE_CALLS[i, j])" for j in axes(CONE_NS, 2), i in axes(CONE_NS, 1) if CONE_CALLS[i, j] > 0), ","))
catch e
    add("error" => first(replace(sprint(showerror, e), r"\s+" => " "), 300))
end
println(join(["ROW", NAME, VERSION_NAME, SOLVER, ("$k=$v" for (k, v) in out)...], '\t'))
