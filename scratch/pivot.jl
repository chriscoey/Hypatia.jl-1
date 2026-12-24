# all 180 hard models with SymIndefSparse: statuses, exceptions, output, iterations (../pivot.jl)
include("gen.jl")
T = Float64
counts = Dict{String, Int}(); its = 0; bad = 0
printed = 0
for k in kinds, seed in 1:20
    p = conic(MersenneTwister(seed), T, k; asize = 6.0)
    s = Solvers.Solver{T}(; verbose = false, syssolver = Solvers.SymIndefSparseSystemSolver{T}())
    Solvers.load(s, p.model)
    (path, io) = mktemp()
    st = redirect_stdout(io) do; redirect_stderr(io) do
        try; Solvers.solve(s); string(s.status); catch e; "throws " * string(typeof(e)); end
    end; end
    close(io); global printed += !isempty(read(path, String))
    key = (k == :inf ? "inf " : "other ") * st
    counts[key] = get(counts, key, 0) + 1
    global its += s.num_iters
    if st in ("Optimal", "NearOptimal") && relerr(s, p.opt) > (st == "Optimal" ? 1e-5 : 1e-2); global bad += 1; end
    get(ENV, "ROWS", "") != "" && println("row ", k, " ", seed, " ", st, " ", s.num_iters, " ", s.primal_obj)
    startswith(st, "throws") && println("throws: ", k, " ", seed)
end
foreach(println, sort(collect(counts))); println("iterations ", its, ", wrong objectives ", bad, ", solves that printed ", printed)
