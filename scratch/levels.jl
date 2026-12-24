# rules for repeating a failed sparse factorization with larger diagonal entries, compared per model with master
# julia levels.jl <sets, of 20a 20b 180 ex tiny> <solvers> <rules> [number of tiny models]
include("gen.jl")
using SparseArrays, Logging
const LAST = Ref{Any}(); const PERM = Ref{Any}(); const RULE = Ref{Any}(:master); const LEVELS = zeros(Int, 6) # number of retries that succeeded at each level, last: none
const REL = Ref(1e-14); const FACTOR = Ref(1.0) # FACTOR: a small change of the shifts of master, to see the noise
increases(A, lo::Float64) = increases(A, (REL[], lo))
increases(A, (rel, lo)) = [copysign(max((1 + rel) * abs(d), lo), d) - d for d in diag(A)] # d + increase is the rule exactly
if get(ENV, "OWN", "") == "" # otherwise the retry of the build itself
@eval Hypatia begin
function update_fact(cache::CHOLMODSymCache{Float64}, A::SparseMatrixCSC{Float64, SparseArraysInt})
    A_symm = Symmetric(A, :L)
    if !cache.analyzed
        cache.cholmod = SparseArrays.CHOLMOD.ldlt(A_symm, check = false); cache.analyzed = true
    else
        ldlt!(cache.cholmod, A_symm, check = false)
    end
    issuccess(cache.cholmod) && return
    if Main.RULE[] == :master
        ldlt!(cache.cholmod, A_symm, shift = 1e-4 * Main.FACTOR[], check = false); Main.LEVELS[issuccess(cache.cholmod) ? 1 : 6] += 1
    else
        for (k, lo) in enumerate(Main.RULE[])
            A_pert = copy(A); incr = Main.increases(A, lo)
            for j in axes(A, 2); A_pert[j, j] += incr[j]; end
            ldlt!(cache.cholmod, Symmetric(A_pert, :L), check = false)
            issuccess(cache.cholmod) && (Main.LEVELS[k] += 1; return)
        end
        Main.LEVELS[6] += 1; Main.LAST[] = copy(A); Main.PERM[] = cache.cholmod.p
    end
    return
end
function update_fact(cache::UMFPACKNonSymCache{Float64}, A::SparseMatrixCSC{Float64, SparseArraysInt})
    if !cache.analyzed
        cache.umfpack = lu(A, check = false); cache.analyzed = true
    else
        lu!(cache.umfpack, A, check = false)
    end
    issuccess(cache.umfpack) && return
    cache.analyzed = false
    if Main.RULE[] == :master
        cache.umfpack = lu(A + sqrt(eps()) * Main.FACTOR[] * I, check = false); Main.LEVELS[issuccess(cache.umfpack) ? 1 : 6] += 1
    else
        for (k, lo) in enumerate(Main.RULE[])
            cache.umfpack = lu(A + Diagonal(Main.increases(A, lo)), check = false)
            issuccess(cache.umfpack) && (Main.LEVELS[k] += 1; return)
        end
        Main.LEVELS[6] += 1
    end
    return
end
end
end
const T = Float64
const RULES = Dict("master" => :master, "two" => (1000eps(), 1e-4), "three" => (1000eps(), sqrt(eps()), 1e-4),
    "one" => (1000eps(),), "sqrt2" => (sqrt(eps()), 1e-4), "big" => (1000eps(), 1e-4, 1.0, 1e4),
    "both2" => ((1e-14, 1000eps()), (1e-5, 1e-4)), "both3" => ((1e-14, 1000eps()), (1e-10, 1e-7), (1e-6, 1e-3)),
    "both4" => ((1e-14, 1000eps()), (1e-11, 1e-10), (1e-8, 1e-7), (1e-5, 1e-4)), "both2s" => ((1e-14, 1000eps()), (1e-8, 1e-4)), "five" => (1000eps(), 1e-10, 1e-8, 1e-6, 1e-4))
const SOLVERS = Dict("ldl" => Solvers.SymIndefSparseSystemSolver{T}, "elim" => Solvers.NaiveElimSparseSystemSolver{T}, "naive" => Solvers.NaiveSparseSystemSolver{T})

# one variable: largest x with h - G x in the cone, by bisection; x = 0 is feasible
function tiny(i)
    rng = MersenneTwister(i); k = rand(rng, (:soc, :inf)); d = rand(rng, 3:4)
    r = rand(rng, Bool) ? ones(d) : [0.1 + 0.9rand(rng); (0.1 .+ 0.9rand(rng, d - 1)) .* rand(rng, (-1, 1), d - 1)]
    g = exp10(6rand(rng)); c = -exp10(7rand(rng)); h = [exp10(7rand(rng) - 6); zeros(d - 1)]
    G = g * r; nrm = (k == :soc ? norm : v -> norm(v, Inf))
    feas(x) = (s = big.(h) - big.(G) * x; s[1] >= nrm(s[2:end]))
    (lo, hi) = (big(0.0), big(1.0)); while feas(hi); hi *= 2; hi > 1e30 && error("unbounded"); end
    for _ in 1:400; m = (lo + hi) / 2; feas(m) ? (lo = m) : (hi = m); end
    cone = (k == :soc ? Cones.EpiNormEucl{T}(d) : Cones.EpiNormInf{T, T}(d))
    return (; model = Models.Model{T}([c], zeros(0, 1), T[], reshape(G, :, 1), h, Cones.Cone{T}[cone]), opt = c * lo, rescale = rand(rng, Bool), name = (i, k, d, round.(G, sigdigits = 3), round(c, sigdigits = 3), round(h[1], sigdigits = 3)))
end
example(c, g, h, rescale) = (; model = Models.Model{T}([c], zeros(0, 1), T[], fill(g, 3, 1), [h, 0.0, 0.0], Cones.Cone{T}[Cones.EpiNormEucl{T}(3)]), opt = c * h / g / (1 + sqrt(2.0)), rescale, name = (c, g, h))
G4 = T[1; -2; 2; -1;;]
large(k) = (; model = Models.Model{T}(T[-3], zeros(T, 0, 1), T[], G4, 1e5 * (1 + 1e-3k) * T[1, 1, -1, 0.5] + vec(G4), Cones.Cone{T}[Cones.EpiNormInf{T, T}(4)]), opt = -3.0, rescale = true, name = ("large slacks", k))
wrap(p, name) = (; model = p.model, opt = p.opt, rescale = true, name)
ntiny = (length(ARGS) > 3 ? parse(Int, ARGS[4]) : 1000)
SETS = Dict("20a" => () -> [wrap(conic(MersenneTwister(s), T, :inf; asize = 6.0), s) for s in 1:20], "20b" => () -> [wrap(conic(MersenneTwister(s), T, :inf; asize = 8.0), s) for s in 1:20],
    "180" => () -> [wrap(conic(MersenneTwister(s), T, k; asize = 6.0), (k, s)) for k in kinds for s in 1:20],
    "ex" => () -> [example(-1e6, 1e4, 1e-4, true), example(-1.0, 1e5, 1.0, false), (large(k) for k in 0:8:192)...], "tiny" => () -> [tiny(i) for i in 1:ntiny])
rank(st) = st == "Optimal" ? 3 : st == "NearOptimal" ? 2 : startswith(st, "throws") ? 0 : 1
function run_one(p, sy)
    s = Solvers.Solver{T}(; verbose = false, syssolver = sy(), rescale = p.rescale); Solvers.load(s, p.model)
    st = with_logger(NullLogger()) do; try; Solvers.solve(s); string(s.status); catch e; "throws $(nameof(typeof(e)))"; end; end
    err = rank(st) >= 2 ? Float64(abs(s.primal_obj - p.opt) / (1 + abs(p.opt))) : NaN
    return (; st, its = s.num_iters, err)
end
for set in split(ARGS[1], ",")
    ps = SETS[set]()
    for sy in split(ARGS[2], ",")
        base = nothing
        for rule in split(ARGS[3], ",")
            RULE[] = RULES[first(split(rule, "@"))]; LEVELS .= 0
            FACTOR[] = REL[] = 1.0; REL[] = 1e-14
            if occursin("@", rule); x = parse(Float64, last(split(rule, "@"))); RULE[] == :master ? (FACTOR[] = x) : (REL[] = x); end
            res = [run_one(p, SOLVERS[sy]) for p in ps]
            get(ENV, "ROWS", "") != "" && foreach((p, r) -> println("row ", set, " ", sy, " ", p.name, " ", r), ps, res)
            counts = Dict{String, Int}(); foreach(r -> counts[r.st] = get(counts, r.st, 0) + 1, res)
            right = count(r -> r.st == "Optimal" && r.err < 1e-5, res)
            wrong = count(r -> (r.st == "Optimal" && r.err > 1e-5) || (r.st == "NearOptimal" && r.err > 1e-2), res)
            print(set, " ", sy, " ", rule, ": ", summary(counts), " | right ", right, " wrong ", wrong, " its ", sum(r.its for r in res), " levels ", LEVELS)
            if rule == "master"; base = res; println(); else
                worse = [i for i in eachindex(res) if rank(res[i].st) < rank(base[i].st)]; better = count(i -> rank(res[i].st) > rank(base[i].st), eachindex(res))
                println(" | better ", better, " worse ", length(worse))
                for i in worse[1:min(end, 12)]; println("    worse: ", ps[i].name, " rescale ", ps[i].rescale, " ", base[i].st, " ", base[i].its, " -> ", res[i].st, " ", res[i].its); end
            end
            flush(stdout)
        end
    end
end

if get(ENV, "SHOW", "") != ""
    # the matrix of the first failure that no level repairs
    Core.eval(Main, :(RULE[] = RULES["two"]))
    for i in parse.(Int, split(ENV["SHOW"], ","))
        p = tiny(i); r = run_one(p, SOLVERS["ldl"])
        println(i, " ", p.name, " ", r); 
        s = LAST[]; A = s
        println("  permutation ", PERM[], " diagonal ", diag(A), "\n  lower ", [A[k, j] for j in 1:size(A, 1) for k in (j + 1):size(A, 1)])
    end
end
