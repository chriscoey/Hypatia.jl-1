# compare the constants of the rule from the rows of time_rule.jl: for each shape the time of the
# path that the rule chooses, relative to master and to the faster path. Each argument is a file
# with the rows of one job; ratios are formed within a job, and the median over the jobs is used.
#   julia rule_table.jl <rows.csv>...
using Printf, Statistics
constants = (25, 60, 100, 200)
jobs = map(ARGS) do file
    best = Dict{Tuple, Dict{String, Float64}}()
    for line in eachline(file)
        (cone, root, q, m, n, way, t) = split(line, ",")
        times = get!(best, (parse(Int, n), root == "true", parse(Int, q), parse(Int, m), cone), Dict{String, Float64}())
        times[way] = min(get(times, way, Inf), parse(Float64, t))
    end
    best
end
skip(c, q, m, n, root) = (r = (root ? q : 2q); (r + c) * m^2 < r * n^2)
shapes = sort!(collect(keys(jobs[1])))
med(shape, num, den) = median(job[shape][num] / job[shape][den] for job in jobs)
println("   n root    q    m cone          own/master all/master (us of master)  own chosen for")
for s in shapes
    (n, root, q, m, cone) = s
    @printf("%4d %-5s %3d %4d %-12s %8.2f %8.2f %10.1f   %s\n", n, root, q, m, cone, med(s, "own", "master"), med(s, "all", "master"), 1e6 * median(job[s]["master"] for job in jobs), join([c for c in constants if skip(c, q, m, n, root)], " "))
end
for c in constants
    way(s) = (skip(c, s[3], s[4], s[1], s[2]) ? "own" : "all")
    to_master = [med(s, way(s), "master") for s in shapes]
    to_best = [median(job[s][way(s)] / min(job[s]["own"], job[s]["all"]) for job in jobs) for s in shapes]
    gm(x) = exp(mean(log, x))
    slow = [s for (s, r) in zip(shapes, to_master) if r > 1.1]
    @printf("constant %3d: relative to master mean %.3f worst %.2f, relative to the faster path mean %.3f worst %.2f, slower than 1.1: %d %s\n", c, gm(to_master), maximum(to_master), gm(to_best), maximum(to_best), length(slow), join(slow[1:min(end, 6)], " "))
end
