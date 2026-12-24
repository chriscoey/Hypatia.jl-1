# K8 rounding errors of the distance near the end, and K9 progress per step; the tolerances are
# zero, so that a solve ends only when it cannot continue
include(joinpath(@__DIR__, "study.jl"))
wanted = split(ENV["VARIANTS"])
builders = [
    "lpd-20-100" => T -> lpdual(T, 20, 100, 41, 1),
    "socs-20" => T -> socs(T, 20, 41),
    "exps-20" => T -> exps(T, 20, 41),
    "psds-5x6" => T -> psds(T, 5, 6, 41),
    "psd-1x15" => T -> psds(T, 1, 15, 41),
    "relent-20" => T -> relent(T, 20, 41),
    "largesoc-1e4" => T -> large_soc(T, 1e4),
    "largesoc-1e6" => T -> large_soc(T, 1e6),
    "largelp-1e6" => T -> large_lp(T, 1e6),
]
for (name, build) in builders, (v, opts) in VARIANTS
    v in wanted || continue
    m = build(Float64)
    big_cones = build(BigFloat).cones()
    Cones.setup_data!.(big_cones)
    dists = Float64[]
    function hook(solver, stepper)
        p = solver.point
        cones = solver.model.cones
        s = [BigFloat.(v) for v in p.primal_views]
        z = [BigFloat.(v) for v in p.dual_views]
        tk = BigFloat(p.tau[]) * BigFloat(p.kap[])
        mu = (sum(dot(a, b) for (a, b) in zip(s, z)) + tk) / (solver.model.nu + 1)
        d = abs2(tk / mu - 1)
        for (c, a, b) in zip(big_cones, s, z)
            Cones.reset_data(c)
            Cones.load_point(c, a, inv(sqrt(mu)))
            Cones.load_dual_point(c, b)
            d += Cones.is_feas(c) ? Cones.get_proxsqr(c, inv(sqrt(mu)), false) : BigFloat(Inf)
        end
        push!(dists, Float64(sqrt(d)))
    end
    solver = run_model(m, opts; hook, tol_feas = 0.0, tol_rel_opt = 0.0, tol_abs_opt = 0.0, tol_infeas = 0.0, tol_illposed = 0.0, iter_limit = 200)
    log = solver.stepper.searcher.log
    n = length(log)
    println("END,$name,$v,$(solver.status),$n,mu=$(solver.mu)")
    for i in 1:n
        l = log[i]
        # the floor is for the point before the step, so use the next entry for the new point
        fl = i < n ? log[i + 1].floor : NaN
        res = i < n ? log[i + 1].res / l.res / (1 - l.alpha) - 1 : NaN
        mus = l.mu_cand / l.mu / (1 - l.alpha) - 1
        @printf("PT,%s,%s,%d,%s,%.3e,%.3e,%.3e,%.3e,%.2e,%.2e,%.2e,%.2e\n", name, v, i, l.mode, l.alpha,
            l.mu_cand, l.d_sum, abs(dists[i] - l.d_sum), fl, res, mus, l.res)
    end
    flush(stdout)
end
