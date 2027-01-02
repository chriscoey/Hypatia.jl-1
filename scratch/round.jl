# whether a solution from BigFloat, rounded to Float64, meets the default tolerances as Hypatia tests them. args: instance, digits, [seed]
include(joinpath(@__DIR__, "big.jl"))
(name, k) = (ARGS[1], parse(Int, ARGS[2])); seed = length(ARGS) > 2 ? parse(Int, ARGS[3]) : 1
m = float_model(name, seed)
fs = report(name, m, (;))
M = big_model(m)
t = big(10.0)^-k
bs = report("$name 1e-$k", M, (; tol_rel_opt = t, tol_abs_opt = t, tol_feas = t, tol_infeas = t^1.5, tol_illposed = t^1.5, time_limit = parse(Float64, get(ENV, "HYP_LIMIT", "19000"))))
# scale the solution like the data and round it
(x, y, z, s) = (S.get_x(bs), S.get_y(bs), S.get_z(bs), S.get_s(bs))
full = fs.full_model; d = fs.data_scale
(cs, bsc, hs) = fs.used_rescaling ? (fs.c_scale, fs.b_scale, fs.h_scale) : (ones(length(x)), ones(length(y)), ones(length(z)))
p = S.Point(full)
p.x .= Float64.(x .* cs .* d); p.y .= Float64.(y .* bsc .* d); p.z .= Float64.(z .* hs .* d); p.s .= Float64.(s ./ hs .* d)
p.tau[] = 1; p.kap[] = eps()
res = zero.((full.c, full.b, full.h))
me = S.calc_measures(full, p, res, S.get_feas_scales(full), d)
println(@sprintf("%-28s rounded: feas/tol %.2e %.2e %.2e gap/tol %.2e; scaled sizes |x| %.1e |z| %.1e |s| %.1e |h| %.1e |c| %.1e; data_scale %.1e", name, me.x_feas / fs.tol_feas, me.y_feas / fs.tol_feas, me.z_feas / fs.tol_feas,
    me.gap_t / S.max_gap_t(fs, me, 1.0), nrm(p.x), nrm(p.z), nrm(p.s), nrm(full.h), nrm(full.c), d))
# is the rounded point strictly inside the cones, tested in BigFloat
for (c, idx) in zip(M.cones, M.cone_idxs)
    (pr, du) = (big.(s[idx]), big.(z[idx]))
    (a, b) = C.use_dual_barrier(c) ? (Float64.(du), Float64.(pr)) : (Float64.(pr), Float64.(du))
    C.setup_data!(c); C.load_point(c, big.(a)); C.reset_data(c)
    print(nameof(typeof(c)), " inside ", C.is_feas(c), "; ")
end
println()
