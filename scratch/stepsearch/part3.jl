# exact arithmetic (BigFloat): K2 no stop without a step, K3 badly centred starts
include(joinpath(@__DIR__, "study.jl"))
wanted = split(ENV["VARIANTS"])
T = BigFloat
models = Pair{String, Any}[]
for seed in 21:22
    push!(models, "big-lpd-10-60-s$seed" => lpdual(T, 10, 60, seed, 1))
    push!(models, "big-lp-10-40-s$seed" => lp(T, 10, 40, seed, 4))
    push!(models, "big-socs-6-s$seed" => socs(T, 6, seed))
    push!(models, "big-exps-10-s$seed" => exps(T, 10, seed))
    push!(models, "big-psds-3x4-s$seed" => psds(T, 3, 4, seed))
    push!(models, "big-relent-8-s$seed" => relent(T, 8, seed))
end
push!(models, "big-largesoc-1e6" => large_soc(T, 1e6))
for (name, m) in models, (v, opts) in VARIANTS
    v in wanted || continue
    solver = run_model(m, opts)
    row(name, v, solver, obj_err(m, solver))
end

# starts: s = 1 and z = 1 + r for one nonnegative cone, tau = kappa = 1
function start_with(r)
    return solver -> begin
        solver.point.s .= 1
        solver.point.z .= 1 .+ r
    end
end
function bound_of(opts)
    st = make_stepper(T, opts)
    return st, get(Dict(pairs(st.searcher_options)), :prox_bound, T(99) / 100)
end
is_max(opts) = get(Dict(pairs(opts)), :rule, :max) in (:max, :maxrow)
# one variable x in [-1, 1] with rows 1 + v x >= 0: the centring direction is long although each
# product s_i z_i is within q of its average
function example(k)
    v = [1.0; -1; repeat([1 / k, -1 / k], k^2)]
    return v, (r, h) -> Mod(T, [dot(v, 1 .+ r)], zeros(0, 1), zeros(0), reshape(-v, :, 1), h,
        () -> Cones.Cone{T}[Cones.Nonnegative{T}(length(v))], nothing)
end
for (v_name, opts) in VARIANTS
    v_name in wanted || continue
    (_, beta) = bound_of(opts)
    for k in (3, 6, 10)
        (v, build) = example(k)
        r = -sign.(v)
        scale = 0.95 * (is_max(opts) ? T(beta) : T(beta) / norm(r))
        (get(Dict(pairs(opts)), :rule, :max) == :phi) && (scale = T(1.2) * sqrt(min(T(1), T(beta))) / norm(r))
        r = Float64.(scale * r)
        m = build(r, ones(length(v)))
        Solvers.start_hook[] = start_with(T.(r))
        Solvers.bad_start[] = true
        solver = run_model(m, opts; preprocess = true, rescale = false)
        Solvers.start_hook[] = nothing
        Solvers.bad_start[] = false
        row("start-example-k$k", v_name, solver, Float64(norm(r)))
    end
    for q in (40, 160), seed in 1:3
        rng = MersenneTwister(seed)
        r = shuffle(rng, repeat([1.0, -1.0], div(q, 2)))
        scale = 0.95 * (is_max(opts) ? T(beta) : T(beta) / norm(r))
        (get(Dict(pairs(opts)), :rule, :max) == :phi) && (scale = T(1.2) * sqrt(min(T(1), T(beta))) / norm(r))
        r = Float64.(scale * r)
        m = lpdual(T, 8, q, 30 + seed, 1)
        Solvers.start_hook[] = start_with(T.(r))
        Solvers.bad_start[] = true
        solver = run_model(m, opts; rescale = false)
        Solvers.start_hook[] = nothing
        Solvers.bad_start[] = false
        row("start-lp-$q-s$seed", v_name, solver, obj_err(m, solver))
    end
end

# the same badly centred points, but met after one normal step from a central start
for (v_name, opts) in VARIANTS
    v_name in wanted || continue
    (_, beta) = bound_of(opts)
    for k in (3, 6, 10)
        (v, build) = example(k)
        r = -sign.(v)
        scale = 0.95 * (is_max(opts) ? T(beta) : T(beta) / norm(r))
        r = Float64.(scale * r)
        m = build(r, ones(length(v)))
        done = Ref(false)
        function hook(solver, stepper)
            done[] && return
            done[] = true
            p = solver.point
            p.x .= 0
            p.y .= 0
            p.s .= 1
            p.z .= 1 .+ T.(r)
            p.tau[] = p.kap[] = 1
            Solvers.calc_mu(solver)
            cones = solver.model.cones
            Solvers.Cones.reset_data.(cones)
            Solvers.Cones.load_point.(cones, p.primal_views, inv(sqrt(solver.mu)))
            Solvers.Cones.load_dual_point.(cones, p.dual_views)
            Solvers.Cones.is_feas.(cones)
            stepper.searcher.d_now = norm(r)
        end
        solver = run_model(m, opts; hook, preprocess = true, rescale = false)
        row("mid-example-k$k", v_name, solver, Float64(norm(r)))
    end
end
