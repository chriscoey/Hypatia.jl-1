# usage: julia forms.jl FIRST LAST NAME...: models with known answers in both forms of the linear systems, with the reasons of the judge
# line: name|seed|dual form|the form is the default|status|iterations|class|reasons|how far s, z are outside|cones
# after a wrong claim, a line for each cone at the last iterate, see `details`
ENV["OUT"] = tempname()
const LAST = Ref{Any}()
const RUN = read(joinpath(@__DIR__, "run.jl"), String)
const DEFS = foldl(replace, ("function solve(M)" => "function solve(M, syssolver)", "verbose = false)" => "verbose = false, syssolver)",
    "    return (claim, iters)" => "    LAST[] = solver\n    return (claim, iters)", "@__DIR__" => repr(@__DIR__)); init = RUN[1:(findfirst("(first_seed, last_seed)", RUN)[1] - 1)])
include_string(Main, DEFS)
f64(x) = round(Float64(x); sigdigits = 4)

# the cone of the solver at (primal, dual) point, as in its search
function load(k, ud, T, pr, du, irtmu)
    cone = hypatia(k, ud, T)
    Cones.setup_data!(cone)
    Cones.load_point(cone, T.(pr), T(irtmu))
    Cones.load_dual_point(cone, T.(du))
    Cones.reset_data(cone)
    return cone
end
function details(M)
    solver = LAST[]
    pt = solver.point
    mu = (dot(B.(pt.s), B.(pt.z)) + B(pt.tau[]) * B(pt.kap[])) / (solver.model.nu + 1)
    println("#   last accepted proximity in the search ", f64(solver.stepper.searcher.prox), ", bound ", solver.stepper.searcher.prox_bound, ", mu ", f64(mu), ", tau ", f64(pt.tau[]))
    for (k, ud, id) in zip(M.ks, M.ud, M.ids)
        (ms, mz) = memberships([k], [ud], [id], pt.s, pt.z)
        irtmu = inv(sqrt(mu))
        dual_barrier = Cones.use_dual_barrier(hypatia(k, ud))
        (pr, du) = dual_barrier ? (pt.z[id], pt.s[id]) : (pt.s[id], pt.z[id])
        exact = load(k, ud, B, pr, du, irtmu)
        cone = load(k, ud, Float64, pr, du, irtmu)
        (feas, feas_exact) = (Cones.is_feas(cone), Cones.is_feas(exact))
        print("#   cone ", k.t, " dim ", length(id), ", the oracles test ", dual_barrier ? "z" : "s", "; outside: s ", f64(ms), " z ", f64(mz),
            "; is_feas ", feas, " (256 bits ", feas_exact, ")")
        if feas && feas_exact
            print(", is_dual_feas ", Cones.is_dual_feas(cone), ", check_numerics ", Cones.check_numerics(cone))
            prox(c, r) = sqrt(abs(dot(r, Cones.inv_hess_prod!(similar(r), r, c))))
            (r, r_exact) = (Float64(irtmu) * du + Cones.grad(cone), irtmu * B.(du) + Cones.grad(exact))
            print("; proximity ", f64(sqrt(Cones.get_proxsqr(cone, Float64(irtmu), true))), " (256 bits ", f64(prox(exact, r_exact)),
                ", only the gradient in 64 bits ", f64(prox(exact, B.(r))), ", only the inverse Hessian in 64 bits ", f64(prox(cone, Float64.(r_exact))), ")")
            v = eigvals(Symmetric(Matrix(Cones.hess(exact))))
            print("; condition of the Hessian ", f64(v[end] / v[1]))
        end
        println()
    end
    flush(stdout)
end
function both(name, seed)
    M = build(name, seed)
    for dual in (true, false)
        sy = Solvers.QRCholDenseSystemSolver{Float64}(; use_dual_form = dual)
        (C, iters) = try
            solve(M, sy)
        catch e
            (Claim(; status = :Error), 0)
        end
        (class, why, nums) = judge(M, C)
        k = isdefined(sy, :GQ2) ? size(sy.GQ2) : (0, 0)
        n = dual ? k[1] - k[2] : k[2]
        println(join((name, seed, dual, dual == (k[1] - n < n), C.status, iters, class, join(why, ";"), Float64(get(nums, :s, NaN)), Float64(get(nums, :z, NaN)), join([k.t for k in M.ks], ",")), "|"))
        flush(stdout)
        class == :wrong && try
            details(M)
        catch e
            println("#   no details: ", first(sprint(showerror, e), 200))
        end
    end
end
for name in ARGS[3:end], seed in parse(Int, ARGS[1]):parse(Int, ARGS[2])
    try
        both(name, seed)
    catch e
        println("NO MODEL ", name, " ", seed, " ", first(sprint(showerror, e), 80))
    end
end
