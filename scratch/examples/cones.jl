using Test, Printf; import Hypatia; import Hypatia.Cones; println(pathof(Hypatia))
D = dirname(dirname(pathof(Hypatia))) * "/test/"
src = read(D * "runconetests.jl", String); i = findfirst("sep_spectral_funs = ", src)[1]
include_string(Main, src[1:(findfirst("@testset \"cone tests\"", src)[1] - 1)], D * "runconetests.jl")
const OUT = Dict{Any, Any}()
@eval function test_oracles(cone::Cones.Cone{T}; noise::T = T(1e-1), scale::T = T(1e-1), kw...) where {T <: Real}
    Random.seed!(1); Cones.setup_data!(cone); Cones.reset_data(cone); point = zeros(T, Cones.dimension(cone)); Cones.set_initial_point!(point, cone)
    Cones.load_point(cone, point); Cones.is_feas(cone); dual_point = -Cones.grad(cone); perturb_scale!(point, noise, scale); perturb_scale!(dual_point, noise, inv(scale))
    for p in (0, 0.75, 1, 1.5, 2)
        Cones.reset_data(cone); Cones.load_point(cone, eps(T)^T(p) * point); a = Cones.is_feas(cone); Cones.load_dual_point(cone, eps(T)^T(p) * dual_point); b = Cones.is_dual_feas(cone)
        for (n, v) in (("primal", a), ("dual", b)); k = (T, n, p); (x, y, l) = get(OUT, k, (0, 0, String[])); v || push!(l, first(split(string(typeof(cone)), "{"))); OUT[k] = (x + v, y + 1, l); end
    end
end
for T in (Float64, Float32), C in cone_types(T); try Base.invokelatest(test_oracles, C); catch e; println("throw ", C, " ", first(sprint(showerror, e), 150)); end; end
for k in sort(collect(keys(OUT)); by = string); (x, y, l) = OUT[k]; println("RESULT cones | ", k, " feasible ", x, " of ", y, "  not: ", join(unique(l), " ")[1:min(end, 300)]); end
