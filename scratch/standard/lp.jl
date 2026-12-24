# minimize M x + y subject to x >= M, 0 <= y <= 1, with value M^2, and its dual
import Hypatia
import Hypatia.Solvers, Hypatia.Models, Hypatia.Cones
for M in 10.0 .^ (4:10), rescale in (true, false)
    (c, G, h) = ([M, 1.0], [-1.0 0; 0 -1; 0 1], [-M, 0, 1])
    for (name, model) in (
        ("primal", Models.Model{Float64}(c, zeros(0, 2), Float64[], G, h, Cones.Cone{Float64}[Cones.Nonnegative{Float64}(3)])),
        ("dual", Models.Model{Float64}(h, Matrix(G'), -c, -[1.0 0 0; 0 1 0; 0 0 1], zeros(3), Cones.Cone{Float64}[Cones.Nonnegative{Float64}(3)])),
    )
        s = Solvers.Solver{Float64}(; verbose = false, rescale)
        Solvers.load(s, model)
        Solvers.solve(s)
        println("$name M=$M rescale=$rescale $(s.status) iterations $(s.num_iters) objective $(s.primal_obj)")
    end
end
