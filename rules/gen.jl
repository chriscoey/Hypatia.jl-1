# solvable model with known optimal value: complementary integer s, z >= 0, x and y integer
function optimum_model(rng, T, maxexp, maxu)
    k = rand(rng, 2:5); d = rand(rng, 1:3); p = rand(rng, 1:(k - 1)); q = k + 2 + rand(rng, 0:3)
    M = rand(rng, -9:9, p + q, k); M = hcat(M, M * rand(rng, -3:3, k, d)); n = k + d
    active = rand(rng, Bool, q)
    z = active .* rand(rng, 1:9, q); s = (.!active) .* rand(rng, 1:9, q)
    y = rand(rng, -9:9, p); x = rand(rng, -3:3, n)
    c = -(M' * vcat(y, z)); bh = M * x + vcat(zeros(Int, p), s)
    r = exp2.(rand(rng, -maxexp:maxexp, p + q)); t = exp2.(rand(rng, -maxexp:maxexp, n)); u = exp2(rand(rng, 0:maxu))
    MT = T.(r .* M .* t'); cT = T.(u .* t .* c); bT = T.(r .* bh)
    pm = randperm(rng, n)
    return (; A = MT[1:p, pm], G = MT[(p + 1):end, pm], c = cT[pm], b = bT[1:p], h = bT[(p + 1):end], opt = u * dot(c, x))
end
