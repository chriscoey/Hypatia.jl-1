# Native physical-coordinate metric. In h = (h0, v*h0 + t), R h =
# (delta*h0, Rt*t + j*h0). Only the tail needs a matrix factor.
struct ReducedNormScale{T, F, B}
    s::Vector{T}
    z::Vector{T}
    v::Vector{T}
    delta::T
    j::Vector{T}
    Rt::F
    block::B
end

is_reduced_target(c) = false
is_reduced_target(::Cones.EpiNormInf{T, T}) where {T} = true
is_reduced_target(::Union{Cones.EpiNormSpectral, Cones.WSOSInterpEpiNormEucl}) = true

function reduced_scale(::Cones.EpiNormInf{T, T}, s, z, mu) where {T}
    u = s[1]
    w, q = s[2:end], z[2:end]
    d = length(w)
    ap, am = u .+ w, u .- w
    shift = ((d - 1) / (2d)) * (mu / u)
    margins = mu ./ (u .+ abs.(w)) .- shift
    slack = z[1] - sum(abs, q)
    common = (slack / (2sum(margins))) .* margins .+ shift
    bp, bm = common .+ max.(q, 0), common .+ max.(-q, 0)
    Rt = Diagonal(sqrt.(bp ./ ap .+ bm ./ am))
    j = (Rt \ q) / u
    # Positive decomposition of the scalar Schur complement. In particular
    # it avoids subtracting two large terms from the protected facet lift.
    schur = slack / u
    for i in eachindex(q)
        x = sign(q[i]) * w[i] / u
        a = abs(q[i])
        schur += (a/u) * (1+x) * (2common[i] / ((1-x)*a+2common[i]))
    end
    return ReducedNormScale(collect(s), collect(z), w/u, sqrt(schur), j, Rt, (; ap, am, bp, bm))
end

function reduced_spectral_arrow(c::Cones.EpiNormSpectral{T, R}, s) where {T, R}
    W = Cones.vec_copyto!(zeros(R, c.d1, c.d2), s[2:end])
    return [Matrix{R}(s[1]*I, c.d1, c.d1) W; W' Matrix{R}(s[1]*I, c.d2, c.d2)]
end

function reduced_scale(c::Cones.EpiNormSpectral{T, R}, s, z, mu) where {T, R}
    r, q = c.d1, c.d2
    u = s[1]
    L = cholesky(Hermitian(reduced_spectral_arrow(c, s))).L
    Q = Cones.vec_copyto!(zeros(R, r, q), z[2:end])
    F = svd(Q; full = true)
    U, V, Vperp = F.U, F.V[:, 1:r], F.V[:, (r + 1):end]
    sigma = F.S
    gamma = mu/u
    omega = gamma .+ gamma .* (gamma ./ (hypot.(gamma, sigma) .+ sigma))
    slack = z[1] - sum(sigma)
    alpha = (slack + (q-1)*gamma) / (sum(omega) + (q-r)*gamma)
    extra = alpha .* omega ./ 2
    # Columns give a positive square factor for the dual arrow; its cross
    # block is Q/2, its trace is z[1]+(q-1)*gamma. No carried Gram state.
    Zroot = hcat(
        [U; V]*Diagonal(sqrt.((sigma .+ extra) ./ 2)),
        [U; -V]*Diagonal(sqrt.(extra ./ 2)),
        [zeros(R, r, q-r); Vperp]*sqrt(alpha*gamma),
    )
    B = L' * Zroot
    Vwhite = B*B'
    n = length(s)-1
    # L^-1 A_i L^-* B is a sum of two outer products, since L^-* B=Zroot.
    # Pack those columns in the real Frobenius inner product used by QR.
    Linv = L \ Matrix{R}(I, r+q, r+q)
    phases = R <: Real ? (one(R),) : (one(R), R(im))
    cols = zeros(T, length(phases)*(r+q)^2, n)
    i = 0
    for col = 1:q, row = 1:r, phase in phases
        i += 1
        upper = Linv[:, row] * transpose(Zroot[r + col, :])
        lower = Linv[:, r + col] * transpose(Zroot[row, :])
        Cones.vec_copyto!(view(cols, :, i), phase*upper+conj(phase)*lower)
    end
    Rt = UpperTriangular(Matrix(qr!(cols).R))
    j = (Rt' \ z[2:end])/u
    # Evaluate the scalar Schur complement at its minimizing tail direction.
    # Split each singular pair into a correlated rank-one column and a pure
    # bottom column. The arrow Cauchy-Schwarz inequality then writes the
    # signed energy as the dual-cone margin plus nonnegative squares.
    tshift = -(Rt \ j)
    E = reduced_spectral_arrow(c, [zero(T); tshift])
    schur = slack/u
    for i = 1:r
        ui, vi = U[:, i], V[:, i]
        diagz = sigma[i]/2 + extra[i]
        nx = sqrt(diagz)
        ny = sigma[i]/(2nx)
        pure = extra[i]*(sigma[i]+extra[i])/diagz
        x, y = nx*ui, ny*vi
        pair = [x; y]
        k = L'*[x; -y]
        k2 = sum(abs2, k)
        # nx^2-ny^2 equals pure. Use the factored expressions when the
        # singular value nearly saturates the diagonal of the lifted dual.
        lambda = pure/k2
        f = L'*pair/u + L \ (E*pair)
        excess = sum(abs2, f-lambda*k)
        angle = sum(abs2, L'*[ui; vi])/2
        excess += (extra[i]/nx)^2/u * (sigma[i]*angle/k2)
        schur += excess + pure*sum(abs2, L \ (E*[zeros(R, r); vi]))
    end
    if q>r
        schur += alpha*gamma*sum(abs2, L \ (E*[zeros(R, r, q-r); Vperp]))
    end
    return ReducedNormScale(
        collect(s),
        collect(z),
        s[2:end]/u,
        sqrt(schur),
        j,
        Rt,
        (; L, Vwhite, r, q),
    )
end

function reduced_apply!(out, arr, sc::ReducedNormScale, mode)
    m, a = asmat(out), asmat(arr)
    for col in axes(a, 2)
        h0 = a[1, col]
        t = @view a[2:end, col]
        if mode === :forward
            tail = sc.Rt * (t - sc.s[2:end]*(h0/sc.s[1])) + sc.j*h0
            head = sc.delta*h0
        elseif mode === :invtrans
            tail = sc.Rt' \ t
            head = (h0 + dot(sc.v, t) - dot(sc.j, tail))/sc.delta
        else # inverse
            head = h0/sc.delta
            tail = sc.Rt \ (t-sc.j*head) + sc.v*head
        end
        m[1, col] = head
        m[2:end, col] .= tail
    end
    return out
end
nt_sqrt_prod!(y, x, sc::ReducedNormScale) = reduced_apply!(y, x, sc, :forward)
nt_invsqrt!(y, x, sc::ReducedNormScale) = reduced_apply!(y, x, sc, :invtrans)
function nt_prod!(y, x, sc::ReducedNormScale)
    m, a = asmat(y), asmat(x)
    for col in axes(a, 2)
        radial = a[1, col]/sc.s[1]
        t = a[2:end, col] - radial*sc.s[2:end]
        tail = sc.Rt' * (sc.Rt*t)
        m[1, col] = radial*sc.z[1] + dot(sc.z[2:end], t)/sc.s[1] - dot(sc.v, tail)
        m[2:end, col] .= radial*sc.z[2:end] + tail
    end
    return y
end
function nt_invprod!(y, x, sc::ReducedNormScale)
    return reduced_apply!(y, nt_invsqrt!(similar(y), x, sc), sc, :inverse)
end

nt_adjustment(sc, h, k, eta, tag) = nt_corr(sc, h, k)
nt_adjustment(sc::LiftScale, h, k, eta, tag) = lift_corrector(sc, tag)
jordan_reduced(a, b) = (a*b+b*a)/2
function nt_adjustment(sc::ReducedNormScale, h, k, eta, tag)
    u = sc.s[1]
    radial = h[1]/u
    t = h[2:end] - radial*sc.s[2:end]
    b = sc.block
    if hasproperty(b, :bp)
        rp, rm = radial .+ t ./ b.ap, radial .- t ./ b.am
        dp = eta ./ b.ap .- b.bp .* (1 .+ rp)
        dm = eta ./ b.am .- b.bm .* (1 .+ rm)
        tail = rm .* dm .- rp .* dp
    else
        r, q = b.r, b.q
        R = eltype(b.L)
        H = Cones.vec_copyto!(zeros(R, r, q), t)
        A = [zeros(R, r, r) H; H' zeros(R, q, q)]
        a = radial*I + Hermitian(b.L \ A / b.L')
        db = eta*I - b.Vwhite - jordan_reduced(a, b.Vwhite)
        C = -(b.L' \ jordan_reduced(a, db) / b.L)
        tail = Cones.vec_copyto!(similar(t), 2 .* C[1:r, (r + 1):end])
    end
    # The signed scalar block has no tail. Contract the signed second-order
    # equation with s to recover the head, including its scalar correction.
    return [(-dot(h, k)-dot(sc.s[2:end], tail))/u; tail]
end

struct SignedWSOSScale{F, B}
    U::F
    blocks::B
end
nt_sqrt_prod!(y, x, sc::SignedWSOSScale) = mul!(y, sc.U, x)
nt_invsqrt!(y, x, sc::SignedWSOSScale) = copyto!(y, sc.U' \ x)
nt_prod!(y, x, sc::SignedWSOSScale) = mul!(y, sc.U', sc.U*x)
nt_invprod!(y, x, sc::SignedWSOSScale) = copyto!(y, sc.U \ (sc.U' \ x))

function reduced_wsos_pencils(c, x, P)
    components = [P'*(v .* P) for v in eachcol(reshape(x, c.U, c.R))]
    center = first(components)
    edges = hcat(components[2:end]...)
    return [center edges; edges' kron(Matrix(I, c.R-1, c.R-1), center)], center
end

function reduced_scale(c::Cones.WSOSInterpEpiNormEucl{T}, s, z, mu) where {T}
    rt = sqrt(mu)
    d = rt * Cones.inv_hess_prod!(similar(s), z/rt + Cones.grad(c), c)
    n = length(s)
    units = Matrix{T}(I, n, n)
    blocks = NamedTuple[]
    cols = Matrix{T}[]
    weights = T[]
    for P in c.Ps
        Xs = reduced_wsos_pencils(c, s, P)
        As = [reduced_wsos_pencils(c, e, P) for e in eachcol(units)]
        Ds = reduced_wsos_pencils(c, d, P)
        for (idx, weight) in enumerate((1, 2-c.R))
            iszero(weight) && continue
            L = cholesky(Hermitian(Xs[idx])).L
            V = mu * (I + Hermitian(L \ Ds[idx] / L'))
            Z = cholesky(Hermitian(V)).L
            basis = [L \ A[idx] / L' for A in As]
            push!(cols, hcat((vec(D*Z) for D in basis)...))
            push!(weights, weight)
            push!(blocks, (; weight, V, basis))
        end
    end
    # Work in positive-Gram QR coordinates before the signed downdate.
    R = UpperTriangular(Matrix(qr(vcat((B for (B, w) in zip(cols, weights) if w>0)...)).R))
    M = Matrix{T}(I, n, n)
    for (B, w) in zip(cols, weights)
        if w < 0
            N = B / R
            M .+= w .* (N' * N)
        end
    end
    U = UpperTriangular(cholesky(Symmetric(M)).U * R)
    return SignedWSOSScale(U, blocks)
end

function nt_adjustment(sc::SignedWSOSScale, h, k, eta, tag)
    out = zero(h)
    for b in sc.blocks
        a = sum(x*D for (x, D) in zip(h, b.basis))
        db = eta*I - b.V - jordan_reduced(a, b.V)
        C = -jordan_reduced(a, db)
        out .+= b.weight .* [dot(D, C) for D in b.basis]
    end
    return out
end
