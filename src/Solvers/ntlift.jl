# Carried Gram matrices for the dense QR/Cholesky and combined-step spike.
const LiftCone = Union{Cones.LinMatrixIneq, Cones.WSOSInterpPosSemidefTri, Cones.WSOSInterpNonnegative{T,T} where T}
const LIFT_VARIANT = 20
const LIFT_GENERIC = 21 # V6 on the same cones, including the opposite orientation
const LIFT_STATE = IdDict{Any,Any}()
const LIFT_REPAIR = Ref(:relative) # :none, :fixed (initial geometry), or :relative
const LIFT_RIGHT_INV = IdDict{Any,Any}()
const LIFT_AUDIT = Ref(true)
const LIFT_SEARCH = NamedTuple[]
const LIFT_TRACE = NamedTuple[]
lift_mats(c::Cones.LinMatrixIneq) = c.is_sparse ? c.sparseAs : c.denseAs
herm(X) = Matrix(Hermitian((X + X') / 2))

lift_map(c::Cones.LinMatrixIneq, x) = [herm(sum(v * A for (v,A) in zip(x, lift_mats(c))))]
lift_map(c::Cones.WSOSInterpNonnegative, x) = [herm(P' * (x .* P)) for P in c.Ps]
lift_adj(c::Cones.LinMatrixIneq, Y) = [real(dot(A, only(Y))) for A in lift_mats(c)]
lift_adj(c::Cones.WSOSInterpNonnegative, Y) =
    sum(vec(sum((P * B) .* P, dims = 2)) for (P,B) in zip(c.Ps,Y))

struct LiftBlock{T,R}
    D::Matrix{R} # D*S*D' = diag(lam), W = D'*D
    lam::Vector{T}
end

function lift_block(S, Z)
    L = cholesky(Hermitian(S)).L
    U = cholesky(Hermitian(Z)).U
    f = svd(U * L)
    D = Diagonal(inv.(sqrt.(f.S))) * (f.U' * U)
    return LiftBlock(D, f.S)
end

# A'*P(W)*A via the Gram matrix of D*A_i*D'. For real WSOS the
# columns for a given interpolation row are rank-one in each block.
function lift_metric(c::Cones.LinMatrixIneq, blocks)
    D = only(blocks).D
    V = hcat([vec(herm(D * A * D')) for A in lift_mats(c)]...)
    return Symmetric(real(V' * V))
end
function lift_metric(c::Cones.WSOSInterpNonnegative, blocks)
    return Symmetric(sum(begin
        V = P * b.D'
        abs2.(V * V')
    end for (P,b) in zip(c.Ps,blocks)))
end

# Columns in the lifted Frobenius inner product for relative Gram repair.
function lift_columns(c::Cones.LinMatrixIneq, D)
    return hcat([vec(herm(only(D) * X * only(D)')) for X in lift_mats(c)]...)
end
function lift_columns(c::Cones.WSOSInterpNonnegative, D)
    return vcat([begin
        V = d * P'
        hcat([vec(v*v') for v in eachcol(V)]...)
    end for (P,d) in zip(c.Ps,D)]...)
end
real_columns(V) = eltype(V) <: Real ? V : vcat(real(V),imag(V))
# QR recovers a square root when forming a normal matrix loses rank.
function lift_qr(c, blocks, T)
    V = hcat([vcat([vec(b.D * X * b.D') for (b,X) in
        zip(blocks,lift_map(c,e))]...) for e in eachcol(Matrix{T}(I,c.dim,c.dim))]...)
    return qr(real_columns(V)).R
end

struct LiftScale{C,B,Z,F}
    cone::C
    blocks::B
    Z::Z
    U::F
    scaled_rhs::Dict{Symbol,Z}
    dirs::Dict{Symbol,Z}
end
function lift_scale(c, p, q, mu)
    S = lift_map(c,p)
    Z = get!(LIFT_STATE,c) do
        [Matrix(inv(cholesky(Hermitian(X)))) for X in S]
    end
    blocks = lift_block.(S,Z)
    M = lift_metric(c,blocks)
    fact = cholesky(M; check=false)
    U = if issuccess(fact)
        fact.U
    else
        nt_count!(:lift_qr)
        UpperTriangular(lift_qr(c,blocks,eltype(p)))
    end
    B = eltype(Z)
    rh = Dict{Symbol,typeof(Z)}()
    rh[:pred] = [B(Diagonal(-b.lam)) for b in blocks]
    rh[:cent] = [B(Diagonal(mu ./ b.lam - b.lam)) for b in blocks]
    return LiftScale(c,blocks,Z,U,rh,Dict{Symbol,typeof(Z)}())
end

nt_prod!(out,x,sc::LiftScale) = mul!(out,sc.U',sc.U * x)
nt_sqrt_prod!(out,x,sc::LiftScale) = mul!(out,sc.U,x)
nt_invprod!(out,x,sc) = copyto!(out,sc.fact \ x)
nt_invsqrt!(out,x,sc) = copyto!(out,sc.fact.L \ x)
nt_invprod!(out,x,sc::LiftScale) = copyto!(out,sc.U \ (sc.U' \ x))
nt_invsqrt!(out,x,sc::LiftScale) = copyto!(out,sc.U' \ x)

function lift_capture!(solver, dir, tag)
    for (k,c) in enumerate(solver.model.cones)
        sc = nt_get(c)
        sc isa LiftScale || continue
        Dp = lift_map(c,dir.primal_views[k])
        dz = typeof(sc.Z)()
        corr = typeof(sc.Z)()
        for (b,X,r) in zip(sc.blocks,Dp,sc.scaled_rhs[tag])
            a = herm(b.D * X * b.D')
            v = herm(r - a)
            push!(dz,herm(b.D' * v * b.D))
            if tag in (:pred,:cent)
                push!(corr,herm(-(a*v + v*a) ./ (b.lam .+ b.lam')))
            end
        end
        sc.dirs[tag] = dz
        tag in (:pred,:cent) && (sc.scaled_rhs[Symbol(tag,:adj)] = corr)
    end
end

function lift_corrector(sc,tag)
    return lift_adj(sc.cone, [herm(b.D' * r * b.D) for (b,r) in
        zip(sc.blocks,sc.scaled_rhs[tag])])
end

function lift_candidate(sc, a, stepper)
    d = sc.dirs
    if stepper.cent_only
        cand = sc.Z + a*d[:cent]
        stepper.unadj_only || (cand += a^2*d[:centadj])
    else
        h = 1-a
        cand = sc.Z + a*d[:pred] + h*d[:cent]
        stepper.unadj_only || (cand += a^2*d[:predadj] + h^2*d[:centadj])
    end
    return cand
end

# Correct the projection residual in the current Gram geometry or, for
# comparison, in the fixed geometry of the central initial point.
function lift_repair!(sc, Z, q)
    c = sc.cone
    r = q - lift_adj(c,Z)
    raw = norm(r) / norm(q)
    if LIFT_REPAIR[] == :relative && !iszero(raw)
        ls, fact, m = get!(LIFT_RIGHT_INV,c) do
            ls = [cholesky(Hermitian(z)).L for z in sc.Z]
            V = lift_columns(c,[l' for l in ls])
            nt_count!(:repair_qr)
            (ls,qr(real_columns(V)),size(V,1))
        end
        # If B = Q*R maps h to vec(L'*A(h)*L), then B'*y = r
        # has minimum-norm solution y = Q*(R'\r), using thin Q.
        coords = zeros(eltype(q),size(fact.Q,1))
        coords[1:length(r)] .= fact.R' \ r
        y = fact.Q * coords
        if eltype(first(Z)) <: Complex
            y = complex.(view(y,1:m),view(y,m+1:2m))
        end
        off = 0
        for (z,l) in zip(Z,ls)
            h = reshape(view(y,off+1:off+length(z)),size(z))
            z .+= herm(l * h * l')
            off += length(z)
        end
    elseif LIFT_REPAIR[] == :fixed && !iszero(raw)
        Fs, cf = get!(LIFT_RIGHT_INV,c) do
            p0 = Cones.set_initial_point!(similar(q),c)
            S0 = lift_map(c,p0)
            D = [Matrix(inv(cholesky(Hermitian(X)).L)) for X in S0]
            bs = [LiftBlock(d,ones(eltype(q),size(d,1))) for d in D]
            ([herm(d' * d) for d in D],cholesky(lift_metric(c,bs)))
        end
        Y = lift_map(c,cf \ r)
        for (z,f,y) in zip(Z,Fs,Y)
            z .+= herm(f * y * f)
        end
    end
    return raw
end

# Project the actual whitened complementarity on the orthogonal complement
# of the whitened pencil by thin QR. No subtraction of nearly equal norms.
lift_basis(c::Cones.LinMatrixIneq, L) =
    hcat([vec(herm(only(L) \ A / only(L)')) for A in lift_mats(c)]...)
function lift_basis(c::Cones.WSOSInterpNonnegative, L)
    return vcat([begin
        V = f \ P'
        hcat([vec(v*v') for v in eachcol(V)]...)
    end for (P,f) in zip(c.Ps,L)]...)
end
function lift_proximity(c, S, Z, mu)
    factors = [cholesky(Hermitian(X);check=false) for X in S]
    all(issuccess,factors) || return (NaN,NaN)
    L = [f.L for f in factors]
    e = vcat([vec(herm(f' * z * f / mu - I)) for (f,z) in zip(L,Z)]...)
    V = lift_basis(c,L)
    if !(eltype(V) <: Real)
        V = vcat(real(V),imag(V))
        e = vcat(real(e),imag(e))
    end
    rotated = qr(V).Q' * e
    return (norm(e),norm(view(rotated,c.dim+1:length(e))))
end

function lift_accept!(model, stepper, a)
    blocks = [(k,c,nt_get(c)) for (k,c) in enumerate(model.cones) if nt_get(c) isa LiftScale]
    candidates = [lift_candidate(sc,a,stepper) for (_,_,sc) in blocks]
    cand = stepper.temp
    raw = [lift_repair!(sc,Z,cand.dual_views[k]) for ((k,c,sc),Z) in zip(blocks,candidates)]
    all(Zs -> all(Z -> isposdef(Hermitian(Z)),Zs),candidates) || return false
    mu = (sum(stepper.searcher.szk) + cand.tau[]*cand.kap[]) / stepper.searcher.nup1
    for ((k,c,sc),Z,r0) in zip(blocks,candidates,raw)
        LIFT_STATE[c] = Z
        LIFT_AUDIT[] || continue
        q = cand.dual_views[k]
        err = norm(lift_adj(c,Z) - q) / norm(q)
        S = lift_map(c,cand.primal_views[k])
        # Cholesky of freshly reconstructed S can disagree with the barrier near
        # roundoff. Keep this diagnostic out of acceptance.
        full,hidden = lift_proximity(c,S,Z,mu)
        proj2 = Cones.get_proxsqr(c,inv(sqrt(mu)),stepper.searcher.use_max_prox)
        push!(LIFT_TRACE,(iter=NT_ITER[],k=k,eq=err,full=full,
            proj=sqrt(proj2),hidden=hidden,raw_eq=r0))
    end
    return true
end
