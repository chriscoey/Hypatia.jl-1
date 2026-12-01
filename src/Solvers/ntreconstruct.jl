# One-point certificate in the normalized barrier coordinates. Frame operations
# map native vectors to whitened matrix blocks and apply the real trace adjoint.
const RECON_NT = 22
const RECON_HKM = 23
reconstructing() = NT_VARIANT[] in (RECON_NT,RECON_HKM)
const RECON_CERT = IdDict{Any,Any}()
const RECON_STATS = Dict{Symbol,UInt64}()
const RECON_POINTS = NamedTuple[]
const RECON_FAILURE = Ref("")
const RECON_AUDIT = Ref(true)
const RECON_OBSERVE = Ref(false) # passive checks on other policies
const RECON_CAPTURE = Ref{Any}(nothing)
const RECON_METRIC_INSPECT = Ref{Any}(nothing) # pointwise replay for the costing experiment
const RECON_FACTOR = Ref(:default) # fixed for a solve, with explicit Round 2 controls
recon_factor(hkm) = RECON_FACTOR[] == :default ? (hkm ? :qr : :native) : RECON_FACTOR[]
recon_time!(key,t) = (RECON_STATS[key] = get(RECON_STATS,key,UInt64(0)) + (time_ns()-t))
function recon_reset!()
    empty!(RECON_CERT)
    empty!(RECON_POINTS)
    empty!(RECON_STATS)
    RECON_FAILURE[] = ""
end

struct CoeffFrame{V}
    coeffs::V
end
struct SampleFrame{V}
    V::V # columns are whitened interpolation rows
end
frame_apply(f::CoeffFrame,h) = herm(sum(x*A for (x,A) in zip(h,f.coeffs)))
frame_adj(f::CoeffFrame,Y) = [real(dot(A,Y)) for A in f.coeffs]
frame_apply(f::SampleFrame,h) = herm((f.V .* h') * f.V')
frame_adj(f::SampleFrame,Y) = vec(real.(sum(conj.(f.V) .* (Y*f.V),dims=1)))
frame_rotate(f::CoeffFrame,J) = CoeffFrame([herm(J'*A*J) for A in f.coeffs])
frame_rotate(f::SampleFrame,J) = SampleFrame(J'*f.V)
frame_gram(f::SampleFrame) = abs2.(f.V'*f.V)
frame_hkm(f::SampleFrame,B) = real.((f.V'*f.V) .* conj.(f.V'*(B*f.V)))
coeff_columns(f::CoeffFrame) = hcat(vec.(f.coeffs)...)
frame_gram(f::CoeffFrame) = (V=coeff_columns(f); real(V'*V))
function frame_hkm(f::CoeffFrame,B)
    V = coeff_columns(f)
    BV = hcat([vec(B*A) for A in f.coeffs]...)
    return real(V'*BV)
end
# Fixed, positive Gram factor in matrix-entry coordinates. This is an
# alternative experimental assembly policy, selected before solving.
embedding(f::CoeffFrame,U) = hcat([vec(U*A) for A in f.coeffs]...)
function embedding(f::SampleFrame,U)
    V, UV = f.V, U*f.V
    return hcat([vec(u*v') for (u,v) in zip(eachcol(UV),eachcol(V))]...)
end

# NT rotates Hermitian matrices into Hermitian matrices. Pack the upper
# triangle isometrically, including sqrt(2) on off-diagonal entries.
function nt_embedding(f::CoeffFrame)
    A = first(f.coeffs)
    T = real(eltype(A))
    V = Matrix{T}(undef,Cones.svec_length(eltype(A),size(A,1)),length(f.coeffs))
    for (k,X) in enumerate(f.coeffs)
        Cones.smat_to_svec!(view(V,:,k),X,sqrt(T(2)))
    end
    return V
end
function nt_embedding(f::SampleFrame)
    V = f.V
    m,n = size(V)
    out = similar(V,Cones.svec_length(m),n)
    rt2 = sqrt(eltype(V)(2))
    @inbounds for k in 1:n
        row = 1
        for j in 1:m
            for i in 1:j-1
                out[row,k] = rt2*(V[i,k]*V[j,k])
                row += 1
            end
            out[row,k] = abs2(V[j,k])
            row += 1
        end
    end
    return out
end
hkm_embedding(f::CoeffFrame,U) = real_columns(embedding(f,U))
function hkm_embedding(f::SampleFrame,U)
    V,UV = f.V,U*f.V
    m,n = size(V)
    out = similar(V,m*m,n)
    @inbounds for k in 1:n, j in 1:m, i in 1:m
        out[i+(j-1)*m,k] = UV[i,k]*V[j,k]
    end
    return out
end

native_frames(c::Cones.LinMatrixIneq) =
    [CoeffFrame(c.is_sparse ? c.sparsesumAinvAs : c.densesumAinvAs)]
native_frames(c::Cones.WSOSInterpNonnegative) = SampleFrame.(c.ΛFLP)
function matrix_coefficients(c,V)
    U, R = c.U, c.R
    return [begin
        a = view(V,:,(i-1)*U+k)
        b = view(V,:,(j-1)*U+k)
        i==j ? a*a' : (a*b'+b*a')/c.rt2
    end for i in 1:R for j in 1:i for k in 1:U]
end
native_frames(c::Cones.WSOSInterpPosSemidefTri) =
    [CoeffFrame(matrix_coefficients(c,V)) for V in c.ΛFLP]

# Small matrix WSOS comparison. The scalar WSOS path stays rank-one.
function matrix_pencils(c)
    return [CoeffFrame(matrix_coefficients(c,kron(Matrix{eltype(P)}(I,c.R,c.R),P'))) for P in c.Ps]
end
lift_map(c::Cones.WSOSInterpPosSemidefTri,h) = [frame_apply(f,h) for f in matrix_pencils(c)]
lift_adj(c::Cones.WSOSInterpPosSemidefTri,Y) = sum(frame_adj(f,y) for (f,y) in zip(matrix_pencils(c),Y))
function lift_columns(c::Cones.WSOSInterpPosSemidefTri,Ds)
    return vcat([coeff_columns(frame_rotate(f,D')) for (f,D) in zip(matrix_pencils(c),Ds)]...)
end
function lift_metric(c::Cones.WSOSInterpPosSemidefTri,blocks)
    V = lift_columns(c,[b.D for b in blocks])
    return Symmetric(V'*V)
end
lift_basis(c::Cones.WSOSInterpPosSemidefTri,L) = lift_columns(c,inv.(L))

function recon_snapshot!(model,point,mu,iter)
    for (k,c) in enumerate(model.cones)
        c isa LiftCone || continue
        t = time_ns()
        structured = reconstructing() && recon_factor(NT_VARIANT[] == RECON_HKM) == :native
        frames = structured ? structured_frames(c) : native_frames(c)
        # At the initial central pair the residual vanishes analytically.
        u = iter==0 ? zeros(eltype(c.point),c.dim) : c.vec2
        Bs = if structured && iszero(iter)
            identity_certificates(frames)
        elseif structured
            structured_certificates(c,frames,u)
        else
            [frame_apply(f,u)+I for f in frames]
        end
        reconstructing() && (RECON_CERT[c] = (frames,Bs,iszero(iter)))
        recon_time!(:reconstruct,t)
        t = time_ns()
        bad = count(B -> !(all(isfinite,B) && isposdef(Hermitian(B))),Bs)
        recon_time!(:check,t)
        if RECON_AUDIT[] || bad>0
            theta = iter==0 ? 0.0 : sqrt(abs(dot(c.vec1,u)))
            full = sqrt(sum(B->norm(B-I)^2,Bs))
            q = point.dual_views[k]
            adj = sum(frame_adj(f,B) for (f,B) in zip(frames,Bs))
            reladj = norm(sqrt(mu)*adj-q)/norm(q)
            if RECON_CAPTURE[] !== nothing && (full>=0.99 || bad>0)
                RECON_CAPTURE[](iter,c,point.primal_views[k],q,mu,theta,full,Bs,bad)
            end
            push!(RECON_POINTS,(iter=iter,cone=k,blocks=length(Bs),nonpd=bad,
                theta=theta,full=full,reladj=reladj,
                min_eig=all(B -> all(isfinite,B), Bs) ?
                    minimum(B -> eigmin(Hermitian(B)), Bs) : NaN))
        end
        if bad>0
            RECON_FAILURE[] = "certificate"
        end
    end
end

struct ReconScale{F,B,U,T}
    frames::F
    base::B # Gram in whitened HKM coordinates, eigenvalue square roots for NT
    U::U
    rtmu::T
    hkm::Bool
end
struct ReconMetricFailure <: Exception end

function recon_scaling(c,mu,hkm)
    t = time_ns()
    frames,Bs,central = pop!(RECON_CERT,c)
    policy = recon_factor(hkm)
    # In the normalized cone frame T_p, the certificate is C = B / mu.
    # NT uses the Hermitian Gram of C^(1/4) T_p(h) C^(1/4), in its eigenbasis.
    # HKM uses the real Gram of chol(C).U * T_p(h).
    if policy == :native
        hkm && throw(ArgumentError("native factor experiment is for reconstructed NT"))
        sc = structured_nt(c,frames,Bs,mu,central)
        recon_time!(:assembly,t)
        return sc
    elseif hkm
        basis, base = frames, Bs
    else
        eig = eigen.(Hermitian.(Bs))
        if any(e -> minimum(e.values) <= 0, eig)
            RECON_FAILURE[] = "certificate_spectrum"
            throw(ReconMetricFailure())
        end
        base = [sqrt.(e.values) for e in eig]
        basis = [frame_rotate(f,e.vectors * Diagonal(sqrt.(v))) for (f,e,v) in zip(frames,eig,base)]
    end
    if policy in (:qr,:fullqr)
        if policy == :fullqr
            V = real_columns(vcat([embedding(f,hkm ? cholesky(Hermitian(B)).U : I) for (f,B) in zip(basis,Bs)]...))
        elseif hkm
            V = vcat([hkm_embedding(f,cholesky(Hermitian(B)).U) for (f,B) in zip(basis,Bs)]...)
        else
            V = vcat(nt_embedding.(basis)...)
        end
        U = UpperTriangular(qr!(V).R)
        if any(d -> !isfinite(d) || iszero(d),diag(U))
            RECON_FAILURE[] = "metric_qr"
            throw(ReconMetricFailure())
        end
    elseif policy == :chol
        M = hkm ? sum(frame_hkm(f,B) for (f,B) in zip(basis,Bs)) : sum(frame_gram,basis)
        fact = cholesky(Symmetric(M);check=false)
        if !issuccess(fact) && RECON_METRIC_INSPECT[] !== nothing
            RECON_METRIC_INSPECT[](c,frames,Bs,basis,M,fact)
        end
        if !issuccess(fact)
            RECON_FAILURE[] = "metric_cholesky"
            recon_time!(:assembly,t)
            throw(ReconMetricFailure())
        end
        U = fact.U
    else
        throw(ArgumentError("unknown reconstructed metric factor policy $(RECON_FACTOR[])"))
    end
    recon_time!(:assembly,t)
    return ReconScale(basis,base,U,sqrt(mu),hkm)
end

nt_prod!(out,x,sc::ReconScale) = mul!(out,sc.U',sc.U*x)
nt_sqrt_prod!(out,x,sc::ReconScale) = mul!(out,sc.U,x)
nt_invprod!(out,x,sc::ReconScale) = copyto!(out,sc.U \ (sc.U' \ x))
nt_invsqrt!(out,x,sc::ReconScale) = copyto!(out,sc.U' \ x)
recon_corrector(sc,ds,center) = recon_general_corrector(sc,ds,center)
function recon_general_corrector(sc,ds,center)
    t = time_ns()
    # Recover the dual matrix direction v at the same target as this pure
    # step, then apply the projected quadratic product in its own scaling.
    result = sum(begin
        a = frame_apply(f,ds)
        if sc.hkm
            v = sc.rtmu*(center*I-B) - herm(B*a)
            C = -herm(a*v)/sc.rtmu
        else
            v = sc.rtmu*Diagonal((center ? inv.(B) : zero(B)) - B) - a
            C = -(a*v+v*a) ./ (sc.rtmu .* (B .+ B'))
        end
        frame_adj(f,herm(C))
    end for (f,B) in zip(sc.frames,sc.base))
    recon_time!(:corrector,t)
    return result
end
nt_adjust(sc,ds,dz,center) = nt_corr(sc,ds,dz)
nt_adjust(sc::LiftScale,ds,dz,center) = lift_corrector(sc,center ? :centadj : :predadj)
nt_adjust(sc::ReconScale,ds,dz,center) = recon_corrector(sc,ds,center)

include("ntstructured.jl")
