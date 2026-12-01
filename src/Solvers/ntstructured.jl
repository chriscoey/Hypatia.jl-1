# Reconstructed NT on the same native-coordinate Gram and solve paths as QRChol.
# The opaque metric owns its matrix and factor. The barrier remains at the
# accepted point, with its Hessian factor intact for the next proximity search.
struct MatrixSampleFrame{V,C}
    V::V
    cone::C
end
structured_frames(c) = native_frames(c)
structured_frames(c::Cones.WSOSInterpPosSemidefTri) =
    [MatrixSampleFrame(V,c) for V in c.ΛFLP]
frame_rotate(f::MatrixSampleFrame,J) = MatrixSampleFrame(J'*f.V,f.cone)

function frame_apply(f::MatrixSampleFrame,h)
    c, V = f.cone, f.V
    U = c.U
    work = zero(V)
    for j in 1:c.R, i in 1:j
        a = (i-1)*U+1:i*U
        b = (j-1)*U+1:j*U
        block = Cones.block_idxs(U,Cones.svec_idx(j,i))
        @views if i == j
            work[:,a] .+= V[:,a] .* h[block]'
        else
            weights = h[block]' ./ c.rt2
            work[:,a] .+= V[:,b] .* weights
            work[:,b] .+= V[:,a] .* weights
        end
    end
    return herm(work*V')
end
function frame_adj(f::MatrixSampleFrame,Y)
    out = zeros(eltype(f.V),f.cone.dim)
    Cones.block_diag_prod!(out,f.V,Y*f.V,f.cone)
    return out
end

frame_data(f::Union{MatrixSampleFrame,SampleFrame}) = f.V
function native_gram!(M,frames,c::Cones.LinMatrixIneq)
    Cones.weighted_hess!(M,only(frames).coeffs,c)
end
function native_gram!(M,frames,c)
    Cones.weighted_hess!(M,frame_data.(frames),c)
end

mutable struct NativeNTMetric{T,C,B}
    M::Symmetric{T,Matrix{T}}
    fact::Union{Nothing,Factorization{T}}
    central::Bool
    stable_residual::Bool
    cone::C
    scratch::B
end
const StructuredNT = ReconScale{F,B,U,T} where {F,B,U<:NativeNTMetric,T}

block_eigen!(B) = eigen!(Hermitian(B))
block_eigen!(B::Matrix{T}) where {T<:LinearAlgebra.BlasFloat} =
    Eigen(LAPACK.syevd!('V','U',B)...)

function structured_nt(c,frames,Bs,mu,central)
    if central
        # The initial pair has certificate I in the native whitening frame.
        # Both Newton and proximity can use the same native Hessian and factor.
        M = Cones.hess(c)
        metric = NativeNTMetric(M,nothing,true,false,c,Bs)
        base = [ones(eltype(c.point),size(B,1)) for B in Bs]
        return ReconScale(frames,base,metric,sqrt(mu),false)
    end
    eig = block_eigen!.(Bs)
    if any(e -> minimum(e.values)<=0,eig)
        RECON_FAILURE[] = "certificate_spectrum"
        throw(ReconMetricFailure())
    end
    base = [sqrt.(e.values) for e in eig]
    basis = [frame_rotate(f,e.vectors * Diagonal(sqrt.(v))) for (f,e,v) in zip(frames,eig,base)]
    M = Symmetric(Matrix{eltype(c.point)}(undef,c.dim,c.dim))
    native_gram!(M.data,basis,c)
    # Use the master's cancellation check on the compressed metric in the
    # iterative-refinement row, with the actual complementarity as reference.
    target = dot(c.point,c.dual_point)/sqrt(mu)
    stable = abs(dot(c.point,M,c.point)/target-1) > c.dim*sqrt(eps(eltype(c.point)))
    metric = NativeNTMetric(M,nothing,false,stable,c,Bs)
    return ReconScale(basis,base,metric,sqrt(mu),false)
end
function native_factor!(metric)
    if metric.fact === nothing
        if metric.central
            Cones.update_hess_fact(metric.cone)
            metric.fact = metric.cone.hess_fact
        else
            metric.fact = posdef_fact_copy!(similar(metric.M),metric.M,false)
        end
        if !issuccess(metric.fact)
            RECON_FAILURE[] = "native_metric_factor"
            throw(ReconMetricFailure())
        end
        nt_count!(metric.fact isa Cholesky ? :metric_chol : :metric_ldl)
    end
    return metric.fact
end

nt_use_sqrt(n,c,sc) = sc isa NTReferenceBlock || Cones.use_sqrt_hess_oracles(n,c)
function nt_use_sqrt(n,c,sc::StructuredNT)
    # Ask exactly the same width/cache question as the native barrier.
    # Only a Cholesky of the *weighted* metric can provide its square root.
    use = Cones.use_sqrt_hess_oracles(n,c) && native_factor!(sc.U) isa Cholesky
    nt_count!(use ? :metric_sqrt_path : :metric_product_path)
    return use
end
nt_prod!(out,x,sc::StructuredNT) = mul!(out,sc.U.M,x)
nt_invprod!(out,x,sc::StructuredNT) = ldiv!(out,native_factor!(sc.U),x)
nt_sqrt_prod!(out,x,sc::StructuredNT) = mul!(out,native_factor!(sc.U).U,x)
nt_invsqrt!(out,x,sc::StructuredNT) = ldiv!(out,native_factor!(sc.U).L,x)
nt_refine_prod!(out,x,sc) = nt_prod!(out,x,sc)
function nt_refine_prod!(out,x,sc::StructuredNT)
    sc.U.stable_residual || return nt_prod!(out,x,sc)
    fill!(out,0)
    for f in sc.frames
        out .+= frame_adj(f,frame_apply(f,x))
    end
    return out
end

# Matrix image, then extraction of the diagonal of V' * Y * V. These
# temporaries are also used by the cone for its third directional derivative.
function sample_image!(A,work,V,h)
    @. work = V * h'
    mul!(A,work,V')
    LinearAlgebra.copytri!(A,'U')
    return A
end
function sample_adjoint_add!(out,work,V,Y)
    mul!(work,Symmetric(Y),V)
    @inbounds for j in eachindex(out)
        @views out[j] += dot(V[:,j],work[:,j])
    end
    return out
end

function sample_corrector(sc,ds,center,c)
    t = time_ns()
    out = zeros(eltype(ds),length(ds))
    for k in eachindex(sc.frames)
        V, b = sc.frames[k].V, sc.base[k]
        A, work = c.tempLL2[k], c.tempLU[k]
        sample_image!(A,work,V,ds)
        Y = sc.U.scratch[k]
        outer_prod!(A,Y,true,false)
        # With v = sqrt(mu) diag(center/b - b) - A, the Jordan
        # adjustment is A - center D^-1 A D^-1 + L_D^-1(A^2)/sqrt(mu).
        @inbounds for j in eachindex(b), i in 1:j
            coeff = center ? 1-inv(b[i]*b[j]) : one(eltype(b))
            Y[i,j] = coeff*A[i,j] + 2*Y[i,j]/(sc.rtmu*(b[i]+b[j]))
        end
        sample_adjoint_add!(out,work,V,Y)
    end
    recon_time!(:corrector,t)
    return out
end
function recon_corrector(sc::StructuredNT,ds,center)
    sc.U.cone isa Cones.WSOSInterpNonnegative && return sample_corrector(sc,ds,center,sc.U.cone)
    return recon_general_corrector(sc,ds,center)
end
structured_certificates(c,frames,h) = [frame_apply(f,h)+I for f in frames]
function structured_certificates(c::Cones.WSOSInterpNonnegative,frames,h)
    return [begin
        B = similar(c.tempLL2[k])
        sample_image!(B,c.tempLU[k],f.V,h)
        @inbounds for j in axes(B,1)
            B[j,j] += 1
        end
        B
    end for (k,f) in enumerate(frames)]
end

frame_first_matrix(f::CoeffFrame) = first(f.coeffs)
frame_first_matrix(f::Union{MatrixSampleFrame,SampleFrame}) = f.V
function identity_certificates(frames)
    return [begin
        A = frame_first_matrix(f)
        Matrix{eltype(A)}(I,size(A,1),size(A,1))
    end for f in frames]
end
