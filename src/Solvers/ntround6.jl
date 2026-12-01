# The QRChol metric lives at w in the sole live cone. Its native products use
# the same width/factor policy as master. Structured Gram coordinates are only
# needed for balancing and applying the cubic oracle, never for Schur columns.
struct NTNativePolish{C,R,T}
    cone::C
    root::R
    p::Vector{T}
    q::Vector{T}
    rtmu::T
    alpha::T
    ell::T
    residual::Vector{T}       # q - H(w)p, in the normalized pair
    dual_axis::Vector{T}      # q / sqrt(ell)
    hess_axis::Vector{T}      # H(w)p / sqrt(p'H(w)p)
    axis_diff::Vector{T}
    factor_axis::Vector{T}    # normalized native R*p, empty on product path
    jleft::Vector{T}          # structured Gram coordinates for P inverse
    jright::Vector{T}
    jden::T
    displacement::Vector{T}
    modified::Bool
    factored::Bool
    factor_right::Vector{T}
    division::Union{Nothing,Cholesky{T,Matrix{T}}}
end

# In Gram coordinates E = B_white[delta,.], B_white[rv,.] = I for rv=R*w.
# Symmetry determines the remaining entries from two quadratic probes.
function nt_small_division(c,R,rv,delta)
    n=length(rv)
    nr=norm(rv)
    q1=rv/nr
    along=dot(q1,delta)
    radial=along/nr
    transverse=delta-along*q1
    transverse .-= dot(q1,transverse).*q1
    width=norm(transverse)
    D=Matrix{eltype(rv)}(I,n,n)
    D .*= 1+radial
    if !iszero(width)
        q2=transverse/width
        x2=gram_solve(R,q2)
        nt_count!(:division_setup_d3)
        col=gram_tsolve(R,Cones.dder3(c,x2))
        D .+= (width/nr).*(q1*q2' + q2*q1')
        D .+= (width*dot(q2,col)).*(q2*q2')
        if n==3
            q3=normalize(cross(q1,q2))
            nt_count!(:division_setup_d3)
            last=dot(x2,Cones.dder3(c,gram_solve(R,q3)))
            D .+= (width*dot(q3,col)).*(q2*q3'+q3*q2')
            D .+= (width*last).*(q3*q3')
        end
    end
    f=cholesky!(Symmetric(D);check=false)
    issuccess(f) || nt_breakdown(:small_division_cholesky)
    return f
end

# Install a square root without first rounding the normal matrix. QR is local to
# the base factor and is used only at widths where master requests a dense factor.
function nt_install_gram!(c,R,jt,jr)
    n=length(jt)
    base=Matrix{eltype(jt)}(undef,n,n)
    unit=zero(jt)
    for i in eachindex(unit)
        unit[i]=1
        base[:,i]=gram_mul(R,unit)
        unit[i]=0
    end
    f=qr!(base)
    axis=f.Q' * jt
    right=f.Q' * jr
    U=Matrix(f.R)
    all(isfinite,U) && all(!iszero,diag(U)) || nt_breakdown(:base_gram_qr)
    # Keep the usual positive diagonal convention of the native Cholesky.
    for i in 1:n
        if U[i,i]<0
            @views U[i,i:end] .*= -1
            axis[i] = -axis[i]
            right[i] = -right[i]
        end
    end
    c.hess_fact=Cholesky(U,'U',0)
    c.hess_fact_updated=true
    return axis,right
end

function nt_native_polish(c,trial,p,q,rtmu,alpha,width,variant)
    modified = variant in (33,35)
    factored = variant in (34,35)
    nt_load_w!(c,alpha*trial) || nt_breakdown(:radial_point)
    R=nt_r4_gram(c)
    rv=gram_at(R,c.point)
    delta=p-trial
    Rd=gram_mul(R,delta)
    Rp=rv/alpha + Rd
    rootb=norm(Rp)
    ell=dot(p,q)
    rootell=sqrt(ell)
    h=Cones.hess_prod!(similar(p),delta,c)
    h .-= Cones.grad(c)./alpha  # H(w)*(trial+delta), using homogeneity
    ha=h/rootb
    qa=q/rootell
    jt=Rp/rootb
    jr=gram_tsolve(R,qa)-jt
    right=eltype(p)[]
    axis=if factored && width >= length(p)
        nt_count!(:native_sqrt)
        root_axis,right=nt_install_gram!(c,R,jt,jr)
        root_axis
    elseif width>0 && Cones.use_sqrt_hess_oracles(width,c)
        nt_count!(:native_sqrt)
        normalize!(Cones.sqrt_hess_prod!(similar(p),p,c))
    else
        nt_count!(:native_product)
        eltype(p)[]
    end
    disp=alpha*Rd
    f=modified && length(p) in (2,3) ? nt_small_division(c,R,rv,disp) : nothing
    return NTNativePolish(c,R,p,q,rtmu,alpha,ell,q-h,qa,ha,qa-ha,axis,jt,jr,
        rootell/rootb,disp,modified,factored,right,f)
end

function nt_sqrt_prod!(out,arr,sc::NTNativePolish)
    Cones.sqrt_hess_prod!(out,arr,sc.cone)
    t,q=sc.factor_axis,sc.dual_axis
    if !isempty(sc.factor_right)
        # Both axes have been rotated with the same native triangular factor.
        # This keeps the contraction inside Gram coordinates.
        rr=sc.factor_right
        @inbounds for j in 1:size(out,2)
            d=zero(eltype(out))
            for i in eachindex(rr)
                d += rr[i]*out[i,j]
            end
            for i in eachindex(rr)
                out[i,j] += t[i]*d
            end
        end
        return out
    end
    # Apply (I-tt')R X + t(q'X) after one native batched product.
    @inbounds for j in 1:size(arr,2)
        dq=zero(eltype(out))
        for i in eachindex(q)
            dq += q[i]*arr[i,j]-t[i]*out[i,j]
        end
        for i in eachindex(q)
            out[i,j] += t[i]*dq
        end
    end
    return out
end

function nt_prod!(out,arr,sc::NTNativePolish)
    if sc.factored && arr isa AbstractVector
        v=nt_J(sc,gram_mul(sc.root,arr))
        copyto!(out,gram_tmul(sc.root,nt_Jt(sc,v)))
        return out
    end
    Cones.hess_prod!(out,arr,sc.cone)
    # qq' - hh' = (q-h)q' + h(q-h)' in energy-normalized coordinates.
    q,h,d=sc.dual_axis,sc.hess_axis,sc.axis_diff
    @inbounds for j in 1:size(arr,2)
        dq=dd=zero(eltype(out))
        for i in eachindex(q)
            dq += q[i]*arr[i,j]
            dd += d[i]*arr[i,j]
        end
        for i in eachindex(q)
            out[i,j] += d[i]*dq+h[i]*dd
        end
    end
    return out
end

function nt_native_divide(sc,b)
    !isnothing(sc.division) && return sc.division \ b
    e=nt_white_b(sc.cone,sc.root,sc.displacement,b,:division_d3)
    ee=nt_white_b(sc.cone,sc.root,sc.displacement,e,:division_d3)
    return b-e+ee
end

function nt_corr(sc::NTNativePolish,ds,dz)
    R=sc.root
    a=gram_mul(R,ds)
    b=nt_Jinv(sc,nt_Jtinv(sc,gram_tsolve(R,dz)))
    mixed=nt_white_b(sc.cone,R,a,b,:corr_d3)
    started=NT_PROFILE[] ? time_ns() : UInt64(0)
    div=nt_native_divide(sc,mixed)
    NT_PROFILE[] && (NT_DIV_NS[]+=time_ns()-started)
    cov=sc.alpha*gram_tmul(R,div)
    pairing=dot(sc.p,cov)
    if sc.modified
        cov .+= (pairing/sc.ell).*sc.residual
        pairing=dot(sc.p,cov) # project the computed result, including radial roundoff
    end
    target=dot(ds,dz)
    cov .+= ((target-pairing)/sc.ell).*sc.q
    all(isfinite,cov) || nt_breakdown(:nonfinite_correction)
    gaperr=abs(dot(sc.p,cov)-target)/max(one(eltype(ds)),norm(sc.p)*norm(cov),norm(ds)*norm(dz))
    NT_BLOCK_ERR[:gap_identity]=max(get(NT_BLOCK_ERR,:gap_identity,0.0),gaperr)
    return -cov/sc.rtmu
end
