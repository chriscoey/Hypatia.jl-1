#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
combined predict and center stepper
=#

# Round 7: each field changes one component of CombinedStepper.
Base.@kwdef struct LadderOptions
    point::Symbol = :none
    metric::Symbol = :hessian
    corrector::Symbol = :master
    division::Symbol = :none
    polish::Bool = false
    transport::Bool = false
    radial::Bool = false
    gram::Bool = false
    homogeneous::Bool = false
end
function ladder_rung(id)
    id = string(id)
    n = id in ("fifth", "transport", "exact") ? 3 : parse(Int, id)
    0 <= n <= 7 || throw(ArgumentError("unknown rung $id"))
    return LadderOptions(point = id == "fifth" ? :fifth : id == "exact" ? :exact :
        n == 0 ? :none : :N1, corrector = n >= 2 ? :mixed : :master,
        division = n >= 3 ? :degree2 : :none, polish = n >= 4, radial = n >= 5,
        gram = n >= 6, homogeneous = n >= 7, transport = id == "transport")
end

lh(c, x) = Cones.hess_prod!(similar(x), x, c)
li(c, x) = Cones.inv_hess_prod!(similar(x), x, c)
struct LadderEnergyFailure{T} <: Exception
    value::T
end
Base.showerror(io::IO,e::LadderEnergyFailure) = print(io,"Dikin squared norm = ",e.value)
function ladder_length(c,x)
    # Use the same accuracy-aware Hessian product as direction refinement.
    a = dot(x, Cones.hess_prod_slow!(similar(x), x, c))
    a >= 0 && isfinite(a) || throw(LadderEnergyFailure(a))
    return sqrt(a)
end
function ladder_cap(c,x,cap)
    n = ladder_length(c,x)
    return n > cap ? (cap/n)*x : x
end
function ladder_load!(c,x)
    nt_load_w!(c,x) || nt_breakdown(:point_feasibility)
    return x
end
# Normalized primal and dual coordinates. The cap is the same on both finite points.
function ladder_point(c,p,q,g,point)
    point == :none && return copy(p)
    if point == :exact
        w = ladder_exact(c,p,q)
        isnothing(w) || return w
    end
    h = -li(c,q+g)
    k = ladder_cap(c,h/2 + (3/8)*li(c,Cones.dder3(c,h)),2/5)
    u = p+k
    point == :fifth || return u
    d = ladder_length(c,k)
    ladder_load!(c,u)
    j = li(c,-Cones.grad(c) + lh(c,p-u) - q)/2
    tail = j + li(c,nt_mixed_q(c,k,j,:setup_d3))
    return u + ladder_cap(c,tail,max(0,(2/5-d)*(1-d)))
end

ladder_exact(c,p,q) = nothing
ladder_exact(::Cones.Nonnegative,p,q) = sqrt.(p ./ q)
function ladder_exact(c::Union{Cones.EpiNormEucl,Cones.EpiPerSquare},p,q)
    nt = nt_soc(c isa Cones.EpiPerSquare,p,q)
    isnothing(nt) && nt_breakdown(:nt_point)
    return sqrt(eltype(p)(2))*jinv(nt.rot,nt.u,nt.detu)
end
function ladder_exact(c::Cones.PosSemidefTri{T,R},p,q) where {T,R}
    unpack(x) = Hermitian(Cones.svec_to_smat!(zeros(R,c.side,c.side),x,c.rt2),:U)
    L = cholesky(unpack(p)).L
    E = eigen(Hermitian(L'*unpack(q)*L))
    minimum(E.values)>0 || nt_breakdown(:nt_spectrum)
    V = L*E.vectors
    return Cones.smat_to_svec!(similar(p),V*Diagonal(inv.(sqrt.(E.values)))*V',c.rt2)
end

# L = I+p*d'. P = L'WL. The rank-one square-factor update applies also
# when the native square root is implicit (PSD congruence, for example).
# These four existing square factors use linear storage. For other cones use
# an already cached native factor, or represent Gram vectors by their primal
# coordinates with the Hessian inner product.
ladder_structured_root(c) = nothing
ladder_structured_root(c::Union{Cones.HypoPerLog,Cones.HypoGeoMean,
    Cones.GeneralizedPower,Cones.EpiRelEntropy}) = nt_r4_gram(c)

struct LadderMetric{T,C,R} <: Cones.Cone{T}
    cone::C
    opt::LadderOptions
    p::Vector{T}
    q::Vector{T}
    gp::Vector{T}
    w::Vector{T}
    delta::Vector{T}
    alpha::T
    rtmu::T
    d::Vector{T}
    den::T
    gram_root::R
end
function ladder_metric(c,p,q,rtmu,o)
    g = copy(Cones.grad(c))
    v = ladder_point(c,p,q,g,o.point)
    ladder_load!(c,v)
    delta = p-v
    energy = () -> begin
        # H(v)v=-g(v), v'H(v)v=nu, avoiding H(v)*p at near-radial p.
        Cones.get_nu(c)-2dot(Cones.grad(c),delta)+dot(delta,lh(c,delta))
    end
    ell = dot(p,q)
    ell > 0 || nt_breakdown(:pair_gap)
    changed = o.polish || o.transport
    b = (changed || o.radial) ? energy() : one(rtmu)
    b > 0 && isfinite(b) || nt_breakdown(:radial_energy)
    alpha = o.radial ? sqrt(b/ell) : one(rtmu)
    w = o.radial ? ladder_load!(c,alpha*v) : v
    b /= alpha^2
    d = if changed
        h = lh(c,delta)-Cones.grad(c)/alpha
        q/sqrt(b*ell)-h/b
    else
        eltype(p)[]
    end
    return LadderMetric(c,o,p,q,g,w,delta,alpha,rtmu,d,changed ? sqrt(ell/b) : one(rtmu),
        o.gram ? ladder_structured_root(c) : nothing)
end
Cones.dimension(m::LadderMetric) = length(m.p)
Cones.use_dual_barrier(m::LadderMetric) = Cones.use_dual_barrier(m.cone)
Cones.grad(m::LadderMetric) = m.gp
Cones.use_sqrt_hess_oracles(n::Int,m::LadderMetric) = Cones.use_sqrt_hess_oracles(n,m.cone)
function ladder_map!(x, u, v, scale)
    @inbounds for j in 1:size(x,2)
        a = scale * dot(v,view(x,:,j))
        @views x[:,j] .+= a .* u
    end
    return x
end
function ladder_apply!(out,x,m,inverse,root,base)
    isempty(m.d) && return base(out,x,m.cone)
    u,v,scale = inverse ? (m.d,m.p,-inv(m.den)) : (m.p,m.d,one(m.den))
    y = ladder_map!(copy(x),u,v,scale)
    base(out,y,m.cone)
    root || ladder_map!(out,v,u,scale)
    return out
end
for (op,inverse,root) in ((:hess_prod!,false,false),(:hess_prod_slow!,false,false),
        (:inv_hess_prod!,true,false),(:sqrt_hess_prod!,false,true),(:inv_sqrt_hess_prod!,true,true))
    @eval Cones.$op(out::AbstractVecOrMat,x::AbstractVecOrMat,m::LadderMetric) =
        ladder_apply!(out,x,m,$inverse,$root,Cones.$op)
end

# Native SymIndef already requests the coordinate block. Represent its update
# as two outer products; sparse systems consume these as two border columns.
function ladder_rank(m,inverse)
    u,v = inverse ? (-m.d/m.den,m.p) : (m.p,m.d)
    a = inverse ? li(m.cone,u) : lh(m.cone,u)
    return a,v,dot(u,a)
end
struct LadderEntries{T,M} <: AbstractMatrix{T}
    base::M
    a::Vector{T}
    v::Vector{T}
    b::T
end
Base.size(H::LadderEntries) = size(H.base)
Base.getindex(H::LadderEntries,i::Int,j::Int) =
    H.base[i,j]+H.a[i]*H.v[j]+H.v[i]*H.a[j]+H.b*H.v[i]*H.v[j]
function ladder_entries(m,inverse)
    H = (inverse ? Cones.inv_hess : Cones.hess)(m.cone)
    return isempty(m.d) ? H : LadderEntries(H,ladder_rank(m,inverse)...)
end
Cones.hess(m::LadderMetric) = ladder_entries(m,false)
Cones.inv_hess(m::LadderMetric) = ladder_entries(m,true)
Cones.hess_nz_idxs_col_tril(m::LadderMetric,j::Int) = Cones.hess_nz_idxs_col_tril(m.cone,j)
Cones.inv_hess_nz_idxs_col_tril(m::LadderMetric,j::Int) = Cones.inv_hess_nz_idxs_col_tril(m.cone,j)

function ladder_mixed(m,a,b)
    c = m.cone
    m.opt.gram || return nt_mixed_q(c,a,b,:corr_d3)
    R = m.gram_root
    if isnothing(R) && isdefined(c,:hess_fact) && c.hess_fact_updated && c.hess_fact isa Cholesky
        R = c.hess_fact.U
    end
    if !isnothing(R)
        return gram_tmul(R,nt_white_b(c,R,gram_mul(R,a),gram_mul(R,b),:corr_d3))
    end
    # In an implicit Gram frame ||Ra||^2=a'Ha. H^-1 represents dual
    # differences in primal coordinates; H maps the result back. No new factor.
    na,nb = ladder_length(c,a),ladder_length(c,b)
    (iszero(na) || iszero(nb)) && return zero(a)
    x,y = a/na,b/nb
    plus = li(c,Cones.dder3(c,x+y))
    minus = li(c,Cones.dder3(c,x-y))
    return lh(c,plus-minus)*(na*nb/4)
end
function ladder_correct(m,a,z,stepper)
    o = m.opt
    b = li(m,z)
    x = a
    if o.transport
        x = a+m.p*dot(m.d,a)
        b = b+m.p*dot(m.d,b)
    end
    raw = ladder_mixed(m,x,b)
    if o.division == :degree2
        start = stepper.profile_ladder ? time_ns() : UInt64(0)
        E(y) = m.alpha*ladder_mixed(m,m.delta,li(m.cone,y))
        try
            e = E(raw)
            raw = m.alpha*(raw-e+E(e))
        finally
            stepper.profile_ladder && (stepper.division_time += (time_ns()-start)*1e-9)
        end
    end
    if o.homogeneous && !isempty(m.d)
        # P*W^-1*raw differs from this shear only along q. The following
        # gap projection removes that component, also without radial scaling.
        raw = o.division == :degree2 ? raw + dot(m.p,raw)*m.d : lh(m,li(m.cone,raw))
    elseif o.transport
        raw += m.d*dot(m.p,raw)
    end
    if o.division == :degree2
        start = stepper.profile_ladder ? time_ns() : UInt64(0)
        raw .+= ((dot(a,z)-dot(m.p,raw))/dot(m.p,m.q)) .* m.q
        stepper.profile_ladder && (stepper.division_time += (time_ns()-start)*1e-9)
    end
    all(isfinite,raw) || nt_breakdown(:nonfinite_corrector)
    return -raw/m.rtmu
end

function ladder_adjust!(solver,rhs,dir,adjust)
    st = solver.stepper
    if st.ladder == LadderOptions()
        return adjust(solver,rhs,dir)
    end
    ms = solver.model.cones
    if st.ladder.corrector == :master
        # Master differentiates at p, and the direction is only known after the solve.
        for m in ms
            ladder_load!(m.cone,m.p)
        end
        solver.model.cones = st.barriers
        try
            adjust(solver,rhs,dir)
        finally
            solver.model.cones = ms
            for m in ms
                ladder_load!(m.cone,m.w)
            end
        end
    else
        fill!(rhs.vec,0)
        for (k,m) in enumerate(ms)
            st.ladder_stage = "corrector/$k/$(nameof(typeof(m.cone)))"
            rhs.s_views[k] .= ladder_correct(m,dir.primal_views[k],dir.dual_views[k],st)
        end
        tau = solver.point.tau[]
        t = dir.tau[]/tau
        rhs.kap[] = t*solver.mu/tau*(adjust === update_rhs_centadj ? t : 1+t)
    end
    return rhs
end

mutable struct CombinedStepper{T <: Real} <: Stepper{T}
    ladder::LadderOptions
    barriers::Vector{Cones.Cone{T}}
    profile_ladder::Bool
    setup_time::Float64
    corrector_time::Float64
    division_time::Float64
    ladder_stage::String
    shift_sched::Int
    searcher_options::Any

    prev_alpha::T
    rhs::Point{T}
    dir::Point{T}
    temp::Point{T}
    dir_cent::Point{T}
    dir_centadj::Point{T}
    dir_pred::Point{T}
    dir_predadj::Point{T}
    dir_temp::Vector{T}

    searcher::StepSearcher{T}
    cent_only::Bool
    unadj_only::Bool

    function CombinedStepper{T}(;
        shift_sched::Int = 0,
        point::Symbol = :none, metric::Symbol = :hessian,
        corrector::Symbol = :master, division::Symbol = :none,
        polish::Bool = false, transport::Bool = false, radial::Bool = false,
        gram::Bool = false, homogeneous::Bool = false, profile_ladder::Bool = false,
        searcher_options...,
    ) where {T <: Real}
        stepper = new{T}()
        point in (:none,:N1,:fifth,:exact) || throw(ArgumentError("invalid point"))
        metric == :hessian || throw(ArgumentError("the ladder uses the native Hessian metric"))
        corrector in (:master,:mixed) || throw(ArgumentError("invalid corrector"))
        division in (:none,:degree2) || throw(ArgumentError("invalid division"))
        polish && transport && throw(ArgumentError("polish and transport are alternatives"))
        transport && homogeneous && throw(ArgumentError("choose one mixed output map"))
        corrector == :master && (division != :none || gram || homogeneous) &&
            throw(ArgumentError("division, Gram evaluation and homogeneous output require a mixed corrector"))
        stepper.ladder = LadderOptions(point,metric,corrector,division,polish,transport,radial,gram,homogeneous)
        stepper.profile_ladder = profile_ladder
        stepper.setup_time = stepper.corrector_time = stepper.division_time = 0
        stepper.ladder_stage = ""
        stepper.shift_sched = shift_sched
        stepper.searcher_options = searcher_options
        return stepper
    end
end

function load(stepper::CombinedStepper{T}, solver::Solver{T}) where {T <: Real}
    model = solver.model

    stepper.barriers = model.cones
    stepper.setup_time = stepper.corrector_time = stepper.division_time = 0
    stepper.ladder_stage = ""
    stepper.prev_alpha = one(T)
    stepper.rhs = Point(model)
    stepper.dir = Point(model)
    stepper.temp = Point(model)
    stepper.dir_cent = Point(model, ztsk_only = true)
    stepper.dir_pred = Point(model, ztsk_only = true)
    stepper.dir_centadj = Point(model, ztsk_only = true)
    stepper.dir_predadj = Point(model, ztsk_only = true)
    stepper.dir_temp = zeros(T, length(stepper.rhs.vec))

    stepper.searcher = StepSearcher{T}(model; stepper.searcher_options...)
    stepper.unadj_only = stepper.cent_only = false

    return stepper
end

function step(stepper::CombinedStepper{T}, solver::Solver{T}) where {T <: Real}
    point = solver.point
    model = solver.model
    if stepper.ladder == LadderOptions()
        combined_directions!(stepper,solver)
    else
        try
            start = stepper.profile_ladder ? time_ns() : UInt64(0)
            rt = sqrt(solver.mu)
            metrics = Cones.Cone{T}[]
            try
                for (k,c) in enumerate(stepper.barriers)
                    stepper.ladder_stage = "setup/$k/$(nameof(typeof(c)))"
                    push!(metrics,ladder_metric(c,copy(c.point),point.dual_views[k]/rt,rt,stepper.ladder))
                end
            finally
                stepper.profile_ladder && (stepper.setup_time += (time_ns()-start)*1e-9)
            end
            model.cones = metrics
            stepper.ladder_stage = "KKT"
            combined_directions!(stepper,solver)
            stepper.ladder_stage = "search"
        catch err
            stepper.ladder_stage *= "/" * sprint(showerror,err)
            if err isa Union{LadderEnergyFailure,PosDefException,SingularException,DomainError}
                nt_breakdown(:ladder_oracle)
            end
            rethrow()
        finally
            model.cones = stepper.barriers
        end
    end

    # search with combined directions and adjustments
    stepper.unadj_only = !NT_TOA[]
    stepper.cent_only = false
    solver.time_search += @elapsed alpha = search_alpha(point, model, stepper)

    if iszero(alpha)
        # recover
        if NT_TOA[]
            solver.verbose && println("trying combined without adjustment")
            stepper.unadj_only = true
            solver.time_search += @elapsed alpha = search_alpha(point, model, stepper)
        end

        if iszero(alpha) && NT_TOA[]
            solver.verbose && println("trying centering with adjustment")
            stepper.cent_only = true
            stepper.unadj_only = false
            solver.time_search += @elapsed alpha = search_alpha(point, model, stepper)
        end

        if iszero(alpha)
            stepper.cent_only = true
            if iszero(alpha)
                solver.verbose && println("trying centering without adjustment")
                stepper.unadj_only = true
                solver.time_search += @elapsed alpha = search_alpha(point, model, stepper)

                if iszero(alpha)
                    NT_DIAG[] && (NT_STOP[] = "search_exhausted/" * NT_LAST_REJECT[])
                    @warn("cannot step in centering direction")
                    solver.status = NumericalFailure
                    stepper.ladder_stage = "search/exhausted"
                    stepper.prev_alpha = alpha
                    return false
                end
            end
        end
    end

    # step
    update_stepper_points(alpha, point, stepper, false)
    stepper.ladder_stage = ""
    stepper.prev_alpha = alpha

    return true
end

function combined_adjust!(stepper,solver,rhs,dir,adjust)
    t = stepper.profile_ladder ? time_ns() : UInt64(0)
    try
        ladder_adjust!(solver,rhs,dir,adjust)
    finally
        stepper.profile_ladder && (stepper.corrector_time += (time_ns()-t)*1e-9)
    end
end

function combined_directions!(stepper,solver)
    rhs = stepper.rhs
    dir = stepper.dir
    dir_cent = stepper.dir_cent
    dir_centadj = stepper.dir_centadj
    dir_pred = stepper.dir_pred
    dir_predadj = stepper.dir_predadj

    # update linear system solver factorization
    solver.time_upsys += @elapsed update_lhs(solver.syssolver, solver)

    # calculate centering direction and adjustment
    solver.time_uprhs += @elapsed update_rhs_cent(solver, rhs)
    solver.time_getdir += @elapsed get_directions(stepper, solver)
    copyto!(dir_cent.vec, dir.vec)
    if NT_TOA[]
        solver.time_uprhs += @elapsed combined_adjust!(stepper,solver,rhs,dir,update_rhs_centadj)
        solver.time_getdir += @elapsed get_directions(stepper, solver)
        copyto!(dir_centadj.vec, dir.vec)
    end

    # calculate affine/prediction direction and adjustment
    solver.time_uprhs += @elapsed update_rhs_pred(solver, rhs)
    solver.time_getdir += @elapsed get_directions(stepper, solver)
    copyto!(dir_pred.vec, dir.vec)
    if NT_TOA[]
        solver.time_uprhs += @elapsed combined_adjust!(stepper,solver,rhs,dir,update_rhs_predadj)
        solver.time_getdir += @elapsed get_directions(stepper, solver)
        copyto!(dir_predadj.vec, dir.vec)
    end

    return
end

expect_improvement(stepper::CombinedStepper) = true

function update_stepper_points(
    alpha::T,
    point::Point{T},
    stepper::CombinedStepper{T},
    ztsk_only::Bool,
) where {T <: Real}
    if ztsk_only
        cand = stepper.temp.ztsk
        copyto!(cand, point.ztsk)
        dir_cent = stepper.dir_cent.ztsk
        dir_pred = stepper.dir_pred.ztsk
    else
        cand = point.vec
        dir_cent = stepper.dir_cent.vec
        dir_pred = stepper.dir_pred.vec
    end

    if stepper.unadj_only
        # no adjustment
        if stepper.cent_only
            # centering
            @. cand += alpha * dir_cent
        else
            # combined
            alpha_m1 = 1 - alpha
            @. cand += alpha * dir_pred + alpha_m1 * dir_cent
        end
    else
        # adjustment
        dir_centadj = (ztsk_only ? stepper.dir_centadj.ztsk : stepper.dir_centadj.vec)
        alpha_sqr = abs2(alpha)
        if stepper.cent_only
            # centering
            @. cand += alpha * dir_cent + alpha_sqr * dir_centadj
        else
            # combined
            dir_predadj = (ztsk_only ? stepper.dir_predadj.ztsk : stepper.dir_predadj.vec)
            alpha_m1 = 1 - alpha
            alpha_m1sqr = abs2(alpha_m1)
            @. cand +=
                alpha * dir_pred +
                alpha_sqr * dir_predadj +
                alpha_m1 * dir_cent +
                alpha_m1sqr * dir_centadj
        end
    end

    return
end

function start_sched(stepper::CombinedStepper, searcher::StepSearcher)
    (stepper.shift_sched <= 0) && return 1
    return max(1, searcher.prev_sched - stepper.shift_sched)
end

function print_header_more(stepper::CombinedStepper, solver::Solver)
    @printf("%5s %9s", "step", "alpha")
end

function print_iteration_more(stepper::CombinedStepper, solver::Solver)
    if stepper.cent_only
        step = (stepper.unadj_only ? "cent" : "ce-a")
    else
        step = (stepper.unadj_only ? "comb" : "co-a")
    end
    @printf("%5s %9.2e", step, stepper.prev_alpha)
    return
end
