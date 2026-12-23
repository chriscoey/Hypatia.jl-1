# a model with CF data and cones
const CC = Hypatia.Cones
swapT(::Type{Float64}) = CF
swapT(::Type{Complex{Float64}}) = Complex{CF}
swapT(X::Type) = X isa DataType && !isempty(X.parameters) ? X.name.wrapper{map(p -> p isa Type ? swapT(p) : p, X.parameters)...} : X
swapT(X::TypeVar) = X
cf(M::AbstractArray{Float64}) = CF.(M); cf(M::AbstractArray{ComplexF64}) = Complex{CF}.(M); cf(M::SparseMatrixCSC{Float64}) = SparseMatrixCSC(size(M)..., M.colptr, M.rowval, CF.(M.nzval))
cf(M::SparseMatrixCSC{ComplexF64}) = SparseMatrixCSC(size(M)..., M.colptr, M.rowval, Complex{CF}.(M.nzval)); cf(M) = M
W(c) = swapT(typeof(c)); ud(c) = c.use_dual_barrier
tocone(c::Union{CC.Nonnegative, CC.PosSemidefTri, CC.EpiNormEucl, CC.EpiPerSquare}) = W(c)(c.dim)
tocone(c::Union{CC.DoublyNonnegativeTri, CC.EpiNormInf, CC.EpiNormSpectralTri, CC.HypoGeoMean, CC.HypoRootdetTri, CC.HypoPerLog, CC.HypoPerLogdetTri, CC.EpiRelEntropy, CC.EpiTrRelEntropyTri}) = W(c)(c.dim; use_dual = ud(c))
tocone(c::Union{CC.EpiNormSpectral, CC.MatrixEpiPerSquare}) = W(c)(c.d1, c.d2; use_dual = ud(c))
tocone(c::CC.GeneralizedPower) = W(c)(cf(c.α), c.n; use_dual = ud(c))
tocone(c::CC.HypoPowerMean) = W(c)(cf(c.α); use_dual = ud(c))
tocone(c::CC.EpiPerSepSpectral) = W(c)(c.h, c.d; use_dual = ud(c))
tocone(c::CC.LinMatrixIneq) = W(c)([cf(A) for A in (c.is_sparse ? c.sparseAs : c.denseAs)]; use_dual = ud(c))
tocone(c::CC.PosSemidefTriSparse) = W(c)(c.side, c.row_idxs, c.col_idxs; use_dual = ud(c))
tocone(c::CC.WSOSInterpNonnegative) = W(c)(c.dim, [cf(P) for P in c.Ps]; use_dual = !ud(c))
tocone(c::Union{CC.WSOSInterpPosSemidefTri, CC.WSOSInterpEpiNormEucl, CC.WSOSInterpEpiNormOne}) = W(c)(c.R, c.U, [cf(P) for P in c.Ps]; use_dual = !ud(c))
tocf(m) = Hypatia.Models.Model{CF}(cf(m.c), cf(m.A), cf(m.b), cf(m.G), cf(m.h), Hypatia.Cones.Cone{CF}[tocone(c) for c in m.cones]; obj_offset = CF(m.obj_offset))
