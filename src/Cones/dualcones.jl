#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

"""
$(SIGNATURES)

A new cone object for the dual cone, which uses the same barrier function unless the
cone is self-dual.
"""
dual_cone(cone::Cone) = error("dual_cone is not implemented for $(typeof(cone))")

function dual_cone(cone::Union{Nonnegative, PosSemidefTri, EpiNormEucl, EpiPerSquare})
    return typeof(cone)(cone.dim)
end

function dual_cone(
    cone::Union{
        DoublyNonnegativeTri,
        EpiNormInf,
        EpiNormSpectralTri,
        HypoGeoMean,
        HypoRootdetTri,
        HypoPerLog,
        HypoPerLogdetTri,
        EpiRelEntropy,
        EpiTrRelEntropyTri,
    },
)
    return typeof(cone)(cone.dim; use_dual = !cone.use_dual_barrier)
end

function dual_cone(cone::Union{EpiNormSpectral, MatrixEpiPerSquare})
    return typeof(cone)(cone.d1, cone.d2; use_dual = !cone.use_dual_barrier)
end

function dual_cone(cone::GeneralizedPower)
    return typeof(cone)(cone.α, cone.n; use_dual = !cone.use_dual_barrier)
end

dual_cone(cone::HypoPowerMean) = typeof(cone)(cone.α; use_dual = !cone.use_dual_barrier)

function dual_cone(cone::EpiPerSepSpectral)
    return typeof(cone)(cone.h, cone.d; use_dual = !cone.use_dual_barrier)
end

function dual_cone(cone::LinMatrixIneq)
    As = (cone.is_sparse ? cone.sparseAs : cone.denseAs)
    return typeof(cone)(As; use_dual = !cone.use_dual_barrier)
end

function dual_cone(cone::PosSemidefTriSparse)
    (rows, cols) = (cone.row_idxs, cone.col_idxs)
    return typeof(cone)(cone.side, rows, cols; use_dual = !cone.use_dual_barrier)
end

# the WSOS cones use the dual barrier if use_dual is false
function dual_cone(cone::WSOSInterpNonnegative)
    return typeof(cone)(cone.dim, cone.Ps; use_dual = cone.use_dual_barrier)
end

function dual_cone(
    cone::Union{WSOSInterpPosSemidefTri, WSOSInterpEpiNormEucl, WSOSInterpEpiNormOne},
)
    return typeof(cone)(cone.R, cone.U, cone.Ps; use_dual = cone.use_dual_barrier)
end
