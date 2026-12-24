# the barrier tests of the cones that use the default inverse Hessian
include(joinpath(ARGS[1], "cone.jl"))
const C = Cones
@testset "$cone" for T in (Float64, BigFloat), cone in (
    C.EpiTrRelEntropyTri{T, T}, C.EpiTrRelEntropyTri{T, Complex{T}}, C.LinMatrixIneq{T, T}, C.DoublyNonnegativeTri{T},
    C.WSOSInterpNonnegative{T, T}, C.WSOSInterpPosSemidefTri{T}, C.WSOSInterpEpiNormEucl{T}, C.WSOSInterpEpiNormOne{T})
    test_barrier(cone)
    println("done ", cone)
end
