#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
run barrier tests
=#

using Test
using Printf
import Hypatia.Cones
include(joinpath(@__DIR__, "cone.jl"))

function cone_types(T::Type{<:Real})
    cones_T = [
        Cones.Nonnegative{T},
        Cones.PosSemidefTri{T, T},
        Cones.PosSemidefTri{T, Complex{T}},
        Cones.DoublyNonnegativeTri{T},
        Cones.PosSemidefTriSparse{Cones.PSDSparseDense, T, T},
        Cones.PosSemidefTriSparse{Cones.PSDSparseDense, T, Complex{T}},
        Cones.LinMatrixIneq{T, T},
        Cones.LinMatrixIneq{T, Complex{T}},
        Cones.EpiNormInf{T, T},
        Cones.EpiNormInf{T, Complex{T}},
        Cones.EpiNormEucl{T},
        Cones.EpiPerSquare{T},
        Cones.EpiNormSpectralTri{T, T},
        Cones.EpiNormSpectralTri{T, Complex{T}},
        Cones.EpiNormSpectral{T, T},
        Cones.EpiNormSpectral{T, Complex{T}},
        Cones.MatrixEpiPerSquare{T, T},
        Cones.MatrixEpiPerSquare{T, Complex{T}},
        Cones.GeneralizedPower{T},
        Cones.HypoPowerMean{T},
        Cones.HypoGeoMean{T},
        Cones.HypoRootdetTri{T, T},
        Cones.HypoRootdetTri{T, Complex{T}},
        Cones.HypoPerLog{T},
        Cones.HypoPerLogdetTri{T, T},
        Cones.HypoPerLogdetTri{T, Complex{T}},
        Cones.EpiPerSepSpectral{Cones.VectorCSqr{T}, T},
        Cones.EpiPerSepSpectral{Cones.MatrixCSqr{T, T}, T},
        Cones.EpiPerSepSpectral{Cones.MatrixCSqr{T, Complex{T}}, T},
        Cones.EpiRelEntropy{T},
        Cones.EpiTrRelEntropyTri{T, T},
        Cones.EpiTrRelEntropyTri{T, Complex{T}},
        Cones.WSOSInterpNonnegative{T, T},
        Cones.WSOSInterpNonnegative{T, Complex{T}},
        Cones.WSOSInterpPosSemidefTri{T},
        Cones.WSOSInterpEpiNormEucl{T},
        Cones.WSOSInterpEpiNormOne{T},
    ]

    if Hypatia.USE_GPL_LIBS && T <: LinearAlgebra.BlasReal
        append!(
            cones_T,
            [
                Cones.PosSemidefTriSparse{Cones.PSDSparseCholmod, T, T},
                Cones.PosSemidefTriSparse{Cones.PSDSparseCholmod, T, Complex{T}},
            ],
        )
    end

    return cones_T
end

sep_spectral_funs = [
    Cones.NegLogSSF(),
    Cones.NegEntropySSF(),
    Cones.NegSqrtSSF(),
    Cones.NegPower01SSF(3 // 10),
    Cones.Power12SSF(1.5),
]

# b'M b for the inverse Hessian M as the QRChol dual block computes it
function dual_block_metric(cone::Cones.Cone, b::Vector)
    y = similar(b)
    if Cones.use_sqrt_hess_oracles(length(b), cone)
        Cones.inv_sqrt_hess_prod!(y, b, cone)
        return dot(y, y)
    end
    Cones.inv_hess_prod!(y, b, cone)
    return dot(b, y)
end

@testset "cone tests" begin
    # at x = (f(r) ± s, r) with f homogeneous of degree one and r made of ones and identities,
    # b = (0, r) is H p for the boundary point p = (f(r), r), so b'H⁻¹b = ν - 1 for any slack s
    @testset "dual inverse Hessian near boundary" begin
        T = Float64
        s = sqrt(eps(T))
        svec_I(R, d) = Cones.smat_to_svec!(
            zeros(T, Cones.svec_length(R, d)),
            Matrix{R}(I, d, d),
            sqrt(T(2)),
        )
        cases = Any[
            (Cones.HypoPerLog{T}(5, use_dual = true), -s, ones(T, 4)),
            (Cones.EpiRelEntropy{T}(7, use_dual = true), s, ones(T, 6)),
            (Cones.HypoGeoMean{T}(4, use_dual = true), 1 - s, ones(T, 3)),
            (Cones.HypoPowerMean{T}(T[0.2, 0.3, 0.5], use_dual = true), 1 - s, ones(T, 3)),
            (Cones.HypoRootdetTri{T, T}(7, use_dual = true), 1 - s, svec_I(T, 3)),
            (Cones.HypoPerLogdetTri{T, T}(8, use_dual = true), -s, vcat(1, svec_I(T, 3))),
        ]
        for h in sep_spectral_funs
            u = Cones.h_val(ones(T, 3), h) + s
            for (Q, r) in (
                (Cones.VectorCSqr{T}, vcat(1, ones(T, 3))),
                (Cones.MatrixCSqr{T, T}, vcat(1, svec_I(T, 3))),
                (Cones.MatrixCSqr{T, Complex{T}}, vcat(1, svec_I(Complex{T}, 3))),
            )
                cone = Cones.EpiPerSepSpectral{Q, T}(h, 3, use_dual = true)
                push!(cases, (cone, u, r))
            end
        end
        @testset "$(Cones.pretty_name(cone))" for (cone, u, r) in cases
            Cones.setup_data!(cone)
            Cones.reset_data(cone)
            Cones.load_point(cone, vcat(u, r))
            @test Cones.is_feas(cone)
            Cones.grad(cone)
            @test dual_block_metric(cone, vcat(0, r)) ≈ Cones.get_nu(cone) - 1
        end
    end

    println("starting oracle tests")
    @testset "oracle tests" begin
        real_types = [
            Float64,
            # Float32,
            # BigFloat,
        ]
        @testset "$cone" for T in real_types, cone in cone_types(T)
            println("$cone")
            test_time = @elapsed test_oracles(cone)
            @printf("%8.2e seconds\n", test_time)
        end
    end

    println("\nstarting barrier tests")
    @testset "barrier tests" begin
        real_types = [
            Float64,
            # Float32,
            # BigFloat,
        ]
        @testset "$cone" for T in real_types, cone in cone_types(T)
            println("$cone")
            test_time = @elapsed test_barrier(cone)
            @printf("%8.2e seconds\n", test_time)
        end
    end

    # println("\nstarting time/allocation measurements")
    # @testset "allocation tests" begin
    # real_types = [
    #     Float64,
    #     # Float32,
    #     # BigFloat,
    #     ]
    # @testset "$cone" for T in real_types, cone in cone_types(T)
    #     println("\n$cone")
    #     test_time = @elapsed show_time_alloc(cone)
    #     @printf("%8.2e seconds\n", test_time)
    # end
    # println()
    # end
end;
