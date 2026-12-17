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

@testset "cone tests" begin
    @testset "separable spectral function values are type stable" begin
        @testset "$T $(Cones.pretty_name(h))" for T in (Float64, BigFloat),
            h in sep_spectral_funs

            xs = T[0.5, 1.5, 2]
            ys = (Cones.h_conj_dom_pos(h) ? xs : -xs)
            @test @inferred(Cones.h_val(xs, h)) isa T
            @test @inferred(Cones.h_conj(ys, h)) isa T
        end
    end

    @testset "check_numerics" begin
        test_check_numerics()
    end

    # at x = (-s, 1, w) with w the ones vector or the identity, b = (0, 1, w) satisfies
    # b'H⁻¹b = ν - 1 for any slack s; check each inverse metric a dual cone offers QRChol
    @testset "dual log-cone inverse metric" begin
        T = Float64
        svec_I(R) = Cones.smat_to_svec!(
            zeros(T, Cones.svec_length(R, 3)),
            Matrix{R}(I, 3, 3),
            sqrt(T(2)),
        )
        cases = (
            (Cones.HypoPerLog{T}(3, use_dual = true), ones(T, 1)),
            (Cones.HypoPerLog{T}(5, use_dual = true), ones(T, 3)),
            (Cones.HypoPerLogdetTri{T, T}(8, use_dual = true), svec_I(T)),
            (
                Cones.HypoPerLogdetTri{T, Complex{T}}(11, use_dual = true),
                svec_I(Complex{T}),
            ),
        )
        @testset "$(typeof(cone)) $(Cones.dimension(cone))" for (cone, w) in cases
            Cones.setup_data!(cone)
            b = vcat(0, 1, w)
            Cones.load_point(cone, vcat(-sqrt(eps(T)), 1, w))
            @test Cones.is_feas(cone)
            Cones.grad(cone)
            y = similar(b)
            Cones.inv_hess_prod!(y, b, cone)
            @test dot(b, y) ≈ Cones.get_nu(cone) - 1
            if Cones.use_sqrt_hess_oracles(length(b), cone)
                Cones.inv_sqrt_hess_prod!(y, b, cone)
                @test dot(y, y) ≈ Cones.get_nu(cone) - 1
            end

            primal = typeof(cone)(length(b))
            Cones.setup_data!(primal)
            Cones.load_point(primal, Cones.set_initial_point!(similar(b), primal))
            @test Cones.is_feas(primal)
            Cones.grad(primal)
            @test Cones.use_sqrt_hess_oracles(length(b), primal)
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
