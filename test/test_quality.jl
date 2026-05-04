using CornerDetection
using Test
using Aqua
using JET

@testset "CornerDetection.jl" begin
    @testset "Code quality (Aqua.jl)" begin
        Aqua.test_all(CornerDetection; ambiguities = false)
    end
    @testset "Code linting (JET.jl)" begin
        JET.test_package(CornerDetection; target_modules = (CornerDetection,))
    end
    # Write your tests here.
end
