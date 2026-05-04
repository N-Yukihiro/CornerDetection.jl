using CornerDetection
using Test

@testset "CornerDetection.jl" begin
    include("test_api.jl")
    include("test_gaussian_filters.jl")
    include("test_gradient_filters.jl")
    include("test_corner_responses.jl")
    include("test_nonmaximum_suppression.jl")
    include("test_corner_selection.jl")
    include("test_subpixel_refinement.jl")
    include("test_scale_stability.jl")
    include("test_integration.jl")
    include("test_quality.jl")
end
