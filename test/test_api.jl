@testset "API and validation" begin
    corner = Corner(1.0, 2.0, 3.0)
    @test corner.row == 1.0
    @test corner.col == 2.0
    @test corner.strength == 3.0

    @test isempty(harris_corners(zeros(5, 5)))
    @test isempty(harris_corners(zeros(2, 5)))

    block_image = zeros(12, 12)
    block_image[5:9, 5:9] .= 255.0
    corners = harris_corners(block_image)
    explicit_default_corners =
        harris_corners(block_image; gaussian = :precise, precision = :none)
    @test corners isa Vector{Corner{Float64}}
    @test all(corner -> corner.row >= 1 && corner.col >= 1, corners)
    @test [(corner.row, corner.col, corner.strength) for corner in corners] ==
        [(corner.row, corner.col, corner.strength) for corner in explicit_default_corners]

    color_image = fill(CornerDetection.Colors.RGB(0.0, 0.0, 0.0), 12, 12)
    color_image[5:9, 5:9] .= CornerDetection.Colors.RGB(1.0, 1.0, 1.0)
    color_corners = harris_corners(color_image)
    @test color_corners isa Vector{Corner{Float64}}
    @test !isempty(color_corners)

    numeric_image = zeros(12, 12)
    numeric_image[5:9, 5:9] .= 255.0
    numeric_corners = harris_corners(numeric_image)
    @test length(color_corners) == length(numeric_corners)

    default_map = harris_response_map(block_image)
    explicit_default_map = harris_response_map(block_image; gaussian = :precise)
    @test default_map.response == explicit_default_map.response

    unsupported_fast = Symbol("fast", "_iir")
    @test_throws ArgumentError harris_corners(block_image; gaussian = :unknown)
    @test_throws ArgumentError harris_corners(block_image; gaussian = unsupported_fast)
    @test_throws ArgumentError harris_response_map(block_image; gaussian = unsupported_fast)
    @test_throws ArgumentError harris_corners(block_image; gradient = :unknown)
    @test_throws ArgumentError harris_corners(block_image; measure = :shitomasi)
    @test_throws ArgumentError harris_corners(block_image; strategy = :n_corners)
    @test harris_corners(block_image; precision = :quartic) isa Vector{Corner{Float64}}
    @test harris_corners(block_image; nscales = 2) isa Vector{Corner{Float64}}
    @test_throws ArgumentError harris_corners(block_image; nscales = 0)
    @test_throws ArgumentError harris_corners(block_image; sigma_d = -1.0)

    workspace = HarrisWorkspace(size(block_image); nscales = 2)
    output_corners = Corner{Float64}[Corner(0.0, 0.0, 0.0)]
    returned_corners = harris_corners!(output_corners, block_image, workspace)
    @test returned_corners === output_corners
    @test output_corners == harris_corners(block_image)

    @test_throws ArgumentError harris_corners!(
        output_corners,
        block_image,
        HarrisWorkspace((size(block_image, 1) + 1, size(block_image, 2))),
    )
    @test_throws ArgumentError harris_corners!(
        output_corners,
        block_image,
        HarrisWorkspace(size(block_image));
        nscales = 2,
    )
    @test_throws ArgumentError harris_corners!(
        Corner{Float32}[],
        block_image,
        workspace,
    )

    mode_cases = (
        (; gaussian = :fast),
        (; gaussian = :none, sigma_d = 0.0, sigma_i = 0.0, threshold = 1.0e-6),
        (; gradient = :sobel),
        (; measure = :shi_tomasi, threshold = 1.0e-6),
        (; measure = :harmonic_mean, threshold = 1.0e-6),
        (; strategy = :sort_all, threshold = 1.0e-6),
        (; strategy = :n, nselect = 3, threshold = 1.0e-6),
        (; strategy = :distributed_n, nselect = 3, cells = 2, threshold = 1.0e-6),
        (; precision = :quadratic, threshold = 1.0e-6),
        (; precision = :quartic, threshold = 1.0e-6),
        (; nscales = 2),
    )

    for kwargs in mode_cases
        expected_corners = harris_corners(block_image; kwargs...)
        harris_corners!(output_corners, block_image, workspace; kwargs...)
        @test output_corners == expected_corners
    end
end
