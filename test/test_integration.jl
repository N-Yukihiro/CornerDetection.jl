@testset "Synthetic image integration" begin
    block_image = zeros(10, 10)
    block_image[5:10, 5:10] .= 255.0
    phase1_corners = harris_corners(
        block_image;
        gaussian = :none,
        sigma_d = 0.0,
        sigma_i = 1.0,
        threshold = 1.0e-6,
        precision = :none,
        strategy = :sort_all,
    )
    @test length(phase1_corners) == 1
    @test only(phase1_corners).row == 5.0
    @test only(phase1_corners).col == 5.0

    default_corners = harris_corners(block_image)
    @test default_corners isa Vector{Corner{Float64}}
    @test all(corner -> isfinite(corner.strength), default_corners)

    checkerboard = [isodd(row + col) ? 255.0 : 0.0 for row in 1:12, col in 1:12]
    checkerboard_corners = harris_corners(
        checkerboard;
        gaussian = :none,
        sigma_d = 0.0,
        sigma_i = 1.0,
        threshold = 1.0e-6,
        precision = :none,
        strategy = :n,
        nselect = 4,
    )
    @test length(checkerboard_corners) <= 4

    maps = harris_response_map(
        block_image;
        gaussian = :none,
        sigma_d = 0.0,
        sigma_i = 1.0,
        gradient = :central,
        measure = :harris,
    )
    @test size(maps.response) == size(block_image)
    @test all(isfinite, maps.response)
end

