@testset "Non-maximum suppression" begin
    response = zeros(5, 5)
    response[3, 3] = 10.0
    rows, cols, strengths = CornerDetection.local_response_maxima(
        response;
        threshold = 1.0,
        radius = 1,
    )
    @test rows == [3]
    @test cols == [3]
    @test strengths == [10.0]

    high_threshold_rows, _, _ = CornerDetection.local_response_maxima(
        response;
        threshold = 11.0,
        radius = 1,
    )
    @test isempty(high_threshold_rows)

    plateau = zeros(5, 5)
    plateau[3, 3] = 10.0
    plateau[3, 4] = 10.0
    plateau_rows, _, _ = CornerDetection.local_response_maxima(
        plateau;
        threshold = 1.0,
        radius = 1,
    )
    @test length(plateau_rows) == 1

    too_small_rows, _, _ = CornerDetection.local_response_maxima(
        response;
        threshold = 0.0,
        radius = 2,
    )
    @test isempty(too_small_rows)
end
