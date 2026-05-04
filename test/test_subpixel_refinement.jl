@testset "Subpixel refinement" begin
    response = zeros(5, 5)
    for row in 2:4, col in 2:4
        response[row, col] = -((row - 2.8)^2 + (col - 3.1)^2) + 10
    end

    refined_rows, refined_cols, refined_strengths =
        CornerDetection.refined_corner_locations(
            response,
            [3],
            [3],
            [response[3, 3]];
            precision = :quadratic,
        )

    @test abs(refined_rows[1] - 2.8) < 0.05
    @test abs(refined_cols[1] - 3.1) < 0.05
    @test refined_strengths[1] > response[3, 3]

    unrefined_rows, unrefined_cols, unrefined_strengths =
        CornerDetection.refined_corner_locations(
            response,
            [3],
            [3],
            [response[3, 3]];
            precision = :none,
        )
    @test unrefined_rows == [3.0]
    @test unrefined_cols == [3.0]
    @test unrefined_strengths == [response[3, 3]]

    quartic_rows, quartic_cols, quartic_strengths =
        CornerDetection.refined_corner_locations(
            response,
            [3],
            [3],
            [response[3, 3]];
            precision = :quartic,
        )
    @test abs(quartic_rows[1] - 2.8) < 0.05
    @test abs(quartic_cols[1] - 3.1) < 0.05
    @test quartic_strengths[1] > response[3, 3]

    singular_rows, singular_cols, singular_strengths =
        CornerDetection.refined_corner_locations(
            fill(1.0, 5, 5),
            [3],
            [3],
            [1.0];
            precision = :quartic,
        )
    @test singular_rows == [3.0]
    @test singular_cols == [3.0]
    @test singular_strengths == [1.0]

    border_rows, border_cols, border_strengths =
        CornerDetection.refined_corner_locations(
            response,
            [1],
            [1],
            [response[1, 1]];
            precision = :quartic,
        )
    @test border_rows == [1.0]
    @test border_cols == [1.0]
    @test border_strengths == [response[1, 1]]

    outside_response = zeros(5, 5)
    for row in axes(outside_response, 1), col in axes(outside_response, 2)
        outside_response[row, col] = -((row - 5.0)^2 + (col - 5.0)^2) + 20
    end
    outside_rows, outside_cols, outside_strengths =
        CornerDetection.refined_corner_locations(
            outside_response,
            [3],
            [3],
            [outside_response[3, 3]];
            precision = :quartic,
        )
    @test outside_rows == [3.0]
    @test outside_cols == [3.0]
    @test outside_strengths == [outside_response[3, 3]]
end
