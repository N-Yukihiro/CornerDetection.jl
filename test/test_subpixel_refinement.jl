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
end

