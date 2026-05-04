@testset "Gradient filters" begin
    linear_image = [row + 10col for row in 1:5, col in 1:5]

    row_gradient, col_gradient = CornerDetection.central_difference_gradients(linear_image)
    @test all(row_gradient .≈ 1.0)
    @test all(col_gradient .≈ 10.0)

    sobel_row_gradient, sobel_col_gradient = CornerDetection.sobel_gradients(linear_image)
    @test all(sobel_row_gradient .≈ 1.0)
    @test all(sobel_col_gradient .≈ 10.0)

    small_row_gradient, small_col_gradient =
        CornerDetection.central_difference_gradients(ones(2, 2))
    @test all(iszero, small_row_gradient)
    @test all(iszero, small_col_gradient)
end

