@testset "Corner response measures" begin
    row_auto = [2.0 4.0; 1.0 3.0]
    cross_auto = [0.5 1.0; 0.0 0.5]
    col_auto = [3.0 5.0; 2.0 4.0]

    response = CornerDetection.harris_response(row_auto, cross_auto, col_auto; k = 0.06)
    expected = (row_auto .* col_auto .- cross_auto .* cross_auto) .-
        0.06 .* (row_auto .+ col_auto) .* (row_auto .+ col_auto)
    @test response ≈ expected

    shi_tomasi = CornerDetection.shi_tomasi_response(row_auto, cross_auto, col_auto)
    @test size(shi_tomasi) == size(row_auto)
    @test all(isfinite, shi_tomasi)

    harmonic = CornerDetection.harmonic_mean_response(row_auto, cross_auto, col_auto)
    harmonic_expected = @. 2 * (row_auto * col_auto - cross_auto * cross_auto) /
        (row_auto + col_auto + 0.0001)
    @test harmonic ≈ harmonic_expected

    @test_throws ArgumentError CornerDetection.harris_response(row_auto, cross_auto, ones(3, 3))
end

@testset "Autocorrelation smoothing" begin
    row_gradient = reshape(collect(1.0:25.0), 5, 5)
    col_gradient = reverse(row_gradient; dims = 2)

    none_smoothed = CornerDetection.autocorrelation_matrix(
        row_gradient,
        col_gradient;
        sigma = 1.0,
        gaussian = :none,
    )
    fast_smoothed = CornerDetection.autocorrelation_matrix(
        row_gradient,
        col_gradient;
        sigma = 1.0,
        gaussian = :fast,
    )
    @test none_smoothed[1] ≈ fast_smoothed[1]
    @test none_smoothed[2] ≈ fast_smoothed[2]
    @test none_smoothed[3] ≈ fast_smoothed[3]

    no_smoothing = CornerDetection.autocorrelation_matrix(
        row_gradient,
        col_gradient;
        sigma = 0.0,
        gaussian = :none,
    )
    @test no_smoothing[1] == row_gradient .* row_gradient
    @test no_smoothing[2] == row_gradient .* col_gradient
    @test no_smoothing[3] == col_gradient .* col_gradient
end
