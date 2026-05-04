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

