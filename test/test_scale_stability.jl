function _is_ordered_subset(subset, source)
    source_index = firstindex(source)
    for value in subset
        while source_index <= lastindex(source) && source[source_index] != value
            source_index += 1
        end
        source_index <= lastindex(source) || return false
        source_index += 1
    end
    return true
end

@testset "Scale stability" begin
    image = reshape(collect(1:30), 5, 6)
    zoomed = CornerDetection._zoom_out_by_two(image)
    @test zoomed == image[1:2:3, 1:2:5]

    fine_corner = Corner(5.0, 7.0, 1.0)
    matching_coarse_corner = Corner(3.0, 4.0, 1.0)
    distant_coarse_corner = Corner(1.0, 1.0, 1.0)
    @test CornerDetection._scale_distance2(fine_corner, matching_coarse_corner) == 0.0
    @test CornerDetection._scale_distance2(fine_corner, distant_coarse_corner) > 0.0
    @test CornerDetection._scale_stable_corners(
        [fine_corner],
        [matching_coarse_corner],
        1.0,
    ) == [fine_corner]
    @test isempty(CornerDetection._scale_stable_corners([fine_corner], [distant_coarse_corner], 1.0))

    small_image = zeros(32, 32)
    small_image[9:24, 9:24] .= 255.0
    small_single_scale = harris_corners(
        small_image;
        gaussian = :none,
        sigma_d = 0.0,
        sigma_i = 1.0,
        threshold = 1.0e-6,
        precision = :none,
        strategy = :sort_all,
    )
    small_multi_scale = harris_corners(
        small_image;
        gaussian = :none,
        sigma_d = 0.0,
        sigma_i = 1.0,
        threshold = 1.0e-6,
        precision = :none,
        strategy = :sort_all,
        nscales = 3,
    )
    @test small_multi_scale == small_single_scale

    large_image = zeros(96, 96)
    large_image[25:72, 25:72] .= 255.0
    single_scale = harris_corners(
        large_image;
        gaussian = :none,
        sigma_d = 0.0,
        sigma_i = 1.0,
        threshold = 1.0e-6,
        precision = :none,
        strategy = :sort_all,
    )
    multi_scale = harris_corners(
        large_image;
        gaussian = :none,
        sigma_d = 0.0,
        sigma_i = 1.0,
        threshold = 1.0e-6,
        precision = :none,
        strategy = :sort_all,
        nscales = 2,
    )
    @test length(multi_scale) <= length(single_scale)
    @test _is_ordered_subset(multi_scale, single_scale)
end
