@testset "Gaussian filters" begin
    image = reshape(collect(1.0:25.0), 5, 5)
    expected = [
        5.360158469760094 7.355409868022367 11.748858319169564 16.390169442552615 19.595601987695463
        5.759208749412548 7.754460147674821 12.147908598822019 16.789219722205072 19.994652267347917
        6.637898439641988 8.63314983790426 13.026598289051456 17.66790941243451 20.873341957577356
        7.566160664318598 9.56141206258087 13.954860513728066 18.59617163711112 21.801604182253968
        8.207247173347167 10.20249857160944 14.595947022756636 19.23725814613969 22.442690691282536
    ]

    @test CornerDetection.gaussian_filter(image, 1.0, :precise) ≈ expected
    @test CornerDetection.gaussian_filter(image, 0.0, :precise) == image
    @test CornerDetection.gaussian_filter(ones(3, 3), 1.0, :precise) == ones(3, 3)

    fast_small = CornerDetection.gaussian_filter(ones(3, 3), 1.0, :fast)
    @test fast_small ≈ ones(3, 3)

    fast = CornerDetection.gaussian_filter(image, 1.0, :fast)
    @test size(fast) == size(image)
    @test all(isfinite, fast)
    @test_throws ArgumentError CornerDetection.gaussian_filter(
        image,
        1.0,
        Symbol("fast", "_iir"),
    )
end
