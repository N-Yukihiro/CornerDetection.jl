@testset "Corner selection" begin
    rows = [2, 3, 4, 5]
    cols = [5, 4, 3, 2]
    strengths = [1.0, 4.0, 2.0, 3.0]

    all_rows, all_cols, all_strengths = CornerDetection.selected_corners(
        rows,
        cols,
        strengths;
        strategy = :all,
        nselect = 1,
        cells = 2,
        image_size = (8, 8),
    )
    @test all_rows == rows
    @test all_cols == cols
    @test all_strengths == strengths

    sorted_rows, _, sorted_strengths = CornerDetection.selected_corners(
        rows,
        cols,
        strengths;
        strategy = :sort_all,
        nselect = 1,
        cells = 2,
        image_size = (8, 8),
    )
    @test sorted_rows == [3, 5, 4, 2]
    @test sorted_strengths == [4.0, 3.0, 2.0, 1.0]

    strongest_rows, _, strongest_strengths = CornerDetection.selected_corners(
        rows,
        cols,
        strengths;
        strategy = :n,
        nselect = 2,
        cells = 2,
        image_size = (8, 8),
    )
    @test strongest_rows == [3, 5]
    @test strongest_strengths == [4.0, 3.0]

    distributed_rows, _, _ = CornerDetection.selected_corners(
        rows,
        cols,
        strengths;
        strategy = :distributed_n,
        nselect = 2,
        cells = 2,
        image_size = (8, 8),
    )
    @test length(distributed_rows) == 2

    distributed_fill_rows = Int[]
    distributed_fill_cols = Int[]
    distributed_fill_strengths = Float64[]
    strength = 100.0
    for row in (5, 30, 55, 80), col in (5, 30, 55, 80)
        push!(distributed_fill_rows, row)
        push!(distributed_fill_cols, col)
        push!(distributed_fill_strengths, strength)
        strength -= 1
        push!(distributed_fill_rows, row + 1)
        push!(distributed_fill_cols, col + 1)
        push!(distributed_fill_strengths, strength)
        strength -= 1
    end

    _, _, filled_strengths = CornerDetection.selected_corners(
        distributed_fill_rows,
        distributed_fill_cols,
        distributed_fill_strengths;
        strategy = :distributed_n,
        nselect = 20,
        cells = 4,
        image_size = (100, 100),
    )
    @test length(filled_strengths) == 20
    @test filled_strengths == sort(distributed_fill_strengths; rev = true)[1:20]

    selected_indices = Int[]
    buckets = Vector{Int}[]
    CornerDetection.selected_corner_indices!(
        selected_indices,
        buckets,
        distributed_fill_rows,
        distributed_fill_cols,
        distributed_fill_strengths;
        strategy = :distributed_n,
        nselect = 20,
        cells = 4,
        image_size = (100, 100),
    )
    @test length(selected_indices) == 20
    @test distributed_fill_strengths[selected_indices] ==
        sort(distributed_fill_strengths; rev = true)[1:20]

    @test_throws ArgumentError CornerDetection.selected_corners(
        rows,
        cols,
        strengths;
        strategy = :all,
        nselect = -1,
        cells = 2,
        image_size = (8, 8),
    )
end
