"""
    Corner{T}

Detected corner in Julia image coordinates.

`row` and `col` are 1-based coordinates in the input array.
`strength` is the selected corner response value at that location.

When subpixel refinement is enabled, `row` and `col` may be non-integer floating-point coordinates.
"""
struct Corner{T <: Real}
    row::T
    col::T
    strength::T
end

struct _HarrisParameters
    k::Float64
    sigma_d::Float64
    sigma_i::Float64
    threshold::Float64
    gaussian::Symbol
    gradient::Symbol
    strategy::Symbol
    nselect::Int
    measure::Symbol
    nscales::Int
    precision::Symbol
    cells::Int
end

function _HarrisParameters(;
        k::Real,
        sigma_d::Real,
        sigma_i::Real,
        threshold::Real,
        gaussian::Symbol,
        gradient::Symbol,
        strategy::Symbol,
        nselect::Integer,
        measure::Symbol,
        nscales::Integer,
        precision::Symbol,
        cells::Integer
)
    _require_nonnegative("sigma_d", sigma_d)
    _require_nonnegative("sigma_i", sigma_i)
    nscales >= 1 || throw(ArgumentError("nscales must be at least 1"))
    nselect >= 0 || throw(ArgumentError("nselect must be nonnegative"))
    cells > 0 || throw(ArgumentError("cells must be positive"))

    return _HarrisParameters(
        Float64(k),
        Float64(sigma_d),
        Float64(sigma_i),
        Float64(threshold),
        _normalize_gaussian_method(gaussian),
        _normalize_gradient_method(gradient),
        _normalize_selection_strategy(strategy),
        Int(nselect),
        _normalize_response_measure(measure),
        Int(nscales),
        _normalize_precision_method(precision),
        Int(cells)
    )
end

struct _HarrisScratch
    smoothed_image::Matrix{Float64}
    row_gradient::Matrix{Float64}
    col_gradient::Matrix{Float64}
    row_autocorrelation::Matrix{Float64}
    cross_autocorrelation::Matrix{Float64}
    col_autocorrelation::Matrix{Float64}
    gaussian_row_buffer::Matrix{Float64}
    skip_pixel::BitMatrix
    gaussian_kernel::Vector{Float64}
    gaussian_row_padding::Vector{Float64}
    gaussian_col_padding::Vector{Float64}
end

function _HarrisScratch(image_size::Tuple{<:Integer, <:Integer})
    row_count, col_count = image_size
    return _HarrisScratch(
        Matrix{Float64}(undef, row_count, col_count),
        Matrix{Float64}(undef, row_count, col_count),
        Matrix{Float64}(undef, row_count, col_count),
        Matrix{Float64}(undef, row_count, col_count),
        Matrix{Float64}(undef, row_count, col_count),
        Matrix{Float64}(undef, row_count, col_count),
        Matrix{Float64}(undef, row_count, col_count),
        falses(row_count, col_count),
        Float64[],
        Float64[],
        Float64[]
    )
end

"""
    HarrisWorkspace(image_size; nscales = 1)

Reusable workspace for repeated `harris_corners!` calls on images of `image_size`.

The workspace stores internal scratch arrays and candidate buffers.
It is not thread-safe: use one workspace per concurrent detection task.

Only the constructor and use with `harris_corners!` are part of the public contract; stored fields are implementation details and may change between minor releases.
"""
struct HarrisWorkspace
    image_size::Tuple{Int, Int}
    max_nscales::Int
    input_image::Base.RefValue{Matrix{Float64}}
    scratches::Vector{_HarrisScratch}
    coarse_images::Vector{Matrix{Float64}}
    coarse_corners::Vector{Vector{Corner{Float64}}}
    fine_corners::Vector{Vector{Corner{Float64}}}
    candidate_rows::Vector{Int}
    candidate_cols::Vector{Int}
    candidate_strengths::Vector{Float64}
    selected_indices::Vector{Int}
    distributed_buckets::Vector{Vector{Int}}
    distributed_bucket_positions::Vector{Int}
    stable_corners::Vector{Corner{Float64}}
    scale_bucket_indices::Vector{Vector{Int}}
    scale_bucket_keys::Vector{Tuple{Int, Int}}
    scale_bucket_dict::Dict{Tuple{Int, Int}, Vector{Int}}
end

function HarrisWorkspace(
        image_size::Tuple{<:Integer, <:Integer};
        nscales::Integer = 1
)
    row_count, col_count = image_size
    row_count >= 0 && col_count >= 0 ||
        throw(ArgumentError("image_size dimensions must be nonnegative"))
    nscales >= 1 || throw(ArgumentError("nscales must be at least 1"))

    level_sizes = Vector{Tuple{Int, Int}}(undef, Int(nscales))
    level_sizes[1] = (Int(row_count), Int(col_count))
    for level in 2:Int(nscales)
        previous_rows, previous_cols = level_sizes[level - 1]
        level_sizes[level] = (previous_rows ÷ 2, previous_cols ÷ 2)
    end

    scratches = [_HarrisScratch(level_size) for level_size in level_sizes]
    coarse_images = [Matrix{Float64}(undef, level_sizes[level]...)
                     for level in 2:Int(nscales)]
    corner_buffers = [Corner{Float64}[] for _ in 1:Int(nscales)]

    return HarrisWorkspace(
        (Int(row_count), Int(col_count)),
        Int(nscales),
        Ref(Matrix{Float64}(undef, 0, 0)),
        scratches,
        coarse_images,
        [Corner{Float64}[] for _ in 1:Int(nscales)],
        corner_buffers,
        Int[],
        Int[],
        Float64[],
        Int[],
        Vector{Int}[],
        Int[],
        Corner{Float64}[],
        Vector{Int}[],
        Tuple{Int, Int}[],
        Dict{Tuple{Int, Int}, Vector{Int}}()
    )
end

function _require_workspace(
        workspace::HarrisWorkspace,
        image_size::Tuple{<:Integer, <:Integer},
        nscales::Integer
)
    workspace.image_size == (Int(image_size[1]), Int(image_size[2])) ||
        throw(ArgumentError("workspace image_size does not match image size"))
    workspace.max_nscales >= nscales ||
        throw(ArgumentError("workspace nscales is smaller than requested nscales"))
    return nothing
end
