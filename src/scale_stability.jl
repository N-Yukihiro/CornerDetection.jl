const _MIN_SCALE_STABILITY_DIMENSION = 64

function _harris_corners_scale(
        image_float::AbstractMatrix{<:Real};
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
        cells::Integer,
    )
    parameters = _HarrisParameters(;
        k = k,
        sigma_d = sigma_d,
        sigma_i = sigma_i,
        threshold = threshold,
        gaussian = gaussian,
        gradient = gradient,
        strategy = strategy,
        nselect = nselect,
        measure = measure,
        nscales = nscales,
        precision = precision,
        cells = cells,
    )
    return _harris_corners_scale(image_float, parameters)
end

function _harris_corners_scale(
        image_float::AbstractMatrix{<:Real},
        parameters::_HarrisParameters,
    )
    workspace = HarrisWorkspace(size(image_float); nscales = parameters.nscales)
    corners = Corner{Float64}[]
    return _harris_corners_scale!(corners, image_float, workspace, 1, parameters)
end

function _harris_corners_scale!(
        corners::Vector{Corner{Float64}},
        image_float::AbstractMatrix{<:Real},
        workspace::HarrisWorkspace,
        level::Integer,
        parameters::_HarrisParameters,
    )
    row_count, col_count = size(image_float)
    if parameters.nscales <= 1 ||
            row_count <= _MIN_SCALE_STABILITY_DIMENSION ||
            col_count <= _MIN_SCALE_STABILITY_DIMENSION
        return _harris_corners_single_scale!(corners, image_float, workspace, level, parameters)
    end

    coarse_image = workspace.coarse_images[level]
    _zoom_out_by_two!(coarse_image, image_float)
    coarse_parameters = _scaled_parameters(parameters)
    coarse_corners = workspace.coarse_corners[level]
    _harris_corners_scale!(
        coarse_corners,
        coarse_image,
        workspace,
        level + 1,
        coarse_parameters,
    )

    fine_corners = workspace.fine_corners[level]
    _harris_corners_single_scale!(fine_corners, image_float, workspace, level, parameters)
    return _scale_stable_corners!(
        corners,
        fine_corners,
        coarse_corners,
        parameters.sigma_i,
        workspace,
    )
end

function _scaled_parameters(parameters::_HarrisParameters)
    return _HarrisParameters(
        parameters.k,
        parameters.sigma_d,
        parameters.sigma_i / 2,
        parameters.threshold,
        parameters.gaussian,
        parameters.gradient,
        parameters.strategy,
        parameters.nselect,
        parameters.measure,
        parameters.nscales - 1,
        parameters.precision,
        parameters.cells,
    )
end

function _harris_corners_single_scale(
        image_float::AbstractMatrix{<:Real};
        k::Real,
        sigma_d::Real,
        sigma_i::Real,
        threshold::Real,
        gaussian::Symbol,
        gradient::Symbol,
        strategy::Symbol,
        nselect::Integer,
        measure::Symbol,
        precision::Symbol,
        cells::Integer,
    )
    return _harris_corners_single_scale(
        image_float,
        _HarrisParameters(;
            k = k,
            sigma_d = sigma_d,
            sigma_i = sigma_i,
            threshold = threshold,
            gaussian = gaussian,
            gradient = gradient,
            strategy = strategy,
            nselect = nselect,
            measure = measure,
            nscales = 1,
            precision = precision,
            cells = cells,
        ),
    )
end

function _harris_corners_single_scale(
        image_float::AbstractMatrix{<:Real},
        parameters::_HarrisParameters,
    )
    workspace = HarrisWorkspace(size(image_float))
    corners = Corner{Float64}[]
    _harris_corners_single_scale!(corners, image_float, workspace, 1, parameters)
    return corners
end

function _harris_corners_single_scale!(
        corners::Vector{Corner{Float64}},
        image_float::AbstractMatrix{<:Real},
        workspace::HarrisWorkspace,
        level::Integer,
        parameters::_HarrisParameters,
    )
    empty!(corners)
    row_count, col_count = size(image_float)
    if row_count < 3 || col_count < 3
        return corners
    end

    scratch = workspace.scratches[level]
    response = _compute_harris_response!(scratch, image_float, parameters)

    nonmax_radius = max(1, floor(Int, 2 * parameters.sigma_i + 0.5))
    local_response_maxima!(
        workspace.candidate_rows,
        workspace.candidate_cols,
        workspace.candidate_strengths,
        scratch.skip_pixel,
        response;
        threshold = parameters.threshold,
        radius = nonmax_radius,
    )

    return _selected_refined_corners!(
        corners,
        response,
        workspace.candidate_rows,
        workspace.candidate_cols,
        workspace.candidate_strengths,
        workspace,
        parameters;
        image_size = size(image_float),
    )
end

function _compute_harris_response!(
        scratch::_HarrisScratch,
        image_float::AbstractMatrix{<:Real},
        parameters::_HarrisParameters,
    )
    gaussian_filter!(
        scratch.smoothed_image,
        image_float,
        parameters.sigma_d,
        parameters.gaussian,
        scratch.gaussian_row_buffer,
        scratch.gaussian_kernel,
        scratch.gaussian_row_padding,
        scratch.gaussian_col_padding,
    )
    gradient_source =
        (parameters.sigma_d <= 0 || parameters.gaussian == :none) ?
        image_float :
        scratch.smoothed_image
    image_gradients!(
        scratch.row_gradient,
        scratch.col_gradient,
        gradient_source,
        parameters.gradient,
    )
    autocorrelation_matrix!(
        scratch.row_autocorrelation,
        scratch.cross_autocorrelation,
        scratch.col_autocorrelation,
        scratch.row_gradient,
        scratch.col_gradient;
        sigma = parameters.sigma_i,
        gaussian = parameters.gaussian,
        row_buffer = scratch.gaussian_row_buffer,
        kernel_buffer = scratch.gaussian_kernel,
        row_padding = scratch.gaussian_row_padding,
        col_padding = scratch.gaussian_col_padding,
    )
    corner_response!(
        scratch.row_autocorrelation,
        scratch.row_autocorrelation,
        scratch.cross_autocorrelation,
        scratch.col_autocorrelation;
        measure = parameters.measure,
        k = parameters.k,
    )
    return scratch.row_autocorrelation
end

function _selected_refined_corners!(
        corners::Vector{Corner{Float64}},
        response::AbstractMatrix,
        candidate_rows::AbstractVector{<:Integer},
        candidate_cols::AbstractVector{<:Integer},
        candidate_strengths::AbstractVector,
        workspace::HarrisWorkspace,
        parameters::_HarrisParameters;
        image_size::Tuple{<:Integer, <:Integer},
    )
    empty!(corners)
    if parameters.strategy == :all
        @inbounds for index in eachindex(candidate_strengths)
            push!(
                corners,
                refined_corner(
                    response,
                    candidate_rows[index],
                    candidate_cols[index],
                    candidate_strengths[index],
                    parameters.precision,
                ),
            )
        end
        return corners
    end

    selected_corner_indices!(
        workspace.selected_indices,
        workspace.distributed_buckets,
        workspace.distributed_bucket_positions,
        candidate_rows,
        candidate_cols,
        candidate_strengths,
        parameters.strategy,
        parameters.nselect,
        parameters.cells,
        image_size,
    )
    @inbounds for source_index in workspace.selected_indices
        push!(
            corners,
            refined_corner(
                response,
                candidate_rows[source_index],
                candidate_cols[source_index],
                candidate_strengths[source_index],
                parameters.precision,
            ),
        )
    end
    return corners
end

function _zoom_out_by_two(image::AbstractMatrix{<:Real})
    row_count, col_count = size(image)
    output = Matrix{Float64}(undef, row_count ÷ 2, col_count ÷ 2)
    return _zoom_out_by_two!(output, image)
end

function _zoom_out_by_two!(
        output::AbstractMatrix{Float64},
        image::AbstractMatrix{<:Real},
    )
    @inbounds for row in axes(output, 1), col in axes(output, 2)
        output[row, col] = Float64(image[2 * row - 1, 2 * col - 1])
    end

    return output
end

function _scale_stable_corners(
        fine_corners::AbstractVector{<:Corner},
        coarse_corners::AbstractVector{<:Corner},
        sigma_i::Real,
    )
    stable_corners = Corner{Float64}[]
    return _scale_stable_corners!(
        stable_corners,
        fine_corners,
        coarse_corners,
        sigma_i,
        nothing,
    )
end

function _scale_stable_corners!(
        stable_corners::Vector{Corner{Float64}},
        fine_corners::AbstractVector{<:Corner},
        coarse_corners::AbstractVector{<:Corner},
        sigma_i::Real,
        workspace,
    )
    empty!(stable_corners)
    isempty(fine_corners) && return stable_corners
    isempty(coarse_corners) && return stable_corners

    distance_threshold = Float64(sigma_i) * Float64(sigma_i)
    search_radius = ceil(Int, Float64(sigma_i))
    coarse_buckets = _coarse_corner_buckets(coarse_corners, workspace)

    for fine_corner in fine_corners
        matching_coarse_corner = false
        fine_bucket_row, fine_bucket_col = _projected_fine_corner_bucket(fine_corner)

        for bucket_row in (fine_bucket_row - search_radius):(fine_bucket_row + search_radius)
            for bucket_col in (fine_bucket_col - search_radius):(fine_bucket_col + search_radius)
                bucket_indices = _scale_bucket_indices(coarse_buckets, (bucket_row, bucket_col))
                bucket_indices === nothing && continue

                for coarse_index in bucket_indices
                    if _scale_distance2(fine_corner, coarse_corners[coarse_index]) <=
                            distance_threshold
                        matching_coarse_corner = true
                        break
                    end
                end

                matching_coarse_corner && break
            end
            matching_coarse_corner && break
        end
        matching_coarse_corner && push!(stable_corners, fine_corner)
    end

    return stable_corners
end

function _coarse_corner_buckets(coarse_corners::AbstractVector{<:Corner}, workspace::Nothing)
    buckets = Dict{Tuple{Int, Int}, Vector{Int}}()

    for index in eachindex(coarse_corners)
        bucket_key = _coarse_corner_bucket(coarse_corners[index])
        bucket_indices = get!(() -> Int[], buckets, bucket_key)
        push!(bucket_indices, Int(index))
    end

    return buckets
end

function _coarse_corner_buckets(
        coarse_corners::AbstractVector{<:Corner},
        workspace::HarrisWorkspace,
    )
    empty!(workspace.scale_bucket_dict)
    used_bucket_count = 0

    for index in eachindex(coarse_corners)
        bucket_key = _coarse_corner_bucket(coarse_corners[index])
        bucket_indices = get(workspace.scale_bucket_dict, bucket_key, nothing)
        if bucket_indices === nothing
            used_bucket_count += 1
            if length(workspace.scale_bucket_indices) < used_bucket_count
                push!(workspace.scale_bucket_indices, Int[])
            end
            bucket_indices = workspace.scale_bucket_indices[used_bucket_count]
            empty!(bucket_indices)
            workspace.scale_bucket_dict[bucket_key] = bucket_indices
        end
        push!(bucket_indices, Int(index))
    end

    return workspace.scale_bucket_dict
end

function _scale_bucket_indices(
        buckets::Dict{Tuple{Int, Int}, Vector{Int}},
        bucket_key::Tuple{Int, Int},
    )
    return get(buckets, bucket_key, nothing)
end

function _coarse_corner_bucket(corner::Corner)
    return floor(Int, corner.row - 1), floor(Int, corner.col - 1)
end

function _projected_fine_corner_bucket(corner::Corner)
    return floor(Int, (corner.row - 1) / 2), floor(Int, (corner.col - 1) / 2)
end

function _scale_distance2(fine_corner::Corner, coarse_corner::Corner)
    fine_row_zero = fine_corner.row - 1
    fine_col_zero = fine_corner.col - 1
    coarse_row_zero = coarse_corner.row - 1
    coarse_col_zero = coarse_corner.col - 1

    row_delta = coarse_row_zero - fine_row_zero / 2
    col_delta = coarse_col_zero - fine_col_zero / 2
    return row_delta * row_delta + col_delta * col_delta
end
