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
    row_count, col_count = size(image_float)
    if nscales <= 1 ||
            row_count <= _MIN_SCALE_STABILITY_DIMENSION ||
            col_count <= _MIN_SCALE_STABILITY_DIMENSION
        return _harris_corners_single_scale(
            image_float;
            k = k,
            sigma_d = sigma_d,
            sigma_i = sigma_i,
            threshold = threshold,
            gaussian = gaussian,
            gradient = gradient,
            strategy = strategy,
            nselect = nselect,
            measure = measure,
            precision = precision,
            cells = cells,
        )
    end

    coarse_image = _zoom_out_by_two(image_float)
    coarse_corners = _harris_corners_scale(
        coarse_image;
        k = k,
        sigma_d = sigma_d,
        sigma_i = sigma_i / 2,
        threshold = threshold,
        gaussian = gaussian,
        gradient = gradient,
        strategy = strategy,
        nselect = nselect,
        measure = measure,
        nscales = nscales - 1,
        precision = precision,
        cells = cells,
    )

    fine_corners = _harris_corners_single_scale(
        image_float;
        k = k,
        sigma_d = sigma_d,
        sigma_i = sigma_i,
        threshold = threshold,
        gaussian = gaussian,
        gradient = gradient,
        strategy = strategy,
        nselect = nselect,
        measure = measure,
        precision = precision,
        cells = cells,
    )

    return _scale_stable_corners(fine_corners, coarse_corners, sigma_i)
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
    row_count, col_count = size(image_float)
    if row_count < 3 || col_count < 3
        return Corner{Float64}[]
    end

    maps = _harris_response_maps(
        image_float;
        k = k,
        sigma_d = sigma_d,
        sigma_i = sigma_i,
        gaussian = gaussian,
        gradient = gradient,
        measure = measure,
    )

    nonmax_radius = max(1, floor(Int, 2 * sigma_i + 0.5))
    candidate_rows, candidate_cols, candidate_strengths = local_response_maxima(
        maps.response;
        threshold = threshold,
        radius = nonmax_radius,
    )
    selected_rows, selected_cols, selected_strengths = selected_corners(
        candidate_rows,
        candidate_cols,
        candidate_strengths;
        strategy = strategy,
        nselect = nselect,
        cells = cells,
        image_size = size(image_float),
    )
    refined_rows, refined_cols, refined_strengths = refined_corner_locations(
        maps.response,
        selected_rows,
        selected_cols,
        selected_strengths;
        precision = precision,
    )

    corners = Vector{Corner{Float64}}(undef, length(refined_strengths))
    @inbounds for index in eachindex(refined_strengths)
        corners[index] = Corner(
            refined_rows[index],
            refined_cols[index],
            refined_strengths[index],
        )
    end
    return corners
end

function _zoom_out_by_two(image::AbstractMatrix{<:Real})
    row_count, col_count = size(image)
    output = Matrix{Float64}(undef, row_count ÷ 2, col_count ÷ 2)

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
    isempty(fine_corners) && return Corner{Float64}[]
    isempty(coarse_corners) && return Corner{Float64}[]

    stable_corners = Corner{Float64}[]
    distance_threshold = Float64(sigma_i) * Float64(sigma_i)
    search_radius = ceil(Int, Float64(sigma_i))
    coarse_buckets = _coarse_corner_buckets(coarse_corners)

    for fine_corner in fine_corners
        matching_coarse_corner = false
        fine_bucket_row, fine_bucket_col = _projected_fine_corner_bucket(fine_corner)

        for bucket_row in (fine_bucket_row - search_radius):(fine_bucket_row + search_radius)
            for bucket_col in (fine_bucket_col - search_radius):(fine_bucket_col + search_radius)
                bucket_indices = get(coarse_buckets, (bucket_row, bucket_col), nothing)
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

function _coarse_corner_buckets(coarse_corners::AbstractVector{<:Corner})
    buckets = Dict{Tuple{Int, Int}, Vector{Int}}()

    for index in eachindex(coarse_corners)
        bucket_key = _coarse_corner_bucket(coarse_corners[index])
        bucket_indices = get!(() -> Int[], buckets, bucket_key)
        push!(bucket_indices, Int(index))
    end

    return buckets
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
