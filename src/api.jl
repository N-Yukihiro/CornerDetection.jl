"""
    harris_corners(image; kwargs...) -> Vector{Corner{Float64}}

Detect Harris-family corners in a greyscale numeric matrix.

`image` may be an `AbstractMatrix{<:Real}`. Colour image arrays are accepted by
a convenience method and converted to greyscale intensities on a 0-255 scale.

The returned `Corner` values use Julia image coordinates: `row` and `col` are
1-based, and `strength` is the selected response value.

Defaults prioritise compatibility with the effective behaviour of the ported R
package `image.CornerDetectionHarris`: `gaussian = :precise` and
`precision = :none`.

Keyword arguments:

- `k = 0.06`: Harris response coefficient.
- `sigma_d = 1.0`: Gaussian scale before gradient computation.
- `sigma_i = 2.5`: Gaussian integration scale for the autocorrelation matrix.
- `threshold = 130`: minimum response for candidate corners.
- `gaussian = :precise`: one of `:precise`, `:fast`, or `:none`.
  `:none` disables derivative image smoothing; for R compatibility,
  autocorrelation smoothing still uses `:fast` when `sigma_i > 0`. Set
  `sigma_i = 0` to fully disable Gaussian smoothing.
- `gradient = :central`: `:central`, `:central_difference`, or `:sobel`.
- `strategy = :all`: `:all`, `:sorted`, `:sort_all`, `:strongest`, `:n`,
  `:distributed`, or `:distributed_n`.
- `nselect = 1`: requested number of corners for selecting strategies.
- `measure = :harris`: `:harris`, `:shi_tomasi`, or `:harmonic_mean`.
- `nscales = 1`: current single-scale mode.
- `precision = :none`: `:none` or `:quadratic`.
- `cells = 10`: grid size for distributed selection.

`nscales > 1` and `precision = :quartic` are not implemented yet and throw
`ArgumentError`.
"""
function harris_corners(
        image::AbstractMatrix{<:Real};
        k::Real = 0.06,
        sigma_d::Real = 1.0,
        sigma_i::Real = 2.5,
        threshold::Real = 130,
        gaussian::Symbol = :precise,
        gradient::Symbol = :central,
        strategy::Symbol = :all,
        nselect::Integer = 1,
        measure::Symbol = :harris,
        nscales::Integer = 1,
        precision::Symbol = :none,
        cells::Integer = 10,
    )
    _require_nonnegative("sigma_d", sigma_d)
    _require_nonnegative("sigma_i", sigma_i)
    nscales == 1 ||
        throw(ArgumentError("nscales > 1 is not implemented yet"))

    gaussian_method = _normalize_gaussian_method(gaussian)
    gradient_method = _normalize_gradient_method(gradient)
    response_measure = _normalize_response_measure(measure)
    selection_strategy = _normalize_selection_strategy(strategy)
    precision_method = _normalize_precision_method(precision)

    image_float = _float_image(image)
    row_count, col_count = size(image_float)
    if row_count < 3 || col_count < 3
        return Corner{Float64}[]
    end

    maps = _harris_response_maps(
        image_float;
        k = k,
        sigma_d = sigma_d,
        sigma_i = sigma_i,
        gaussian = gaussian_method,
        gradient = gradient_method,
        measure = response_measure,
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
        strategy = selection_strategy,
        nselect = nselect,
        cells = cells,
        image_size = size(image_float),
    )
    refined_rows, refined_cols, refined_strengths = refined_corner_locations(
        maps.response,
        selected_rows,
        selected_cols,
        selected_strengths;
        precision = precision_method,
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

function harris_corners(image::AbstractMatrix{<:Colorant}; kwargs...)
    return harris_corners(_float_image(image); kwargs...)
end

"""
    harris_response_map(image; kwargs...)

Return intermediate response maps used by `harris_corners`.

The returned named tuple contains `smoothed_image`, `row_gradient`,
`col_gradient`, `row_autocorrelation`, `cross_autocorrelation`,
`col_autocorrelation`, and `response`.

Supported keyword arguments are `k`, `sigma_d`, `sigma_i`, `gaussian`,
`gradient`, `measure`, and `nscales`. Defaults match `harris_corners` where
applicable. `gaussian = :none` follows the same autocorrelation smoothing
semantics as `harris_corners`. `nscales > 1` is not implemented yet and throws
`ArgumentError`.
"""
function harris_response_map(
        image::AbstractMatrix{<:Real};
        k::Real = 0.06,
        sigma_d::Real = 1.0,
        sigma_i::Real = 2.5,
        gaussian::Symbol = :precise,
        gradient::Symbol = :central,
        measure::Symbol = :harris,
        nscales::Integer = 1,
    )
    _require_nonnegative("sigma_d", sigma_d)
    _require_nonnegative("sigma_i", sigma_i)
    nscales == 1 ||
        throw(ArgumentError("nscales > 1 is not implemented yet"))

    return _harris_response_maps(
        _float_image(image);
        k = k,
        sigma_d = sigma_d,
        sigma_i = sigma_i,
        gaussian = _normalize_gaussian_method(gaussian),
        gradient = _normalize_gradient_method(gradient),
        measure = _normalize_response_measure(measure),
    )
end

function harris_response_map(image::AbstractMatrix{<:Colorant}; kwargs...)
    return harris_response_map(_float_image(image); kwargs...)
end

function _harris_response_maps(
        image_float::AbstractMatrix{<:Real};
        k::Real,
        sigma_d::Real,
        sigma_i::Real,
        gaussian::Symbol,
        gradient::Symbol,
        measure::Symbol,
    )
    smoothed_image = gaussian_filter(image_float, sigma_d, gaussian)
    row_gradient, col_gradient = image_gradients(smoothed_image, gradient)
    row_autocorrelation, cross_autocorrelation, col_autocorrelation =
        autocorrelation_matrix(row_gradient, col_gradient; sigma = sigma_i, gaussian = gaussian)
    response = corner_response(
        row_autocorrelation,
        cross_autocorrelation,
        col_autocorrelation;
        measure = measure,
        k = k,
    )

    return (;
        smoothed_image,
        row_gradient,
        col_gradient,
        row_autocorrelation,
        cross_autocorrelation,
        col_autocorrelation,
        response,
    )
end
