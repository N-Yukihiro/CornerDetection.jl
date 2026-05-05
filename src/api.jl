"""
    harris_corners(image; kwargs...) -> Vector{Corner{Float64}}

Detect Harris-family corners in a greyscale numeric matrix.

`image` may be an `AbstractMatrix{<:Real}`.
Colour image arrays are accepted by a convenience method and converted to greyscale intensities on a 0-255 scale.

The returned `Corner` values use Julia image coordinates: `row` and `col` are 1-based, and `strength` is the selected response value.

Defaults prioritise compatibility with the effective behaviour of the ported R package `image.CornerDetectionHarris`: `gaussian = :precise` and
`precision = :none`.

Keyword arguments:

- `k = 0.06`: Harris response coefficient.
- `sigma_d = 1.0`: Gaussian scale before gradient computation.
- `sigma_i = 2.5`: Gaussian integration scale for the autocorrelation matrix.
- `threshold = 130`: minimum response for candidate corners.
- `gaussian = :precise`: one of `:precise`, `:fast`, or `:none`.
  `:precise` is the R-compatible default. `:fast` uses a low-allocation
  separable FIR approximation. `:none` disables derivative image smoothing;
  for R compatibility, autocorrelation smoothing still uses `:fast` when
  `sigma_i > 0`. Set `sigma_i = 0` to fully disable Gaussian smoothing.
- `gradient = :central`: `:central`, `:central_difference`, or `:sobel`.
- `strategy = :all`: `:all`, `:sorted`, `:sort_all`, `:strongest`, `:n`,
  `:distributed`, or `:distributed_n`.
- `nselect = 1`: requested number of corners for selecting strategies.
- `measure = :harris`: `:harris`, `:shi_tomasi`, or `:harmonic_mean`.
- `nscales = 1`: number of scales used for scale stability filtering.
- `precision = :none`: `:none`, `:quadratic`, or `:quartic`.
- `cells = 10`: grid size for distributed selection.

`nscales > 1` recursively keeps only corners with matching detections at coarser scales.
For compatibility with the ported R package, the recursive scale check stops and falls back to single-scale detection once either image dimension at the current scale is at most 64 pixels.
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
        cells::Integer = 10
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
        cells = cells
    )
    workspace = HarrisWorkspace(size(image); nscales = parameters.nscales)
    corners = Corner{Float64}[]
    return _harris_corners!(corners, image, workspace, parameters)
end

function harris_corners(image::AbstractMatrix{<:Colorant}; kwargs...)
    workspace = HarrisWorkspace(size(image); nscales = Int(get(kwargs, :nscales, 1)))
    corners = Corner{Float64}[]
    return harris_corners!(corners, image, workspace; kwargs...)
end

"""
    harris_corners!(corners, image, workspace; kwargs...) -> corners

Detect corners into caller-owned `corners` using a reusable `HarrisWorkspace`.

`corners` must be a `Vector{Corner{Float64}}`.
It is emptied before results are written.
`workspace` must have been created for the same image size and with at least the requested `nscales`.

Use this method for repeated detections when low allocation is more important than the convenience of allocating a fresh output vector.
"""
function harris_corners!(
        corners::Vector{Corner{Float64}},
        image::AbstractMatrix{<:Real},
        workspace::HarrisWorkspace;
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
        cells::Integer = 10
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
        cells = cells
    )
    return _harris_corners!(corners, image, workspace, parameters)
end

function harris_corners!(
        corners::Vector{Corner{Float64}},
        image::AbstractMatrix{<:Colorant},
        workspace::HarrisWorkspace;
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
        cells::Integer = 10
)
    return _harris_corners!(
        corners,
        image,
        workspace,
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
            nscales = nscales,
            precision = precision,
            cells = cells
        )
    )
end

function harris_corners!(corners::Vector, image, workspace::HarrisWorkspace; kwargs...)
    throw(ArgumentError("corners must be Vector{Corner{Float64}}"))
end

function _harris_corners!(
        corners::Vector{Corner{Float64}},
        image::AbstractMatrix,
        workspace::HarrisWorkspace,
        parameters::_HarrisParameters
)
    _require_workspace(workspace, size(image), parameters.nscales)
    image_float = _workspace_float_image!(workspace, image)
    empty!(corners)
    return _harris_corners_scale!(corners, image_float, workspace, 1, parameters)
end

"""
    harris_response_map(image; kwargs...)

Return intermediate response maps used by `harris_corners`.

The returned named tuple contains `smoothed_image`, `row_gradient`, `col_gradient`, `row_autocorrelation`, `cross_autocorrelation`, `col_autocorrelation`, and `response`.

Supported keyword arguments are `k`, `sigma_d`, `sigma_i`, `gaussian`, `gradient`, `measure`, and `nscales`.
Defaults match `harris_corners` where applicable.
`gaussian = :none` follows the same autocorrelation smoothing semantics as `harris_corners`.
`nscales` is validated for consistency, but this debugging helper returns the current-scale maps only.
Returned maps are independent arrays; this helper is intended for inspection, not as the zero-allocation execution path.
"""
function harris_response_map(
        image::AbstractMatrix{<:Real};
        k::Real = 0.06,
        sigma_d::Real = 1.0,
        sigma_i::Real = 2.5,
        gaussian::Symbol = :precise,
        gradient::Symbol = :central,
        measure::Symbol = :harris,
        nscales::Integer = 1
)
    _require_nonnegative("sigma_d", sigma_d)
    _require_nonnegative("sigma_i", sigma_i)
    nscales >= 1 || throw(ArgumentError("nscales must be at least 1"))

    return _harris_response_maps(
        _float_image(image);
        k = k,
        sigma_d = sigma_d,
        sigma_i = sigma_i,
        gaussian = _normalize_gaussian_method(gaussian),
        gradient = _normalize_gradient_method(gradient),
        measure = _normalize_response_measure(measure)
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
        measure::Symbol
)
    parameters = _HarrisParameters(;
        k = k,
        sigma_d = sigma_d,
        sigma_i = sigma_i,
        threshold = 0.0,
        gaussian = gaussian,
        gradient = gradient,
        strategy = :all,
        nselect = 1,
        measure = measure,
        nscales = 1,
        precision = :none,
        cells = 1
    )
    image_source = _float_image(image_float)
    smoothed_image = Matrix{Float64}(undef, size(image_source))
    gaussian_row_buffer = similar(smoothed_image)
    gaussian_kernel = Float64[]
    gaussian_row_padding = Float64[]
    gaussian_col_padding = Float64[]
    gaussian_filter!(
        smoothed_image,
        image_source,
        parameters.sigma_d,
        parameters.gaussian,
        gaussian_row_buffer,
        gaussian_kernel,
        gaussian_row_padding,
        gaussian_col_padding
    )
    gradient_source = (parameters.sigma_d <= 0 || parameters.gaussian == :none) ?
                      image_source :
                      smoothed_image
    row_gradient = Matrix{Float64}(undef, size(image_source))
    col_gradient = Matrix{Float64}(undef, size(image_source))
    image_gradients!(
        row_gradient,
        col_gradient,
        gradient_source,
        parameters.gradient
    )
    row_autocorrelation = Matrix{Float64}(undef, size(image_source))
    cross_autocorrelation = Matrix{Float64}(undef, size(image_source))
    col_autocorrelation = Matrix{Float64}(undef, size(image_source))
    autocorrelation_matrix!(
        row_autocorrelation,
        cross_autocorrelation,
        col_autocorrelation,
        row_gradient,
        col_gradient;
        sigma = parameters.sigma_i,
        gaussian = parameters.gaussian,
        row_buffer = gaussian_row_buffer,
        kernel_buffer = gaussian_kernel,
        row_padding = gaussian_row_padding,
        col_padding = gaussian_col_padding
    )

    response = Matrix{Float64}(undef, size(image_source))
    corner_response!(
        response,
        row_autocorrelation,
        cross_autocorrelation,
        col_autocorrelation;
        measure = parameters.measure,
        k = parameters.k
    )

    return (;
        smoothed_image,
        row_gradient,
        col_gradient,
        row_autocorrelation,
        cross_autocorrelation,
        col_autocorrelation,
        response
    )
end
