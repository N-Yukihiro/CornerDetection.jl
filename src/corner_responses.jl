function autocorrelation_matrix(
        row_gradient::AbstractMatrix,
        col_gradient::AbstractMatrix;
        sigma::Real,
        gaussian::Symbol,
    )
    _require_same_size(row_gradient, col_gradient)
    row_autocorrelation = row_gradient .* row_gradient
    cross_autocorrelation = row_gradient .* col_gradient
    col_autocorrelation = col_gradient .* col_gradient

    # Upstream treats NO_GAUSSIAN as FAST_GAUSSIAN for autocorrelation smoothing.
    integration_method = gaussian == :none ? :fast : gaussian
    row_autocorrelation = gaussian_filter(row_autocorrelation, sigma, integration_method)
    cross_autocorrelation = gaussian_filter(cross_autocorrelation, sigma, integration_method)
    col_autocorrelation = gaussian_filter(col_autocorrelation, sigma, integration_method)

    return row_autocorrelation, cross_autocorrelation, col_autocorrelation
end

function harris_response(
        row_autocorrelation::AbstractMatrix,
        cross_autocorrelation::AbstractMatrix,
        col_autocorrelation::AbstractMatrix;
        k::Real = 0.06,
    )
    _require_same_size(row_autocorrelation, cross_autocorrelation, col_autocorrelation)
    determinant = row_autocorrelation .* col_autocorrelation .- cross_autocorrelation .* cross_autocorrelation
    trace = row_autocorrelation .+ col_autocorrelation
    return determinant .- k .* trace .* trace
end

function shi_tomasi_response(
        row_autocorrelation::AbstractMatrix,
        cross_autocorrelation::AbstractMatrix,
        col_autocorrelation::AbstractMatrix,
    )
    _require_same_size(row_autocorrelation, cross_autocorrelation, col_autocorrelation)
    trace = row_autocorrelation .+ col_autocorrelation
    difference = row_autocorrelation .- col_autocorrelation
    discriminant = sqrt.(difference .* difference .+ 4 .* cross_autocorrelation .* cross_autocorrelation)
    return 0.5 .* (trace .- discriminant)
end

function harmonic_mean_response(
        row_autocorrelation::AbstractMatrix,
        cross_autocorrelation::AbstractMatrix,
        col_autocorrelation::AbstractMatrix,
    )
    _require_same_size(row_autocorrelation, cross_autocorrelation, col_autocorrelation)
    determinant = row_autocorrelation .* col_autocorrelation .- cross_autocorrelation .* cross_autocorrelation
    trace = row_autocorrelation .+ col_autocorrelation
    return @. 2 * determinant / (trace + 0.0001)
end

function corner_response(
        row_autocorrelation::AbstractMatrix,
        cross_autocorrelation::AbstractMatrix,
        col_autocorrelation::AbstractMatrix;
        measure::Symbol,
        k::Real = 0.06,
    )
    normalized_measure = _normalize_response_measure(measure)
    if normalized_measure == :harris
        return harris_response(row_autocorrelation, cross_autocorrelation, col_autocorrelation; k = k)
    elseif normalized_measure == :shi_tomasi
        return shi_tomasi_response(row_autocorrelation, cross_autocorrelation, col_autocorrelation)
    end
    return harmonic_mean_response(row_autocorrelation, cross_autocorrelation, col_autocorrelation)
end
