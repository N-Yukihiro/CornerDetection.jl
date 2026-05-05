function autocorrelation_matrix(
        row_gradient::AbstractMatrix,
        col_gradient::AbstractMatrix;
        sigma::Real,
        gaussian::Symbol,
    )
    _require_same_size(row_gradient, col_gradient)
    row_autocorrelation = Matrix{Float64}(undef, size(row_gradient))
    cross_autocorrelation = Matrix{Float64}(undef, size(row_gradient))
    col_autocorrelation = Matrix{Float64}(undef, size(row_gradient))
    row_buffer = Matrix{Float64}(undef, size(row_gradient))

    autocorrelation_matrix!(
        row_autocorrelation,
        cross_autocorrelation,
        col_autocorrelation,
        row_gradient,
        col_gradient;
        sigma = sigma,
        gaussian = gaussian,
        row_buffer = row_buffer,
    )

    return row_autocorrelation, cross_autocorrelation, col_autocorrelation
end

function autocorrelation_matrix!(
        row_autocorrelation::AbstractMatrix{Float64},
        cross_autocorrelation::AbstractMatrix{Float64},
        col_autocorrelation::AbstractMatrix{Float64},
        row_gradient::AbstractMatrix,
        col_gradient::AbstractMatrix;
        sigma::Real,
        gaussian::Symbol,
        row_buffer::AbstractMatrix{Float64},
        kernel_buffer::Vector{Float64} = Float64[],
        row_padding::Vector{Float64} = Float64[],
        col_padding::Vector{Float64} = Float64[],
    )
    _require_same_size(
        row_autocorrelation,
        cross_autocorrelation,
        col_autocorrelation,
        row_gradient,
        col_gradient,
        row_buffer,
    )

    @inbounds for index in eachindex(row_gradient, col_gradient)
        row_value = Float64(row_gradient[index])
        col_value = Float64(col_gradient[index])
        row_autocorrelation[index] = row_value * row_value
        cross_autocorrelation[index] = row_value * col_value
        col_autocorrelation[index] = col_value * col_value
    end

    # Upstream treats NO_GAUSSIAN as FAST_GAUSSIAN for autocorrelation smoothing.
    integration_method = gaussian == :none ? :fast : gaussian
    gaussian_filter!(
        row_autocorrelation,
        row_autocorrelation,
        sigma,
        integration_method,
        row_buffer,
        kernel_buffer,
        row_padding,
        col_padding,
    )
    gaussian_filter!(
        cross_autocorrelation,
        cross_autocorrelation,
        sigma,
        integration_method,
        row_buffer,
        kernel_buffer,
        row_padding,
        col_padding,
    )
    gaussian_filter!(
        col_autocorrelation,
        col_autocorrelation,
        sigma,
        integration_method,
        row_buffer,
        kernel_buffer,
        row_padding,
        col_padding,
    )

    return row_autocorrelation, cross_autocorrelation, col_autocorrelation
end

function harris_response(
        row_autocorrelation::AbstractMatrix,
        cross_autocorrelation::AbstractMatrix,
        col_autocorrelation::AbstractMatrix;
        k::Real = 0.06,
    )
    _require_same_size(row_autocorrelation, cross_autocorrelation, col_autocorrelation)
    response = Matrix{Float64}(undef, size(row_autocorrelation))
    harris_response!(
        response,
        row_autocorrelation,
        cross_autocorrelation,
        col_autocorrelation;
        k = k,
    )
    return response
end

function harris_response!(
        response::AbstractMatrix{Float64},
        row_autocorrelation::AbstractMatrix,
        cross_autocorrelation::AbstractMatrix,
        col_autocorrelation::AbstractMatrix;
        k::Real = 0.06,
    )
    _require_same_size(response, row_autocorrelation, cross_autocorrelation, col_autocorrelation)
    k_float = Float64(k)

    @inbounds for index in eachindex(response, row_autocorrelation, cross_autocorrelation, col_autocorrelation)
        row_value = Float64(row_autocorrelation[index])
        cross_value = Float64(cross_autocorrelation[index])
        col_value = Float64(col_autocorrelation[index])
        determinant = row_value * col_value - cross_value * cross_value
        trace = row_value + col_value
        response[index] = determinant - k_float * trace * trace
    end

    return response
end

function shi_tomasi_response(
        row_autocorrelation::AbstractMatrix,
        cross_autocorrelation::AbstractMatrix,
        col_autocorrelation::AbstractMatrix,
    )
    _require_same_size(row_autocorrelation, cross_autocorrelation, col_autocorrelation)
    response = Matrix{Float64}(undef, size(row_autocorrelation))
    shi_tomasi_response!(response, row_autocorrelation, cross_autocorrelation, col_autocorrelation)
    return response
end

function shi_tomasi_response!(
        response::AbstractMatrix{Float64},
        row_autocorrelation::AbstractMatrix,
        cross_autocorrelation::AbstractMatrix,
        col_autocorrelation::AbstractMatrix,
    )
    _require_same_size(response, row_autocorrelation, cross_autocorrelation, col_autocorrelation)

    @inbounds for index in eachindex(response, row_autocorrelation, cross_autocorrelation, col_autocorrelation)
        row_value = Float64(row_autocorrelation[index])
        cross_value = Float64(cross_autocorrelation[index])
        col_value = Float64(col_autocorrelation[index])
        trace = row_value + col_value
        difference = row_value - col_value
        discriminant = sqrt(difference * difference + 4 * cross_value * cross_value)
        response[index] = 0.5 * (trace - discriminant)
    end

    return response
end

function harmonic_mean_response(
        row_autocorrelation::AbstractMatrix,
        cross_autocorrelation::AbstractMatrix,
        col_autocorrelation::AbstractMatrix,
    )
    _require_same_size(row_autocorrelation, cross_autocorrelation, col_autocorrelation)
    response = Matrix{Float64}(undef, size(row_autocorrelation))
    harmonic_mean_response!(
        response,
        row_autocorrelation,
        cross_autocorrelation,
        col_autocorrelation,
    )
    return response
end

function harmonic_mean_response!(
        response::AbstractMatrix{Float64},
        row_autocorrelation::AbstractMatrix,
        cross_autocorrelation::AbstractMatrix,
        col_autocorrelation::AbstractMatrix,
    )
    _require_same_size(response, row_autocorrelation, cross_autocorrelation, col_autocorrelation)

    @inbounds for index in eachindex(response, row_autocorrelation, cross_autocorrelation, col_autocorrelation)
        row_value = Float64(row_autocorrelation[index])
        cross_value = Float64(cross_autocorrelation[index])
        col_value = Float64(col_autocorrelation[index])
        determinant = row_value * col_value - cross_value * cross_value
        trace = row_value + col_value
        response[index] = 2 * determinant / (trace + 0.0001)
    end

    return response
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

function corner_response!(
        response::AbstractMatrix{Float64},
        row_autocorrelation::AbstractMatrix,
        cross_autocorrelation::AbstractMatrix,
        col_autocorrelation::AbstractMatrix;
        measure::Symbol,
        k::Real = 0.06,
    )
    normalized_measure = _normalize_response_measure(measure)
    if normalized_measure == :harris
        return harris_response!(
            response,
            row_autocorrelation,
            cross_autocorrelation,
            col_autocorrelation;
            k = k,
        )
    elseif normalized_measure == :shi_tomasi
        return shi_tomasi_response!(
            response,
            row_autocorrelation,
            cross_autocorrelation,
            col_autocorrelation,
        )
    end
    return harmonic_mean_response!(
        response,
        row_autocorrelation,
        cross_autocorrelation,
        col_autocorrelation,
    )
end
