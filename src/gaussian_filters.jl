function gaussian_filter(image::AbstractMatrix, sigma::Real, method::Symbol)
    method = _normalize_gaussian_method(method)
    sigma <= 0 && return copy(image)
    method == :none && return copy(image)

    if method == :fast
        output = Matrix{Float64}(undef, size(image))
        row_buffer = similar(output)
        kernel_buffer = Float64[]
        return _fast_gaussian_filter!(output, image, sigma, row_buffer, kernel_buffer)
    end

    # R-compatible precise mode follows image.CornerDetectionHarris'
    # effective STD_GAUSSIAN path without linking to the R/C++ runtime.
    return _r_discrete_gaussian_filter(image, sigma)
end

function gaussian_filter!(
        output::AbstractMatrix{Float64},
        image::AbstractMatrix,
        sigma::Real,
        method::Symbol,
        row_buffer::AbstractMatrix{Float64},
        kernel_buffer::Vector{Float64} = Float64[],
        row_padding::Vector{Float64} = Float64[],
        col_padding::Vector{Float64} = Float64[],
    )
    method = _normalize_gaussian_method(method)
    _require_same_size(output, image, row_buffer)
    if sigma <= 0 || method == :none
        output === image || copyto!(output, image)
        return output
    end

    if method == :fast
        return _fast_gaussian_filter!(output, image, sigma, row_buffer, kernel_buffer)
    end

    # R-compatible precise mode follows image.CornerDetectionHarris'
    # effective STD_GAUSSIAN path without linking to the R/C++ runtime.
    return _r_discrete_gaussian_filter!(
        output,
        image,
        sigma,
        row_buffer,
        kernel_buffer,
        row_padding,
        col_padding,
    )
end

function _r_discrete_gaussian_filter(image::AbstractMatrix, sigma::Real)
    row_count, col_count = size(image)
    support = floor(Int, 3 * sigma) + 1
    output = Matrix{Float64}(undef, row_count, col_count)
    (support >= row_count || support >= col_count) && return copyto!(output, image)

    kernel = _r_discrete_gaussian_kernel(sigma, support)
    row_smoothed = similar(output)

    _r_discrete_gaussian_rows!(row_smoothed, image, kernel, Float64[])
    _r_discrete_gaussian_cols!(output, row_smoothed, kernel, Float64[])
    return output
end

function _r_discrete_gaussian_filter!(
        output::AbstractMatrix{Float64},
        image::AbstractMatrix,
        sigma::Real,
        row_buffer::AbstractMatrix{Float64},
        kernel_buffer::Vector{Float64} = Float64[],
        row_padding::Vector{Float64} = Float64[],
        col_padding::Vector{Float64} = Float64[],
    )
    row_count, col_count = size(image)
    support = floor(Int, 3 * sigma) + 1
    if support >= row_count || support >= col_count
        output === image || copyto!(output, image)
        return output
    end

    kernel = _r_discrete_gaussian_kernel!(kernel_buffer, sigma, support)
    _r_discrete_gaussian_rows!(row_buffer, image, kernel, row_padding)
    _r_discrete_gaussian_cols!(output, row_buffer, kernel, col_padding)
    return output
end

function _fast_gaussian_filter!(
        output::AbstractMatrix{Float64},
        image::AbstractMatrix,
        sigma::Real,
        row_buffer::AbstractMatrix{Float64},
        kernel_buffer::Vector{Float64},
    )
    row_count, col_count = size(image)
    support = floor(Int, 3 * sigma) + 1
    if support >= row_count || support >= col_count
        output === image || copyto!(output, image)
        return output
    end

    kernel = _r_discrete_gaussian_kernel!(kernel_buffer, sigma, support)
    _fast_gaussian_rows!(row_buffer, image, kernel)
    _fast_gaussian_cols!(output, row_buffer, kernel)
    return output
end

function _r_discrete_gaussian_kernel(sigma::Real, support::Integer)
    kernel = Vector{Float64}(undef, support)
    return _r_discrete_gaussian_kernel!(kernel, sigma, support)
end

function _r_discrete_gaussian_kernel!(
        kernel::Vector{Float64},
        sigma::Real,
        support::Integer,
    )
    resize!(kernel, support)
    denominator = 2 * sigma * sigma
    @inbounds for index in 1:support
        offset = index - 1
        kernel[index] =
            1 / (sigma * sqrt(2.0 * 3.1415926)) * exp(-(offset * offset) / denominator)
    end
    kernel ./= 2 * sum(kernel) - kernel[1]
    return kernel
end

function _r_discrete_gaussian_rows!(
        output::AbstractMatrix{Float64},
        image::AbstractMatrix,
        kernel::AbstractVector{Float64},
        padded::Vector{Float64},
    )
    row_count, col_count = size(image)
    support = length(kernel)
    resize!(padded, support + col_count + support)

    @inbounds for row in 1:row_count
        for index in (support + 1):(support + col_count)
            padded[index] = image[row, index - support]
        end

        padded_right_start = col_count + support
        for offset in 0:(support - 1)
            # Match upstream discrete_gaussian boundary extension exactly.
            padded[offset + 1] = image[row, support - offset + 1]
            padded[padded_right_start + offset + 1] = image[row, col_count - offset]
        end

        for index in (support + 1):(support + col_count)
            total = kernel[1] * padded[index]
            for kernel_index in 2:support
                offset = kernel_index - 1
                total += kernel[kernel_index] * (padded[index - offset] + padded[index + offset])
            end
            output[row, index - support] = total
        end
    end

    return output
end

function _r_discrete_gaussian_cols!(
        output::AbstractMatrix{Float64},
        image::AbstractMatrix,
        kernel::AbstractVector{Float64},
        padded::Vector{Float64},
    )
    row_count, col_count = size(image)
    support = length(kernel)
    resize!(padded, support + row_count + support)

    @inbounds for col in 1:col_count
        for index in (support + 1):(support + row_count)
            padded[index] = image[index - support, col]
        end

        padded_bottom_start = row_count + support
        for offset in 0:(support - 1)
            # Match upstream discrete_gaussian boundary extension exactly.
            padded[offset + 1] = image[support - offset + 1, col]
            padded[padded_bottom_start + offset + 1] = image[row_count - offset, col]
        end

        for index in (support + 1):(support + row_count)
            total = kernel[1] * padded[index]
            for kernel_index in 2:support
                offset = kernel_index - 1
                total += kernel[kernel_index] * (padded[index - offset] + padded[index + offset])
            end
            output[index - support, col] = total
        end
    end

    return output
end

function _fast_gaussian_rows!(
        output::AbstractMatrix{Float64},
        image::AbstractMatrix,
        kernel::AbstractVector{Float64},
    )
    row_count, col_count = size(image)
    support = length(kernel)

    @inbounds for row in 1:row_count, col in 1:col_count
        total = kernel[1] * image[row, col]
        for kernel_index in 2:support
            offset = kernel_index - 1
            left_col = max(1, col - offset)
            right_col = min(col_count, col + offset)
            total += kernel[kernel_index] *
                (image[row, left_col] + image[row, right_col])
        end
        output[row, col] = total
    end

    return output
end

function _fast_gaussian_cols!(
        output::AbstractMatrix{Float64},
        image::AbstractMatrix,
        kernel::AbstractVector{Float64},
    )
    row_count, col_count = size(image)
    support = length(kernel)

    @inbounds for col in 1:col_count, row in 1:row_count
        total = kernel[1] * image[row, col]
        for kernel_index in 2:support
            offset = kernel_index - 1
            top_row = max(1, row - offset)
            bottom_row = min(row_count, row + offset)
            total += kernel[kernel_index] *
                (image[top_row, col] + image[bottom_row, col])
        end
        output[row, col] = total
    end

    return output
end
