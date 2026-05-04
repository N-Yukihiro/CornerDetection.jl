using ImageFiltering: Kernel, KernelFactors, Pad, imfilter

function gaussian_filter(image::AbstractMatrix, sigma::Real, method::Symbol)
    method = _normalize_gaussian_method(method)
    sigma <= 0 && return copy(image)
    method == :none && return copy(image)

    if method == :fast
        if minimum(size(image)) <= 3
            return _fir_gaussian_filter(image, sigma)
        end
        kernel = KernelFactors.IIRGaussian((sigma, sigma))
        return imfilter(image, kernel, Pad(:replicate))
    end

    # R-compatible precise mode follows image.CornerDetectionHarris'
    # effective STD_GAUSSIAN path without linking to the R/C++ runtime.
    return _r_discrete_gaussian_filter(image, sigma)
end

function _fir_gaussian_filter(image::AbstractMatrix, sigma::Real)
    kernel = Kernel.gaussian(sigma)
    return imfilter(image, kernel, Pad(:replicate))
end

function _r_discrete_gaussian_filter(image::AbstractMatrix, sigma::Real)
    image_float = Float64.(image)
    row_count, col_count = size(image_float)
    support = floor(Int, 3 * sigma) + 1
    (support >= row_count || support >= col_count) && return copy(image_float)

    kernel = _r_discrete_gaussian_kernel(sigma, support)
    row_smoothed = similar(image_float)
    output = similar(image_float)

    _r_discrete_gaussian_rows!(row_smoothed, image_float, kernel)
    _r_discrete_gaussian_cols!(output, row_smoothed, kernel)
    return output
end

function _r_discrete_gaussian_kernel(sigma::Real, support::Integer)
    denominator = 2 * sigma * sigma
    kernel = Vector{Float64}(undef, support)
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
        image::AbstractMatrix{Float64},
        kernel::AbstractVector{Float64},
    )
    row_count, col_count = size(image)
    support = length(kernel)
    padded = Vector{Float64}(undef, support + col_count + support)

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
        image::AbstractMatrix{Float64},
        kernel::AbstractVector{Float64},
    )
    row_count, col_count = size(image)
    support = length(kernel)
    padded = Vector{Float64}(undef, support + row_count + support)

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
