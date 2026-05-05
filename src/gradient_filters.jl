function central_difference_gradients(image::AbstractMatrix)
    image_float = _float_image(image)
    row_gradient = Matrix{Float64}(undef, size(image_float))
    col_gradient = Matrix{Float64}(undef, size(image_float))
    central_difference_gradients!(row_gradient, col_gradient, image_float)
    return row_gradient, col_gradient
end

function central_difference_gradients!(
        row_gradient::AbstractMatrix{Float64},
        col_gradient::AbstractMatrix{Float64},
        image::AbstractMatrix,
    )
    _require_same_size(row_gradient, col_gradient, image)
    row_count, col_count = size(image)
    fill!(row_gradient, 0.0)
    fill!(col_gradient, 0.0)

    (row_count < 3 || col_count < 3) && return row_gradient, col_gradient

    @inbounds for row in 2:(row_count - 1), col in 2:(col_count - 1)
        col_gradient[row, col] = 0.5 * (image[row, col + 1] - image[row, col - 1])
        row_gradient[row, col] = 0.5 * (image[row + 1, col] - image[row - 1, col])
    end

    _copy_gradient_edges!(row_gradient)
    _copy_gradient_edges!(col_gradient)
    return row_gradient, col_gradient
end

function sobel_gradients(image::AbstractMatrix)
    image_float = _float_image(image)
    row_gradient = Matrix{Float64}(undef, size(image_float))
    col_gradient = Matrix{Float64}(undef, size(image_float))
    sobel_gradients!(row_gradient, col_gradient, image_float)
    return row_gradient, col_gradient
end

function sobel_gradients!(
        row_gradient::AbstractMatrix{Float64},
        col_gradient::AbstractMatrix{Float64},
        image::AbstractMatrix,
    )
    _require_same_size(row_gradient, col_gradient, image)
    row_count, col_count = size(image)
    fill!(row_gradient, 0.0)
    fill!(col_gradient, 0.0)

    (row_count < 3 || col_count < 3) && return row_gradient, col_gradient

    @inbounds for row in 2:(row_count - 1), col in 2:(col_count - 1)
        col_gradient[row, col] =
            0.25 * (image[row, col + 1] - image[row, col - 1]) +
            0.125 * (
                image[row - 1, col + 1] + image[row + 1, col + 1] -
                image[row - 1, col - 1] - image[row + 1, col - 1]
            )
        row_gradient[row, col] =
            0.25 * (image[row + 1, col] - image[row - 1, col]) +
            0.125 * (
                image[row + 1, col + 1] + image[row + 1, col - 1] -
                image[row - 1, col + 1] - image[row - 1, col - 1]
            )
    end

    _copy_gradient_edges!(row_gradient)
    _copy_gradient_edges!(col_gradient)
    return row_gradient, col_gradient
end

function image_gradients(image::AbstractMatrix, method::Symbol)
    normalized_method = _normalize_gradient_method(method)
    normalized_method == :central_difference && return central_difference_gradients(image)
    return sobel_gradients(image)
end

function image_gradients!(
        row_gradient::AbstractMatrix{Float64},
        col_gradient::AbstractMatrix{Float64},
        image::AbstractMatrix,
        method::Symbol,
    )
    normalized_method = _normalize_gradient_method(method)
    if normalized_method == :central_difference
        return central_difference_gradients!(row_gradient, col_gradient, image)
    end
    return sobel_gradients!(row_gradient, col_gradient, image)
end

function _copy_gradient_edges!(gradient::AbstractMatrix)
    row_count, col_count = size(gradient)

    @inbounds for col in 2:(col_count - 1)
        gradient[1, col] = gradient[2, col]
        gradient[row_count, col] = gradient[row_count - 1, col]
    end

    @inbounds for row in 1:row_count
        gradient[row, 1] = gradient[row, 2]
        gradient[row, col_count] = gradient[row, col_count - 1]
    end

    return gradient
end
