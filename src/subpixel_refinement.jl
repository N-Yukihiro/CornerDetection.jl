function refined_corner_locations(
        response::AbstractMatrix,
        corner_rows::AbstractVector{<:Integer},
        corner_cols::AbstractVector{<:Integer},
        corner_strengths::AbstractVector;
        precision::Symbol,
    )
    precision == :none &&
        return Float64.(corner_rows), Float64.(corner_cols), Float64.(corner_strengths)
    precision == :quadratic ||
        throw(ArgumentError("precision must be normalized to :none or :quadratic"))

    return _quadratic_refined_corner_locations(response, corner_rows, corner_cols, corner_strengths)
end

function _quadratic_refined_corner_locations(
        response::AbstractMatrix,
        corner_rows::AbstractVector{<:Integer},
        corner_cols::AbstractVector{<:Integer},
        corner_strengths::AbstractVector,
    )
    row_count, col_count = size(response)
    corner_count = length(corner_rows)
    refined_rows = Vector{Float64}(undef, corner_count)
    refined_cols = Vector{Float64}(undef, corner_count)
    refined_strengths = Vector{Float64}(undef, corner_count)

    @inbounds for index in 1:corner_count
        row = corner_rows[index]
        col = corner_cols[index]

        if 1 < row < row_count && 1 < col < col_count
            col_derivative = 0.5 * (response[row, col + 1] - response[row, col - 1])
            row_derivative = 0.5 * (response[row + 1, col] - response[row - 1, col])

            col_second = response[row, col + 1] - 2 * response[row, col] + response[row, col - 1]
            row_second = response[row + 1, col] - 2 * response[row, col] + response[row - 1, col]
            cross_second = 0.25 * (
                response[row + 1, col + 1] - response[row + 1, col - 1] -
                response[row - 1, col + 1] + response[row - 1, col - 1]
            )

            determinant = row_second * col_second - cross_second * cross_second
            if abs(determinant) > eps(Float64)
                inverse_determinant = inv(determinant)
                row_offset = -(
                    col_second * row_derivative - cross_second * col_derivative
                ) * inverse_determinant
                col_offset = -(
                    -cross_second * row_derivative + row_second * col_derivative
                ) * inverse_determinant

                row_offset = clamp(row_offset, -0.5, 0.5)
                col_offset = clamp(col_offset, -0.5, 0.5)

                refined_rows[index] = clamp(row + row_offset, 1, row_count)
                refined_cols[index] = clamp(col + col_offset, 1, col_count)
                refined_strengths[index] =
                    response[row, col] +
                    0.5 * (row_derivative * row_offset + col_derivative * col_offset)
                continue
            end
        end

        refined_rows[index] = Float64(row)
        refined_cols[index] = Float64(col)
        refined_strengths[index] = Float64(corner_strengths[index])
    end

    return refined_rows, refined_cols, refined_strengths
end
