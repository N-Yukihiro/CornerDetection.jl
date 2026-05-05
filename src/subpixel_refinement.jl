const _QUARTIC_SINGULAR_DETERMINANT_TOLERANCE2 = 1.0e-10
const _QUARTIC_GRADIENT_CONVERGENCE_TOLERANCE2 = 1.0e-10
const _QUARTIC_MAX_NEWTON_ITERATIONS = 20

function refined_corner_locations(
        response::AbstractMatrix,
        corner_rows::AbstractVector{<:Integer},
        corner_cols::AbstractVector{<:Integer},
        corner_strengths::AbstractVector;
        precision::Symbol,
    )
    precision == :none &&
        return Float64.(corner_rows), Float64.(corner_cols), Float64.(corner_strengths)
    precision in (:quadratic, :quartic) ||
        throw(ArgumentError("precision must be normalized to :none, :quadratic, or :quartic"))

    if precision == :quadratic
        return _quadratic_refined_corner_locations(response, corner_rows, corner_cols, corner_strengths)
    end
    return _quartic_refined_corner_locations(response, corner_rows, corner_cols, corner_strengths)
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

function refined_corner(
        response::AbstractMatrix,
        row::Integer,
        col::Integer,
        strength::Real,
        precision::Symbol,
    )
    precision == :none && return Corner(Float64(row), Float64(col), Float64(strength))
    precision == :quadratic && return _quadratic_refined_corner(response, row, col, strength)
    precision == :quartic && return _quartic_refined_corner(response, row, col, strength)
    throw(ArgumentError("precision must be normalized to :none, :quadratic, or :quartic"))
end

function _quadratic_refined_corner(
        response::AbstractMatrix,
        row::Integer,
        col::Integer,
        strength::Real,
    )
    row_count, col_count = size(response)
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

            refined_row = clamp(row + row_offset, 1, row_count)
            refined_col = clamp(col + col_offset, 1, col_count)
            refined_strength =
                response[row, col] +
                0.5 * (row_derivative * row_offset + col_derivative * col_offset)
            return Corner(refined_row, refined_col, refined_strength)
        end
    end

    return Corner(Float64(row), Float64(col), Float64(strength))
end

function _quartic_refined_corner_locations(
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
            values = (
                Float64(response[row - 1, col - 1]),
                Float64(response[row - 1, col]),
                Float64(response[row - 1, col + 1]),
                Float64(response[row, col - 1]),
                Float64(response[row, col]),
                Float64(response[row, col + 1]),
                Float64(response[row + 1, col - 1]),
                Float64(response[row + 1, col]),
                Float64(response[row + 1, col + 1]),
            )
            interpolation = _quartic_interpolation(values)

            if interpolation !== nothing
                col_offset, row_offset, strength = interpolation
                refined_rows[index] = row + row_offset
                refined_cols[index] = col + col_offset
                refined_strengths[index] = strength
                continue
            end
        end

        refined_rows[index] = Float64(row)
        refined_cols[index] = Float64(col)
        refined_strengths[index] = Float64(corner_strengths[index])
    end

    return refined_rows, refined_cols, refined_strengths
end

function _quartic_refined_corner(
        response::AbstractMatrix,
        row::Integer,
        col::Integer,
        strength::Real,
    )
    row_count, col_count = size(response)
    if 1 < row < row_count && 1 < col < col_count
        values = (
            Float64(response[row - 1, col - 1]),
            Float64(response[row - 1, col]),
            Float64(response[row - 1, col + 1]),
            Float64(response[row, col - 1]),
            Float64(response[row, col]),
            Float64(response[row, col + 1]),
            Float64(response[row + 1, col - 1]),
            Float64(response[row + 1, col]),
            Float64(response[row + 1, col + 1]),
        )
        interpolation = _quartic_interpolation(values)

        if interpolation !== nothing
            col_offset, row_offset, refined_strength = interpolation
            return Corner(row + row_offset, col + col_offset, refined_strength)
        end
    end

    return Corner(Float64(row), Float64(col), Float64(strength))
end

function _quartic_interpolation(values::NTuple{9, Float64})
    coefficients = _quartic_coefficients(values)
    col_offset = 0.0
    row_offset = 0.0

    for _ in 1:_QUARTIC_MAX_NEWTON_ITERATIONS
        col_gradient, row_gradient =
            _quartic_gradient(coefficients, col_offset, row_offset)
        h_col_col, h_col_row, h_row_row =
            _quartic_hessian(coefficients, col_offset, row_offset)

        determinant = h_col_col * h_row_row - h_col_row * h_col_row
        determinant * determinant < _QUARTIC_SINGULAR_DETERMINANT_TOLERANCE2 &&
            return nothing

        col_increment =
            (col_gradient * h_row_row - row_gradient * h_col_row) / determinant
        row_increment =
            (row_gradient * h_col_col - col_gradient * h_col_row) / determinant

        col_offset -= col_increment
        row_offset -= row_increment

        updated_col_gradient, updated_row_gradient =
            _quartic_gradient(coefficients, col_offset, row_offset)
        if updated_col_gradient * updated_col_gradient +
                updated_row_gradient * updated_row_gradient <=
                _QUARTIC_GRADIENT_CONVERGENCE_TOLERANCE2
            break
        end
    end

    if !isfinite(col_offset) || !isfinite(row_offset) ||
            col_offset < -1 || col_offset > 1 || row_offset < -1 || row_offset > 1
        return nothing
    end

    strength = _quartic_value(coefficients, col_offset, row_offset)
    isfinite(strength) || return nothing
    return col_offset, row_offset, strength
end

function _quartic_coefficients(values::NTuple{9, Float64})
    m0, m1, m2, m3, m4, m5, m6, m7, m8 = values
    return (
        m4 - 0.5 * (m1 + m3 + m5 + m7) + 0.25 * (m0 + m2 + m6 + m8),
        0.5 * (m1 - m7) + 0.25 * (-m0 - m2 + m6 + m8),
        0.5 * (m3 - m5) + 0.25 * (-m0 + m2 - m6 + m8),
        0.5 * (m3 + m5) - m4,
        0.5 * (m1 + m7) - m4,
        0.25 * (m0 - m2 - m6 + m8),
        0.5 * (m5 - m3),
        0.5 * (m7 - m1),
        m4,
    )
end

function _quartic_value(coefficients::NTuple{9, Float64}, col_offset::Float64, row_offset::Float64)
    a0, a1, a2, a3, a4, a5, a6, a7, a8 = coefficients
    return (
        a0 * col_offset * col_offset * row_offset * row_offset +
        a1 * col_offset * col_offset * row_offset +
        a2 * col_offset * row_offset * row_offset +
        a3 * col_offset * col_offset +
        a4 * row_offset * row_offset +
        a5 * col_offset * row_offset +
        a6 * col_offset +
        a7 * row_offset +
        a8
    )
end

function _quartic_gradient(
        coefficients::NTuple{9, Float64},
        col_offset::Float64,
        row_offset::Float64,
    )
    a0, a1, a2, a3, a4, a5, a6, a7, _ = coefficients
    col_gradient =
        2 * a0 * col_offset * row_offset * row_offset +
        2 * a1 * col_offset * row_offset +
        2 * a2 * row_offset * row_offset +
        2 * a3 * col_offset +
        a5 * row_offset +
        a6
    row_gradient =
        2 * a0 * col_offset * col_offset * row_offset +
        2 * a1 * col_offset * col_offset +
        2 * a2 * col_offset * row_offset +
        2 * a4 * row_offset +
        a5 * col_offset +
        a7
    return col_gradient, row_gradient
end

function _quartic_hessian(
        coefficients::NTuple{9, Float64},
        col_offset::Float64,
        row_offset::Float64,
    )
    a0, a1, a2, a3, a4, a5, _, _, _ = coefficients
    h_col_col = 2 * a0 * row_offset * row_offset + 2 * a1 * row_offset + 2 * a3
    h_col_row =
        4 * a0 * col_offset * row_offset +
        2 * a1 * col_offset +
        2 * a2 * row_offset +
        a5
    h_row_row = 2 * a0 * col_offset * col_offset + 2 * a2 * col_offset + 2 * a4
    return h_col_col, h_col_row, h_row_row
end
