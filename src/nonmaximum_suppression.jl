function local_response_maxima(
        response::AbstractMatrix;
        threshold::Real,
        radius::Integer,
    )
    row_count, col_count = size(response)
    radius = max(1, radius)
    if row_count <= 2 * radius + 1 || col_count <= 2 * radius + 1
        return Int[], Int[], Float64[]
    end

    skip_pixel = falses(row_count, col_count)
    @inbounds for index in eachindex(response)
        skip_pixel[index] = response[index] < threshold
    end

    candidate_rows = Int[]
    candidate_cols = Int[]
    candidate_strengths = Float64[]

    @inbounds for row in (radius + 1):(row_count - radius)
        col = radius + 1
        while col <= col_count - radius &&
                (skip_pixel[row, col] || response[row, col - 1] >= response[row, col])
            col += 1
        end

        while col <= col_count - radius
            while col <= col_count - radius &&
                    (skip_pixel[row, col] || response[row, col + 1] >= response[row, col])
                col += 1
            end

            if col <= col_count - radius
                forward_col = col + 2

                while forward_col <= col + radius && response[row, forward_col] < response[row, col]
                    skip_pixel[row, forward_col] = true
                    forward_col += 1
                end

                if forward_col > col + radius
                    backward_col = col - 1
                    while backward_col >= col - radius &&
                            response[row, backward_col] <= response[row, col]
                        backward_col -= 1
                    end

                    if backward_col < col - radius
                        scan_row = row + radius
                        higher_neighbor_found = false

                        while !higher_neighbor_found && scan_row > row
                            scan_col = col + radius
                            while !higher_neighbor_found && scan_col >= col - radius
                                if response[scan_row, scan_col] > response[row, col]
                                    higher_neighbor_found = true
                                else
                                    skip_pixel[scan_row, scan_col] = true
                                end
                                scan_col -= 1
                            end
                            scan_row -= 1
                        end

                        scan_row = row - radius
                        while !higher_neighbor_found && scan_row < row
                            scan_col = col - radius
                            while !higher_neighbor_found && scan_col <= col + radius
                                if response[scan_row, scan_col] >= response[row, col]
                                    higher_neighbor_found = true
                                end
                                scan_col += 1
                            end
                            scan_row += 1
                        end

                        if !higher_neighbor_found
                            push!(candidate_rows, row)
                            push!(candidate_cols, col)
                            push!(candidate_strengths, Float64(response[row, col]))
                        end
                    end
                end

                col = forward_col
            end
        end
    end

    return candidate_rows, candidate_cols, candidate_strengths
end

