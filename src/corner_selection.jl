function selected_corners(
        candidate_rows::AbstractVector{<:Integer},
        candidate_cols::AbstractVector{<:Integer},
        candidate_strengths::AbstractVector;
        strategy::Symbol,
        nselect::Integer,
        cells::Integer,
        image_size::Tuple{<:Integer, <:Integer},
    )
    normalized_strategy = _normalize_selection_strategy(strategy)
    nselect >= 0 || throw(ArgumentError("nselect must be nonnegative"))
    cells > 0 || throw(ArgumentError("cells must be positive"))

    if normalized_strategy == :all
        return collect(candidate_rows), collect(candidate_cols), Float64.(candidate_strengths)
    elseif normalized_strategy == :sorted
        return _take_sorted_corners(
            collect(eachindex(candidate_rows)),
            candidate_rows,
            candidate_cols,
            candidate_strengths;
            nselect = typemax(Int),
        )
    elseif normalized_strategy == :strongest
        return _take_sorted_corners(
            collect(eachindex(candidate_rows)),
            candidate_rows,
            candidate_cols,
            candidate_strengths;
            nselect = nselect,
        )
    end

    return _distributed_corners(
        candidate_rows,
        candidate_cols,
        candidate_strengths;
        nselect = nselect,
        cells = cells,
        image_size = image_size,
    )
end

function _distributed_corners(
        candidate_rows::AbstractVector{<:Integer},
        candidate_cols::AbstractVector{<:Integer},
        candidate_strengths::AbstractVector;
        nselect::Integer,
        cells::Integer,
        image_size::Tuple{<:Integer, <:Integer},
    )
    isempty(candidate_rows) && return Int[], Int[], Float64[]

    selected_indices = Int[]
    _distributed_corner_indices!(
        selected_indices,
        Vector{Int}[],
        Int[],
        candidate_rows,
        candidate_cols,
        candidate_strengths,
        nselect,
        cells,
        image_size,
    )

    return _materialize_corners(
        selected_indices,
        candidate_rows,
        candidate_cols,
        candidate_strengths,
    )
end

function selected_corner_indices!(
        selected_indices::Vector{Int},
        distributed_buckets::Vector{Vector{Int}},
        candidate_rows::AbstractVector{<:Integer},
        candidate_cols::AbstractVector{<:Integer},
        candidate_strengths::AbstractVector;
        strategy::Symbol,
        nselect::Integer,
        cells::Integer,
        image_size::Tuple{<:Integer, <:Integer},
    )
    return selected_corner_indices!(
        selected_indices,
        distributed_buckets,
        Int[],
        candidate_rows,
        candidate_cols,
        candidate_strengths,
        strategy,
        nselect,
        cells,
        image_size,
    )
end

function selected_corner_indices!(
        selected_indices::Vector{Int},
        distributed_buckets::Vector{Vector{Int}},
        distributed_bucket_positions::Vector{Int},
        candidate_rows::AbstractVector{<:Integer},
        candidate_cols::AbstractVector{<:Integer},
        candidate_strengths::AbstractVector;
        strategy::Symbol,
        nselect::Integer,
        cells::Integer,
        image_size::Tuple{<:Integer, <:Integer},
    )
    return selected_corner_indices!(
        selected_indices,
        distributed_buckets,
        distributed_bucket_positions,
        candidate_rows,
        candidate_cols,
        candidate_strengths,
        strategy,
        nselect,
        cells,
        image_size,
    )
end

function selected_corner_indices!(
        selected_indices::Vector{Int},
        distributed_buckets::Vector{Vector{Int}},
        candidate_rows::AbstractVector{<:Integer},
        candidate_cols::AbstractVector{<:Integer},
        candidate_strengths::AbstractVector,
        strategy::Symbol,
        nselect::Integer,
        cells::Integer,
        image_size::Tuple{<:Integer, <:Integer},
    )
    return selected_corner_indices!(
        selected_indices,
        distributed_buckets,
        Int[],
        candidate_rows,
        candidate_cols,
        candidate_strengths,
        strategy,
        nselect,
        cells,
        image_size,
    )
end

function selected_corner_indices!(
        selected_indices::Vector{Int},
        distributed_buckets::Vector{Vector{Int}},
        distributed_bucket_positions::Vector{Int},
        candidate_rows::AbstractVector{<:Integer},
        candidate_cols::AbstractVector{<:Integer},
        candidate_strengths::AbstractVector,
        strategy::Symbol,
        nselect::Integer,
        cells::Integer,
        image_size::Tuple{<:Integer, <:Integer},
    )
    normalized_strategy = _normalize_selection_strategy(strategy)
    nselect >= 0 || throw(ArgumentError("nselect must be nonnegative"))
    cells > 0 || throw(ArgumentError("cells must be positive"))
    empty!(selected_indices)

    if normalized_strategy == :all || normalized_strategy == :sorted ||
            normalized_strategy == :strongest
        _append_candidate_indices!(selected_indices, candidate_rows)
        if normalized_strategy == :sorted
            _sort_indices_by_strength_desc!(selected_indices, candidate_strengths)
        elseif normalized_strategy == :strongest
            _sort_indices_by_strength_desc!(selected_indices, candidate_strengths)
            length(selected_indices) > nselect && resize!(selected_indices, nselect)
        end
        return selected_indices
    end

    return _distributed_corner_indices!(
        selected_indices,
        distributed_buckets,
        distributed_bucket_positions,
        candidate_rows,
        candidate_cols,
        candidate_strengths,
        nselect,
        cells,
        image_size,
    )
end

function _distributed_corner_indices!(
        selected_indices::Vector{Int},
        distributed_buckets::Vector{Vector{Int}},
        distributed_bucket_positions::Vector{Int},
        candidate_rows::AbstractVector{<:Integer},
        candidate_cols::AbstractVector{<:Integer},
        candidate_strengths::AbstractVector;
        nselect::Integer,
        cells::Integer,
        image_size::Tuple{<:Integer, <:Integer},
    )
    return _distributed_corner_indices!(
        selected_indices,
        distributed_buckets,
        distributed_bucket_positions,
        candidate_rows,
        candidate_cols,
        candidate_strengths,
        nselect,
        cells,
        image_size,
    )
end

function _distributed_corner_indices!(
        selected_indices::Vector{Int},
        distributed_buckets::Vector{Vector{Int}},
        distributed_bucket_positions::Vector{Int},
        candidate_rows::AbstractVector{<:Integer},
        candidate_cols::AbstractVector{<:Integer},
        candidate_strengths::AbstractVector,
        nselect::Integer,
        cells::Integer,
        image_size::Tuple{<:Integer, <:Integer},
    )
    empty!(selected_indices)
    isempty(candidate_rows) && return selected_indices
    nselect == 0 && return selected_indices

    row_count, col_count = image_size
    cell_cols = min(cells, col_count)
    cell_rows = min(cells, row_count)
    bucket_count = cell_rows * cell_cols
    per_cell_count = max(1, nselect ÷ bucket_count)
    _ensure_bucket_count!(distributed_buckets, bucket_count)
    _ensure_bucket_position_count!(distributed_bucket_positions, bucket_count)

    cell_width = col_count / cell_cols
    cell_height = row_count / cell_rows

    @inbounds for index in eachindex(candidate_rows)
        bucket_col = min(cell_cols, floor(Int, (candidate_cols[index] - 1) / cell_width) + 1)
        bucket_row = min(cell_rows, floor(Int, (candidate_rows[index] - 1) / cell_height) + 1)
        bucket_index = (bucket_row - 1) * cell_cols + bucket_col
        push!(distributed_buckets[bucket_index], index)
    end

    for bucket_index in 1:bucket_count
        bucket = distributed_buckets[bucket_index]
        isempty(bucket) && continue
        _sort_indices_by_strength_desc!(bucket, candidate_strengths)
        taken_count = min(per_cell_count, length(bucket))
        _append_first_indices!(selected_indices, bucket, taken_count)
        distributed_bucket_positions[bucket_index] = taken_count + 1
    end

    target_count = min(nselect, length(candidate_rows))
    _fill_distributed_selection!(
        selected_indices,
        distributed_buckets,
        distributed_bucket_positions,
        candidate_strengths,
        target_count,
    )

    _sort_indices_by_strength_desc!(selected_indices, candidate_strengths)
    length(selected_indices) > target_count && resize!(selected_indices, target_count)
    return selected_indices
end

function _fill_distributed_selection!(
        selected_indices::Vector{Int},
        distributed_buckets::Vector{Vector{Int}},
        distributed_bucket_positions::Vector{Int},
        candidate_strengths::AbstractVector,
        target_count::Integer,
    )
    while length(selected_indices) < target_count
        best_bucket_index = 0
        best_candidate_index = 0
        @inbounds for bucket_index in eachindex(distributed_buckets)
            bucket = distributed_buckets[bucket_index]
            bucket_position = distributed_bucket_positions[bucket_index]
            bucket_position <= length(bucket) || continue
            candidate_index = bucket[bucket_position]
            if best_candidate_index == 0 ||
                    candidate_strengths[candidate_index] > candidate_strengths[best_candidate_index]
                best_bucket_index = bucket_index
                best_candidate_index = candidate_index
            end
        end

        best_candidate_index == 0 && return selected_indices
        push!(selected_indices, best_candidate_index)
        distributed_bucket_positions[best_bucket_index] += 1
    end
    return selected_indices
end

function _ensure_bucket_count!(buckets::Vector{Vector{Int}}, bucket_count::Integer)
    while length(buckets) < bucket_count
        push!(buckets, Int[])
    end
    @inbounds for index in 1:bucket_count
        empty!(buckets[index])
    end
    return buckets
end

function _ensure_bucket_position_count!(bucket_positions::Vector{Int}, bucket_count::Integer)
    length(bucket_positions) < bucket_count && resize!(bucket_positions, bucket_count)
    @inbounds for index in 1:bucket_count
        bucket_positions[index] = 1
    end
    return bucket_positions
end

function _append_candidate_indices!(selected_indices::Vector{Int}, candidates::AbstractVector)
    @inbounds for index in eachindex(candidates)
        push!(selected_indices, Int(index))
    end
    return selected_indices
end

function _append_first_indices!(
        selected_indices::Vector{Int},
        source_indices::Vector{Int},
        count::Integer,
    )
    @inbounds for index in 1:count
        push!(selected_indices, source_indices[index])
    end
    return selected_indices
end

function _sort_indices_by_strength_desc!(indices::Vector{Int}, strengths::AbstractVector)
    length(indices) <= 1 && return indices
    _quicksort_indices_by_strength_desc!(indices, strengths, 1, length(indices))
    return indices
end

function _quicksort_indices_by_strength_desc!(
        indices::Vector{Int},
        strengths::AbstractVector,
        first_index::Int,
        last_index::Int,
    )
    while last_index - first_index > 24
        left = first_index
        right = last_index
        pivot = indices[(first_index + last_index) >>> 1]

        while left <= right
            while left <= last_index && _strength_index_precedes(indices[left], pivot, strengths)
                left += 1
            end
            while right >= first_index && _strength_index_precedes(pivot, indices[right], strengths)
                right -= 1
            end
            if left <= right
                indices[left], indices[right] = indices[right], indices[left]
                left += 1
                right -= 1
            end
        end

        if right - first_index < last_index - left
            first_index < right &&
                _quicksort_indices_by_strength_desc!(indices, strengths, first_index, right)
            first_index = left
        else
            left < last_index &&
                _quicksort_indices_by_strength_desc!(indices, strengths, left, last_index)
            last_index = right
        end
    end

    return _insertion_sort_indices_by_strength_desc!(
        indices,
        strengths,
        first_index,
        last_index,
    )
end

function _insertion_sort_indices_by_strength_desc!(
        indices::Vector{Int},
        strengths::AbstractVector,
        first_index::Int,
        last_index::Int,
    )
    @inbounds for index in (first_index + 1):last_index
        value = indices[index]
        position = index - 1
        while position >= first_index &&
                _strength_index_precedes(value, indices[position], strengths)
            indices[position + 1] = indices[position]
            position -= 1
        end
        indices[position + 1] = value
    end
    return indices
end

function _strength_index_precedes(left_index::Int, right_index::Int, strengths::AbstractVector)
    left_strength = strengths[left_index]
    right_strength = strengths[right_index]
    return left_strength > right_strength ||
           (left_strength == right_strength && left_index < right_index)
end

function _take_sorted_corners(
        indices::Vector{Int},
        candidate_rows::AbstractVector{<:Integer},
        candidate_cols::AbstractVector{<:Integer},
        candidate_strengths::AbstractVector;
        nselect::Integer,
    )
    _sort_indices_by_strength_desc!(indices, candidate_strengths)
    take_count = min(length(indices), nselect)
    return _materialize_corners(
        indices,
        candidate_rows,
        candidate_cols,
        candidate_strengths,
        take_count,
    )
end

function _materialize_corners(
        indices::Vector{Int},
        candidate_rows::AbstractVector{<:Integer},
        candidate_cols::AbstractVector{<:Integer},
        candidate_strengths::AbstractVector,
        take_count::Integer = length(indices),
    )
    selected_rows = Vector{Int}(undef, take_count)
    selected_cols = Vector{Int}(undef, take_count)
    selected_strengths = Vector{Float64}(undef, take_count)

    @inbounds for output_index in 1:take_count
        source_index = indices[output_index]
        selected_rows[output_index] = candidate_rows[source_index]
        selected_cols[output_index] = candidate_cols[source_index]
        selected_strengths[output_index] = Float64(candidate_strengths[source_index])
    end

    return selected_rows, selected_cols, selected_strengths
end
