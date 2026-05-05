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

    row_count, col_count = image_size
    cell_cols = min(cells, col_count)
    cell_rows = min(cells, row_count)
    bucket_count = cell_rows * cell_cols
    per_cell_count = max(1, nselect ÷ bucket_count)

    cell_width = col_count / cell_cols
    cell_height = row_count / cell_rows
    buckets = [Int[] for _ in 1:bucket_count]

    @inbounds for index in eachindex(candidate_rows)
        bucket_col = min(cell_cols, floor(Int, (candidate_cols[index] - 1) / cell_width) + 1)
        bucket_row = min(cell_rows, floor(Int, (candidate_rows[index] - 1) / cell_height) + 1)
        bucket_index = (bucket_row - 1) * cell_cols + bucket_col
        push!(buckets[bucket_index], index)
    end

    selected_indices = Int[]
    for bucket in buckets
        isempty(bucket) && continue
        sort!(bucket; by = index -> -candidate_strengths[index])
        append!(selected_indices, @view bucket[1:min(per_cell_count, length(bucket))])
    end

    return _take_sorted_corners(
        selected_indices,
        candidate_rows,
        candidate_cols,
        candidate_strengths;
        nselect = nselect,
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
    normalized_strategy = _normalize_selection_strategy(strategy)
    nselect >= 0 || throw(ArgumentError("nselect must be nonnegative"))
    cells > 0 || throw(ArgumentError("cells must be positive"))
    empty!(selected_indices)

    if normalized_strategy == :all || normalized_strategy == :sorted ||
            normalized_strategy == :strongest
        append!(selected_indices, eachindex(candidate_rows))
        if normalized_strategy == :sorted
            sort!(selected_indices; by = index -> -candidate_strengths[index])
        elseif normalized_strategy == :strongest
            sort!(selected_indices; by = index -> -candidate_strengths[index])
            length(selected_indices) > nselect && resize!(selected_indices, nselect)
        end
        return selected_indices
    end

    return _distributed_corner_indices!(
        selected_indices,
        distributed_buckets,
        candidate_rows,
        candidate_cols,
        candidate_strengths;
        nselect = nselect,
        cells = cells,
        image_size = image_size,
    )
end

function _distributed_corner_indices!(
        selected_indices::Vector{Int},
        distributed_buckets::Vector{Vector{Int}},
        candidate_rows::AbstractVector{<:Integer},
        candidate_cols::AbstractVector{<:Integer},
        candidate_strengths::AbstractVector;
        nselect::Integer,
        cells::Integer,
        image_size::Tuple{<:Integer, <:Integer},
    )
    isempty(candidate_rows) && return selected_indices

    row_count, col_count = image_size
    cell_cols = min(cells, col_count)
    cell_rows = min(cells, row_count)
    bucket_count = cell_rows * cell_cols
    per_cell_count = max(1, nselect ÷ bucket_count)
    _ensure_bucket_count!(distributed_buckets, bucket_count)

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
        sort!(bucket; by = index -> -candidate_strengths[index])
        append!(selected_indices, @view bucket[1:min(per_cell_count, length(bucket))])
    end

    sort!(selected_indices; by = index -> -candidate_strengths[index])
    length(selected_indices) > nselect && resize!(selected_indices, nselect)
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

function _take_sorted_corners(
        indices::Vector{Int},
        candidate_rows::AbstractVector{<:Integer},
        candidate_cols::AbstractVector{<:Integer},
        candidate_strengths::AbstractVector;
        nselect::Integer,
    )
    sort!(indices; by = index -> -candidate_strengths[index])
    take_count = min(length(indices), nselect)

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
