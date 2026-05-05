using ColorTypes: Colorant, Gray
import Colors

function _float_image(image::Matrix{Float64})
    return image
end

function _float_image(image::AbstractMatrix{<:Real})
    return Float64.(image)
end

function _float_image(image::AbstractMatrix{<:Colorant})
    return Float64.(Gray.(image)) .* 255
end

function _float_image!(
        output::AbstractMatrix{Float64},
        image::AbstractMatrix{<:Real},
    )
    _require_same_size(output, image)
    @inbounds for index in eachindex(output, image)
        output[index] = Float64(image[index])
    end
    return output
end

function _float_image!(
        output::AbstractMatrix{Float64},
        image::AbstractMatrix{<:Colorant},
    )
    _require_same_size(output, image)
    @inbounds for index in eachindex(output, image)
        output[index] = Float64(Gray(image[index])) * 255
    end
    return output
end

function _workspace_float_image!(
        workspace::HarrisWorkspace,
        image::Matrix{Float64},
    )
    _require_workspace(workspace, size(image), 1)
    return image
end

function _workspace_float_image!(
        workspace::HarrisWorkspace,
        image::AbstractMatrix,
    )
    _require_workspace(workspace, size(image), 1)
    input_image = workspace.input_image[]
    if size(input_image) != size(image)
        input_image = Matrix{Float64}(undef, size(image))
        workspace.input_image[] = input_image
    end
    return _float_image!(input_image, image)
end

function _require_same_size(arrays::AbstractMatrix...)
    isempty(arrays) && return nothing
    expected_size = size(first(arrays))
    for array in arrays
        size(array) == expected_size ||
            throw(ArgumentError("all input arrays must have the same size"))
    end
    return nothing
end

function _require_nonnegative(name::AbstractString, value::Real)
    value >= zero(value) || throw(ArgumentError("$(name) must be nonnegative"))
    return nothing
end

function _normalize_gaussian_method(method::Symbol)
    method in (:fast, :precise, :none) && return method
    throw(ArgumentError("unsupported gaussian method: $(method)"))
end

function _normalize_gradient_method(method::Symbol)
    method == :central && return :central_difference
    method in (:central_difference, :sobel) && return method
    throw(ArgumentError("unsupported gradient method: $(method)"))
end

function _normalize_response_measure(measure::Symbol)
    measure in (:harris, :shi_tomasi, :harmonic_mean) && return measure
    throw(ArgumentError("unsupported response measure: $(measure)"))
end

function _normalize_selection_strategy(strategy::Symbol)
    strategy == :sort_all && return :sorted
    strategy == :n && return :strongest
    strategy == :distributed_n && return :distributed
    strategy in (:all, :sorted, :strongest, :distributed) && return strategy
    throw(ArgumentError("unsupported selection strategy: $(strategy)"))
end

function _normalize_precision_method(method::Symbol)
    method in (:none, :quadratic, :quartic) && return method
    throw(ArgumentError("unsupported precision method: $(method)"))
end
