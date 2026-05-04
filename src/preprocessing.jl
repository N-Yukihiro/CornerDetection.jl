using ColorTypes: Colorant, Gray
import Colors

function _float_image(image::AbstractMatrix{<:Real})
    return Float64.(image)
end

function _float_image(image::AbstractMatrix{<:Colorant})
    return Float64.(Gray.(image)) .* 255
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
    method in (:none, :quadratic) && return method
    method == :quartic &&
        throw(ArgumentError("precision = :quartic is not implemented yet"))
    throw(ArgumentError("unsupported precision method: $(method)"))
end
