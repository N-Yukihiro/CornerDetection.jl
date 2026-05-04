"""
    Corner{T}

Detected corner in Julia image coordinates.

`row` and `col` are 1-based coordinates in the input array. `strength` is the
selected corner response value at that location.

When subpixel refinement is enabled, `row` and `col` may be non-integer
floating-point coordinates.
"""
struct Corner{T <: Real}
    row::T
    col::T
    strength::T
end
