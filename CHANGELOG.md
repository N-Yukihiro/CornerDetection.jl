# Changelog

## 0.2.0 - 2026-05-05

### Breaking Changes

- `gaussian = :fast` now uses a low-allocation separable FIR approximation instead of the former ImageFiltering IIR path. Exact non-default response values may change.
- `gaussian = :fast_iir` is no longer accepted by package runtime APIs. Use `gaussian = :fast` for the optimised approximation or `gaussian = :precise` for the R-compatible path.
- `HarrisWorkspace` is exported for repeated detections, but its fields are implementation details and are not a compatibility surface.

### Added

- Added `HarrisWorkspace(image_size; nscales = 1)` and `harris_corners!(corners, image, workspace; kwargs...)` as the public low-allocation API.
- Added workspace-backed tests and benchmarks covering default, fast, scale, selection, and refinement paths.

### Changed

- `harris_corners(image; kwargs...)` delegates to the workspace-backed implementation while preserving the allocating convenience API.
- Gaussian filtering, response computation, selection, refinement, and scale-stability internals reuse scratch buffers more aggressively.
- The package runtime no longer depends on ImageFiltering, and the unused ImageCore dependency was removed. Legacy IIR comparison is limited to benchmark code.

### Migration Notes

- Replace `harris_corners(image; gaussian = :fast_iir)` with `harris_corners(image; gaussian = :fast)` for the supported fast mode.
- For repeated calls on same-sized images, construct one `HarrisWorkspace` and reuse a `Vector{Corner{Float64}}` with `harris_corners!`.
- Keep `gaussian = :precise` when R-compatible default numeric behaviour is required.
