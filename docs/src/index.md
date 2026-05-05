```@meta
CurrentModule = CornerDetection
```

# CornerDetection

CornerDetection.jl is a Pure Julia port of the R package `image.CornerDetectionHarris`, which implements the Harris corner detector described by Sánchez, Monzón, and Salgado (2018).

## Public API

```@docs
Corner
HarrisWorkspace
harris_corners
harris_corners!
harris_response_map
```

`harris_corners(image)` returns `Vector{Corner{Float64}}`.
Public corner coordinates use Julia array coordinates: `row` and `col` are 1-based, and `strength` is the selected response value.

The default path follows the effective defaults of the R package `image.CornerDetectionHarris`: `gaussian = :precise` and `precision = :none`.
Subpixel quadratic and quartic refinement are available by explicitly passing `precision = :quadratic` or `precision = :quartic`.

Set `nscales > 1` to keep only fine-scale corners that have matching detections at coarser scales.
For compatibility with the ported R package, the recursive scale check stops and falls back to single-scale detection once either image dimension at the current scale is at most 64 pixels.

For compatibility with the ported R package, `gaussian = :none` disables Gaussian smoothing before gradient computation but still applies `:fast`
autocorrelation smoothing when `sigma_i > 0`.
Set `sigma_i = 0` to fully disable Gaussian smoothing.

`harris_response_map(image)` returns the intermediate maps used by the detector, including the final `response` matrix.
It returns independent arrays for inspection and is not the zero-allocation path.

For repeated detections on images of the same size, reuse a workspace and output vector:

```jldoctest workspace
julia> using CornerDetection

julia> image = zeros(16, 16);

julia> image[5:12, 5:12] .= 255;

julia> workspace = HarrisWorkspace(size(image));

julia> output = Corner{Float64}[];

julia> harris_corners!(output, image, workspace) === output
true
```

`gaussian = :fast` uses a low-allocation separable FIR approximation. It is intended for speed and detector-level stability rather than exact numeric equivalence with the R-compatible `:precise` mode.

## Example

```jldoctest
julia> using CornerDetection

julia> image = zeros(16, 16);

julia> image[5:12, 5:12] .= 255;

julia> corners = harris_corners(image);

julia> corners isa Vector{Corner{Float64}}
true
```

## Port And Citation

The port was checked for compatibility against the upstream R package during development.
The `gaussian = :precise` mode is a Pure Julia implementation matched to the effective `STD_GAUSSIAN` behaviour used by `image.CornerDetectionHarris`.
R, Rcpp, and the original C/C++ implementation are not runtime dependencies of this package.
CornerDetection.jl is distributed under the BSD-2-Clause License.

See the package `NOTICE` file for attribution details and `CITATION.bib` for BibTeX entries for CornerDetection.jl, the IPOL Harris corner detector paper, and the R package that this is ported from.

```@index
```
