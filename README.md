# CornerDetection [![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://N-Yukihiro.github.io/CornerDetection.jl/stable/) [![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://N-Yukihiro.github.io/CornerDetection.jl/dev/) [![Build Status](https://github.com/N-Yukihiro/CornerDetection.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/N-Yukihiro/CornerDetection.jl/actions/workflows/CI.yml?query=branch%3Amain) [![Coverage](https://codecov.io/gh/N-Yukihiro/CornerDetection.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/N-Yukihiro/CornerDetection.jl) [![Aqua](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl)

CornerDetection.jl is a Pure Julia port of the R package [`image.CornerDetectionHarris`](https://github.com/bnosac/image), which implements the Harris corner detector described by Sánchez, Monzón, and Salgado (2018).

## Usage

```julia
using CornerDetection

image = zeros(64, 64)
image[17:48, 17:48] .= 255

corners = harris_corners(image)
```

`harris_corners(image)` returns `Vector{Corner{Float64}}`.
Public corner coordinates use Julia array coordinates: `row` and `col` are 1-based, and `strength` is the selected response value.

The default path prioritises compatibility with the effective behaviour of the ported R package: `gaussian = :precise` and `precision = :none`.
Subpixel quadratic and quartic refinement are available explicitly:

```julia
corners = harris_corners(image; precision = :quadratic)
corners = harris_corners(image; precision = :quartic)
```

Use `harris_response_map(image)` to inspect intermediate response maps used by the detector.
It returns independent arrays for debugging and inspection, not the low-allocation execution path.

For repeated detections on images of the same size, reuse a workspace and output vector:

```julia
workspace = HarrisWorkspace(size(image))
output = Corner{Float64}[]

harris_corners!(output, image, workspace)
```

## Main Options

Common keyword arguments include:

- `gaussian`: `:precise`, `:fast`, or `:none`
- `gradient`: `:central` / `:central_difference` or `:sobel`
- `measure`: `:harris`, `:shi_tomasi`, or `:harmonic_mean`
- `strategy`: `:all`, `:sorted` / `:sort_all`, `:strongest` / `:n`, or `:distributed` / `:distributed_n`
- `precision`: `:none`, `:quadratic`, or `:quartic`
- `nscales`: number of scales used for scale stability filtering

When `nscales > 1`, the detector keeps only fine-scale corners that have a matching corner at coarser scales.
For compatibility with the ported R package, the recursive scale check stops and falls back to single-scale detection once either image dimension at the current scale is at most 64 pixels.

For compatibility with the ported R package, `gaussian = :none` disables Gaussian smoothing before gradient computation but still applies `:fast` autocorrelation smoothing when `sigma_i > 0`.
Set `sigma_i = 0` to fully disable Gaussian smoothing.

`gaussian = :fast` is a low-allocation separable FIR approximation.
It is intended for speed and detector-level stability rather than exact numeric equivalence with the R-compatible `:precise` mode.

## Attribution

The `gaussian = :precise` mode is a Pure Julia implementation matched to the effective `STD_GAUSSIAN` behaviour used by `image.CornerDetectionHarris`.
CornerDetection.jl does not call or link to R, Rcpp, or the original C/C++ implementation at runtime.
The package is distributed under the BSD-2-Clause License.
See [`NOTICE`](NOTICE) for attribution details.

## Citing

If you use CornerDetection.jl, please cite the package, the IPOL Harris corner detector paper, and the R package that this is ported from.
See [`CITATION.bib`](CITATION.bib) for BibTeX entries.
