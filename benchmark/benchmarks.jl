using BenchmarkTools

pushfirst!(LOAD_PATH, normpath(joinpath(@__DIR__, "..")))
using CornerDetection

const SUITE = BenchmarkGroup()
SUITE["harris_corners"] = BenchmarkGroup()

function synthetic_block_image(size::Integer = 256)
    image = zeros(Float64, size, size)
    lower = max(1, size ÷ 4)
    upper = min(size, 3 * size ÷ 4)
    image[lower:upper, lower:upper] .= 255.0
    return image
end

const DEFAULT_IMAGE = synthetic_block_image()

harris_corners(DEFAULT_IMAGE)

SUITE["harris_corners"]["default"] = @benchmarkable harris_corners($DEFAULT_IMAGE)
SUITE["harris_corners"]["phase1"] = @benchmarkable harris_corners(
    $DEFAULT_IMAGE;
    gaussian = :none,
    sigma_d = 0.0,
    sigma_i = 1.0,
    threshold = 1.0e-6,
    precision = :none,
    strategy = :sort_all,
)
