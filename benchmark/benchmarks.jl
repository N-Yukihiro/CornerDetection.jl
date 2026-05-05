using BenchmarkTools
using ImageFiltering: Kernel, KernelFactors, Pad, imfilter

pushfirst!(LOAD_PATH, normpath(joinpath(@__DIR__, "..")))
using CornerDetection

const SUITE = BenchmarkGroup()
SUITE["harris_corners"] = BenchmarkGroup()
SUITE["harris_corners!"] = BenchmarkGroup()
SUITE["components"] = BenchmarkGroup()

function synthetic_block_image(size::Integer = 256)
    image = zeros(Float64, size, size)
    lower = max(1, size ÷ 4)
    upper = min(size, 3 * size ÷ 4)
    image[lower:upper, lower:upper] .= 255.0
    return image
end

function synthetic_checkerboard_image(size::Integer = 256, tile::Integer = 8)
    image = Matrix{Float64}(undef, size, size)
    @inbounds for row in 1:size, col in 1:size
        image[row, col] =
            isodd((row - 1) ÷ tile + (col - 1) ÷ tile) ? 255.0 : 0.0
    end
    return image
end

function run_harris(image, kwargs)
    return harris_corners(image; kwargs...)
end

function run_harris_workspace!(output, image, workspace, kwargs)
    return harris_corners!(output, image, workspace; kwargs...)
end

function fast_iir_reference(image, sigma)
    kernel = minimum(size(image)) <= 3 ?
        Kernel.gaussian(sigma) :
        KernelFactors.IIRGaussian((sigma, sigma))
    return imfilter(image, kernel, Pad(:replicate))
end

const IMAGE_SIZES = (128, 256, 512)
const BLOCK_IMAGES = Dict(size => synthetic_block_image(size) for size in IMAGE_SIZES)
const CHECKERBOARD_IMAGES = Dict(size => synthetic_checkerboard_image(size) for size in IMAGE_SIZES)
const MODE_CASES = (
    "default" => (;),
    "fast" => (; gaussian = :fast),
    "none" => (; gaussian = :none, sigma_d = 0.0, sigma_i = 0.0, threshold = 1.0e-6),
    "sobel" => (; gradient = :sobel),
    "shi_tomasi" => (; measure = :shi_tomasi, threshold = 1.0e-6),
    "harmonic_mean" => (; measure = :harmonic_mean, threshold = 1.0e-6),
    "sort_all" => (; strategy = :sort_all, threshold = 1.0e-6),
    "strongest_n" => (; strategy = :n, nselect = 200, threshold = 1.0e-6),
    "distributed" => (;
        strategy = :distributed_n,
        nselect = 200,
        cells = 8,
        threshold = 1.0e-6,
    ),
    "quadratic" => (; precision = :quadratic, threshold = 1.0e-6),
    "quartic" => (; precision = :quartic, threshold = 1.0e-6),
    "nscales2" => (; nscales = 2, threshold = 1.0e-6),
    "phase1" => (;
        gaussian = :none,
        sigma_d = 0.0,
        sigma_i = 1.0,
        threshold = 1.0e-6,
        precision = :none,
        strategy = :sort_all,
    ),
)

for image_size in IMAGE_SIZES
    for (image_name, image) in (
            "block" => BLOCK_IMAGES[image_size],
            "checkerboard" => CHECKERBOARD_IMAGES[image_size],
        )
        workspace = HarrisWorkspace(size(image); nscales = 3)
        output = Corner{Float64}[]
        for (mode_name, kwargs) in MODE_CASES
            run_harris(image, kwargs)
            run_harris_workspace!(output, image, workspace, kwargs)
            benchmark_name = "$(image_name)_$(mode_name)_$(image_size)"
            SUITE["harris_corners"][benchmark_name] =
                @benchmarkable run_harris($image, $kwargs)
            SUITE["harris_corners!"][benchmark_name] =
                @benchmarkable run_harris_workspace!($output, $image, $workspace, $kwargs)
        end
    end
end

const COMPONENT_IMAGE = BLOCK_IMAGES[256]
const COMPONENT_PARAMETERS = CornerDetection._HarrisParameters(;
    k = 0.06,
    sigma_d = 1.0,
    sigma_i = 2.5,
    threshold = 130.0,
    gaussian = :precise,
    gradient = :central,
    strategy = :all,
    nselect = 1,
    measure = :harris,
    nscales = 1,
    precision = :none,
    cells = 10,
)
const COMPONENT_SCRATCH = CornerDetection._HarrisScratch(size(COMPONENT_IMAGE))
CornerDetection._compute_harris_response!(
    COMPONENT_SCRATCH,
    COMPONENT_IMAGE,
    COMPONENT_PARAMETERS,
)
const COMPONENT_RESPONSE = copy(COMPONENT_SCRATCH.row_autocorrelation)
const COMPONENT_RADIUS = max(1, floor(Int, 2 * COMPONENT_PARAMETERS.sigma_i + 0.5))

SUITE["components"]["response_default_256"] = @benchmarkable CornerDetection._compute_harris_response!(
    $COMPONENT_SCRATCH,
    $COMPONENT_IMAGE,
    $COMPONENT_PARAMETERS,
)
SUITE["components"]["local_maxima_256"] = @benchmarkable CornerDetection.local_response_maxima(
    $COMPONENT_RESPONSE;
    threshold = $(COMPONENT_PARAMETERS.threshold),
    radius = $COMPONENT_RADIUS,
)
SUITE["components"]["gaussian_fast_256"] = @benchmarkable CornerDetection.gaussian_filter(
    $COMPONENT_IMAGE,
    1.0,
    :fast,
)
SUITE["components"]["gaussian_fast_iir_reference_256"] = @benchmarkable fast_iir_reference(
    $COMPONENT_IMAGE,
    1.0,
)
