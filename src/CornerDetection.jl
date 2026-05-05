module CornerDetection

export Corner, HarrisWorkspace, harris_corners, harris_corners!, harris_response_map

include("types.jl")
include("preprocessing.jl")
include("gaussian_filters.jl")
include("gradient_filters.jl")
include("corner_responses.jl")
include("nonmaximum_suppression.jl")
include("corner_selection.jl")
include("subpixel_refinement.jl")
include("scale_stability.jl")
include("api.jl")

end
