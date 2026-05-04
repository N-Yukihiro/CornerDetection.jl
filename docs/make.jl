using CornerDetection
using Documenter

DocMeta.setdocmeta!(CornerDetection, :DocTestSetup, :(using CornerDetection); recursive=true)

makedocs(;
    modules=[CornerDetection],
    authors="NAKAJIMA, Yukihiro <yukihiro.618.soa@gmail.com> and contributors",
    sitename="CornerDetection.jl",
    format=Documenter.HTML(;
        canonical="https://N-Yukihiro.github.io/CornerDetection.jl",
        edit_link="main",
        assets=String[],
    ),
    pages=[
        "Home" => "index.md",
    ],
)

deploydocs(;
    repo="github.com/N-Yukihiro/CornerDetection.jl",
    devbranch="main",
)
