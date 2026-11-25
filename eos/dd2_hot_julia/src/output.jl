# Neutral output format. A table NAME consists of
#   NAME.json            header: metadata, scalars (0-based row indices as in the reference .npz), joins, checks,
#                        provenance and, for every column group, its file, column names, row count and sha256;
#   NAME.<group>.txt     whitespace-separated columns, every value printed with %.17e (exact Float64 round trip),
#                        first line '# ' + column names.
# Groups: "table" (nb_fm3, eps_mev, p_mev), "core" (core_* and Y_* columns), "env" (env_* columns).

const OUTPUT_FORMAT = "HotDD2EOS-text-v1"

function _write_columns(path::AbstractString, names::Vector{String}, cols::Vector{Vector{Float64}})
    nrow = length(cols[1])
    all(length(c) == nrow for c in cols) || error("ragged columns for $path")
    io = IOBuffer()
    println(io, "# ", join(names, ' '))
    for i in 1:nrow
        for (j, c) in enumerate(cols)
            j > 1 && print(io, ' ')
            @printf(io, "%.17e", c[i])
        end
        print(io, '\n')
    end
    bytes = take!(io)
    write(path, bytes)
    return bytes2hex(sha256(bytes)), nrow
end

"""
    write_table(dir, name, groups, header)

`groups` is a vector of (group name, column names, columns); `header` a Dict merged into the JSON header."""
function write_table(dir::AbstractString, name::AbstractString, groups, header::AbstractDict)
    files = Dict{String,Any}()
    for (g, names, cols) in groups
        fname = "$(name).$(g).txt"
        h, nrow = _write_columns(joinpath(dir, fname), names, cols)
        files[g] = Dict("file" => fname, "columns" => names, "rows" => nrow, "sha256" => h)
    end
    hdr = Dict{String,Any}(header)
    hdr["name"] = name
    hdr["format"] = OUTPUT_FORMAT
    hdr["files"] = files
    open(joinpath(dir, "$(name).json"), "w") do io
        JSON3.pretty(io, JSON3.write(hdr))
        println(io)
    end
    return joinpath(dir, "$(name).json")
end

"""Read a table written by write_table: (header, Dict(column => Vector{Float64}))."""
function read_table(dir::AbstractString, name::AbstractString)
    hdr = JSON3.read(read(joinpath(dir, "$(name).json"), String))
    cols = Dict{String,Vector{Float64}}()
    for (g, spec) in pairs(hdr.files)
        path = joinpath(dir, String(spec.file))
        bytes = read(path)
        bytes2hex(sha256(bytes)) == String(spec.sha256) || error("sha256 mismatch for $path")
        lines = split(String(bytes), '\n'; keepempty = false)
        names = split(lines[1])[2:end]
        data = [parse.(Float64, split(l)) for l in lines[2:end]]
        for (j, c) in enumerate(names)
            cols[String(c)] = [d[j] for d in data]
        end
    end
    return hdr, cols
end

"""sha256 of every source file of this package (provenance in the headers)."""
function source_hashes()
    src = @__DIR__
    return Dict(f => file_sha256(joinpath(src, f)) for f in sort(readdir(src)) if endswith(f, ".jl"))
end

utc_now() = Dates.format(Dates.now(Dates.UTC), "yyyy-mm-ddTHH:MM:SS") * "Z"
