# Minimal reader of NumPy .npz archives (ZIP, stored or deflated members, zip64 records) with .npy version 1-3
# headers. Used only to read the prescribed crust input (the BPS rows of the present RMF-NL table). Deflate streams
# are decoded with the system zlib shipped with Julia (Zlib_jll); member CRC-32 values are verified.

mutable struct _ZStream
    next_in::Ptr{UInt8}
    avail_in::Cuint
    total_in::Culong
    next_out::Ptr{UInt8}
    avail_out::Cuint
    total_out::Culong
    msg::Ptr{UInt8}
    state::Ptr{Cvoid}
    zalloc::Ptr{Cvoid}
    zfree::Ptr{Cvoid}
    opaque::Ptr{Cvoid}
    data_type::Cint
    adler::Culong
    reserved::Culong
    _ZStream() = new(C_NULL, 0, 0, C_NULL, 0, 0, C_NULL, C_NULL, C_NULL, C_NULL, C_NULL, 0, 0, 0)
end

"""Decode a raw deflate stream (RFC 1951) of known decompressed size."""
function _inflate_raw(src::Vector{UInt8}, usize::Integer)
    out = Vector{UInt8}(undef, usize)
    zs = _ZStream()
    version = ccall((:zlibVersion, Zlib_jll.libz), Cstring, ())
    ret = ccall((:inflateInit2_, Zlib_jll.libz), Cint, (Ref{_ZStream}, Cint, Cstring, Cint), zs, -15, version,
                sizeof(_ZStream))
    ret == 0 || error("inflateInit2 failed ($ret)")
    GC.@preserve src out begin
        zs.next_in = pointer(src)
        zs.avail_in = length(src)
        zs.next_out = pointer(out)
        zs.avail_out = usize
        ret = ccall((:inflate, Zlib_jll.libz), Cint, (Ref{_ZStream}, Cint), zs, 4)   # Z_FINISH
        ccall((:inflateEnd, Zlib_jll.libz), Cint, (Ref{_ZStream},), zs)
    end
    ret == 1 || error("inflate failed ($ret)")                                        # Z_STREAM_END
    zs.total_out == usize || error("inflate: size mismatch")
    return out
end

_crc32(data::Vector{UInt8}) = GC.@preserve data ccall((:crc32, Zlib_jll.libz), Culong, (Culong, Ptr{UInt8}, Cuint),
                                                      0, pointer(data), length(data))

_u16(b, i) = UInt16(b[i]) | UInt16(b[i+1]) << 8
_u32(b, i) = UInt32(_u16(b, i)) | UInt32(_u16(b, i + 2)) << 16
_u64(b, i) = UInt64(_u32(b, i)) | UInt64(_u32(b, i + 4)) << 32

"""Parse one .npy payload into a Julia array (C order honoured: the result has NumPy's shape)."""
function _parse_npy(data::Vector{UInt8})
    data[1:6] == UInt8[0x93, 'N', 'U', 'M', 'P', 'Y'] || error("not an .npy payload")
    major = data[7]
    hlen, start = major == 1 ? (Int(_u16(data, 9)), 11) : (Int(_u32(data, 9)), 13)
    header = String(data[start:start+hlen-1])
    descr = match(r"'descr':\s*'([^']*)'", header).captures[1]
    fortran = occursin(r"'fortran_order':\s*True", header)
    shp = match(r"'shape':\s*\(([^)]*)\)", header).captures[1]
    shape = Tuple(parse(Int, s) for s in split(shp, ',') if !isempty(strip(s)))
    payload = data[start+hlen:end]
    T = descr == "<f8" ? Float64 : descr == "<i8" ? Int64 : descr == "|b1" ? Bool :
        startswith(descr, "<U") ? Char : error("unsupported dtype $descr")
    if T === Char
        width = parse(Int, descr[3:end])
        count = isempty(shape) ? 1 : prod(shape)
        words = reinterpret(UInt32, payload[1:4*width*count])
        strs = [rstrip(String(Char.(words[(i-1)*width+1:i*width])), '\0') for i in 1:count]
        return isempty(shape) ? strs[1] : reshape(strs, reverse(shape)...)
    end
    vals = copy(reinterpret(T, payload[1:sizeof(T)*(isempty(shape) ? 1 : prod(shape))]))
    isempty(shape) && return fill(vals[1])
    length(shape) == 1 && return vals
    fortran && return reshape(vals, shape...)
    return permutedims(reshape(vals, reverse(shape)...), length(shape):-1:1)
end

"""
    read_npz(path) -> Dict{String,Any}

All arrays of a .npz archive (stored or deflate members), CRC-checked."""
function read_npz(path::AbstractString)
    b = read(path)
    eocd = findlast(i -> b[i] == 0x50 && b[i+1] == 0x4b && b[i+2] == 0x05 && b[i+3] == 0x06, 1:length(b)-21)
    eocd === nothing && error("no end-of-central-directory record in $path")
    nentries, cdsize, cdoff = Int(_u16(b, eocd + 10)), Int(_u32(b, eocd + 12)), Int(_u32(b, eocd + 16))
    if nentries == 0xffff || cdoff == 0xffffffff || cdsize == 0xffffffff        # zip64
        loc = eocd - 20
        _u32(b, loc) == 0x07064b50 || error("zip64 locator missing")
        z64 = Int(_u64(b, loc + 8)) + 1
        _u32(b, z64) == 0x06064b50 || error("zip64 end record missing")
        nentries, cdsize, cdoff = Int(_u64(b, z64 + 32)), Int(_u64(b, z64 + 40)), Int(_u64(b, z64 + 48))
    end
    out = Dict{String,Any}()
    p = cdoff + 1
    for _ in 1:nentries
        _u32(b, p) == 0x02014b50 || error("bad central directory entry")
        method = Int(_u16(b, p + 10))
        crc = _u32(b, p + 16)
        csize, usize = Int(_u32(b, p + 20)), Int(_u32(b, p + 24))
        nlen, xlen, clen = Int(_u16(b, p + 28)), Int(_u16(b, p + 30)), Int(_u16(b, p + 32))
        loff = Int(_u32(b, p + 42))
        name = String(b[p+46:p+45+nlen])
        x = p + 46 + nlen
        xend = x + xlen
        while x < xend                                     # zip64 extended information
            id, sz = _u16(b, x), Int(_u16(b, x + 2))
            if id == 0x0001
                q = x + 4
                if usize == 0xffffffff
                    usize = Int(_u64(b, q)); q += 8
                end
                if csize == 0xffffffff
                    csize = Int(_u64(b, q)); q += 8
                end
                if loff == 0xffffffff
                    loff = Int(_u64(b, q)); q += 8
                end
            end
            x += 4 + sz
        end
        h = loff + 1
        _u32(b, h) == 0x04034b50 || error("bad local header for $name")
        dstart = h + 30 + Int(_u16(b, h + 26)) + Int(_u16(b, h + 28))
        raw = b[dstart:dstart+csize-1]
        data = method == 0 ? raw : method == 8 ? _inflate_raw(raw, usize) : error("zip method $method unsupported")
        _crc32(data) == crc || error("CRC mismatch for $name")
        out[replace(name, r"\.npy$" => "")] = _parse_npy(data)
        p = x + clen
    end
    return out
end
