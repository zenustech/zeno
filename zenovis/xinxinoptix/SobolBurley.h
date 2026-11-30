#pragma once

// Burley, Practical Hash-based Owen Scrambling, JCGT 9(4), 2020, Listing 3.
// https://jcgt.org/published/0009/04/01/
// Four Sobol dimensions are reused with independent shuffles for padding.
// Direction numbers match the paper's supplemental reference implementation.
namespace zeno_path_sampling {
static __device__ __constant__ const unsigned burleyDirections[2][32] = {
    {
        0x80000000u, 0xc0000000u, 0x60000000u, 0x90000000u, 0xe8000000u, 0x5c000000u, 0x8e000000u, 0xc5000000u,
        0x68800000u, 0x9cc00000u, 0xee600000u, 0x55900000u, 0x80680000u, 0xc09c0000u, 0x60ee0000u, 0x90550000u,
        0xe8808000u, 0x5cc0c000u, 0x8e606000u, 0xc5909000u, 0x6868e800u, 0x9c9c5c00u, 0xeeee8e00u, 0x5555c500u,
        0x8000e880u, 0xc0005cc0u, 0x60008e60u, 0x9000c590u, 0xe8006868u, 0x5c009c9cu, 0x8e00eeeeu, 0xc5005555u,
    },
    {
        0x80000000u, 0xc0000000u, 0x20000000u, 0x50000000u, 0xf8000000u, 0x74000000u, 0xa2000000u, 0x93000000u,
        0xd8800000u, 0x25400000u, 0x59e00000u, 0xe6d00000u, 0x78080000u, 0xb40c0000u, 0x82020000u, 0xc3050000u,
        0x208f8000u, 0x51474000u, 0xfbea2000u, 0x75d93000u, 0xa0858800u, 0x914e5400u, 0xdbe79e00u, 0x25db6d00u,
        0x58800080u, 0xe54000c0u, 0x79e00020u, 0xb6d00050u, 0x800800f8u, 0xc00c0074u, 0x200200a2u, 0x50050093u,
    },
};

__forceinline__ __device__ unsigned burleyScramble(unsigned value, unsigned seed)
{
    value = __brev(value);
    value += seed;
    value ^= value * 0x6c50b47cu;
    value ^= value * 0xb82f1e52u;
    value ^= value * 0xc7afe638u;
    value ^= value * 0x8d22f6e6u;
    return __brev(value);
}

__forceinline__ __device__ unsigned sobolBurleyBits(unsigned index, unsigned seed, unsigned dimension)
{
    unsigned shuffled = burleyScramble(index, seed);
    unsigned value = 0;
    if (dimension < 2) {
        value = __brev(shuffled);
        if (dimension == 1) {
            // The second Sobol matrix is an upper triangular Pascal matrix.
            // This bit transform is identical to XORing its direction numbers.
            value ^= value << 16;
            value ^= (value & 0x00ff00ffu) << 8;
            value ^= (value & 0x0f0f0f0fu) << 4;
            value ^= (value & 0x33333333u) << 2;
            value ^= (value & 0x55555555u) << 1;
        }
    } else {
        while (shuffled) {
            const unsigned bit = unsigned(__ffs(shuffled) - 1);
            value ^= burleyDirections[dimension - 2][bit];
            shuffled &= shuffled - 1u;
        }
    }
    const unsigned scramble = seed ^ (dimension + (seed << 6) + (seed >> 2));
    return burleyScramble(value, scramble);
}
} // namespace zeno_path_sampling
