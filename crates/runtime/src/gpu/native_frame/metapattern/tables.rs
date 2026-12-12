//! Mesa/AMD addrlib swizzle pattern tables for CMASK and FMASK placement, copied as text from Mesa `src/amd/addrlib/src/gfx10/gfx10SwizzlePattern.h`
//! (Debian package mesa 26.3.2-2, MIT licence, Copyright (C) 2007-2026 Advanced Micro Devices, Inc.). Each cell is the header's own text: `X3` is bit 3 of x, `Z2^X4^Y4` the
//! xor of slice bit 2, x bit 4 and y bit 4, `0` no input; `S` is the sample bit. Only the rows the console's non RB+ library with 16 pipes reads are carried.

/// `GFX10_CMASK_64K_PATIDX` (the table `Gfx10Lib::HwlComputeCmaskAddrFromCoord` reads when `m_settings.supportRbPlus` is false): 4 unaligned entries, then 4 per pipe count.
pub const CMASK_64K_PATIDX: [u8; 32] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 7];

/// `GFX10_CMASK_SW_PATTERN`: 35 patterns of 17 bits (the offset bit i of a CMASK nibble).
pub const CMASK_SW_PATTERN: [[&str; 17]; 35] = [
    ["X3", "Y3", "X4", "Y4", "X5", "Y5", "X6", "Y6", "X7", "Y7", "X8", "Y8", "X9", "0", "0", "0", "0"],
    ["X3", "Y4", "X4", "X5", "Y5", "X6", "Y6", "X7", "Y7", "Z0^X3^Y3", "X8", "Y8", "X9", "0", "0", "0", "0"],
    ["X3", "Y4", "X5", "Y5", "X6", "Y6", "X7", "Y7", "X8", "Z1^X3^Y3", "Z0^X4^Y4", "Y8", "X9", "0", "0", "0", "0"],
    ["X3", "Y4", "Y5", "X6", "Y6", "X7", "Y7", "X8", "Y8", "Z2^X3^Y3", "Z1^X4^Y4", "Z0^X5^Y5", "X9", "0", "0", "0", "0"],
    ["X3", "Y4", "X6", "Y6", "X7", "Y7", "X8", "Y8", "X9", "X3^Y3^Z3", "Z2^X4^Y4", "Z1^Y5^X6", "Z0^X5^Y6", "0", "0", "0", "0"],
    ["X3", "Y4", "Y6", "X7", "Y7", "X8", "Y8", "X9", "Y9", "X3^Y3^Z4", "Z3^X4^Y4", "Z2^Y5^X7", "Z1^X5^Y7", "Z0^X6^Y6", "0", "0", "0"],
    ["X3", "Y4", "X7", "Y7", "X8", "Y8", "X9", "Y9", "X10", "X3^Y3^Z5", "X4^Y4^Z4", "Z3^Y5^X8", "Z2^X5^Y8", "Z1^Y6^X7", "Z0^X6^Y7", "0", "0"],
    ["X3", "Y4", "X7", "Y7", "X8", "Y8", "X9", "Y9", "X10", "X3^Y3^Z4", "Z3^X4^Y4", "Z2^Y5^X8", "Z1^X5^Y8", "Y6^X7", "Z0^X6^Y7", "0", "0"],
    ["X3", "Y3", "Y4", "X5", "Y5", "X6", "Y6", "X7", "Y7", "Z0^X4^Y4", "X8", "Y8", "X9", "0", "0", "0", "0"],
    ["X3", "Y3", "X5", "Y5", "X6", "Y6", "X7", "Y7", "X8", "Y4^X5^Y5", "Z0^X4^Y4", "Y8", "X9", "0", "0", "0", "0"],
    ["X3", "Y3", "Y5", "X6", "Y6", "X7", "Y7", "X8", "Y8", "Y4^X5^Y5", "Z0^X4^Y4", "X5^Y5", "X9", "0", "0", "0", "0"],
    ["X3", "Y3", "X5", "X6", "Y6", "X7", "Y7", "X8", "Y8", "Y4^X6^Y6", "Z1^X4^Y4", "X5^Y5", "X9", "0", "0", "0", "0"],
    ["X3", "Y3", "X5", "X6", "Y6", "X7", "Y7", "X8", "Y8", "Y4^X6^Y6", "Z1^X4^Y4", "Z0^X5^Y5", "X9", "0", "0", "0", "0"],
    ["X3", "Y3", "X6", "Y6", "X7", "Y7", "X8", "Y8", "X9", "Y4^X6^Y6", "Z1^X4^Y4", "Z0^X5^Y5", "X5^Y6", "0", "0", "0", "0"],
    ["X3", "Y3", "Y4", "X5", "X6", "Y6", "X7", "Y7", "X8", "Z1^X4^Y4", "Z0^X5^Y5", "Y8", "X9", "0", "0", "0", "0"],
    ["X3", "Y3", "X6", "Y6", "X7", "Y7", "X8", "Y8", "X9", "Y4^X7^Y7", "Z1^X4^Y4", "Z0^Y5^X6", "X5^Y6", "0", "0", "0", "0"],
    ["X3", "Y3", "X6", "Y6", "X7", "Y7", "X8", "Y8", "X9", "Y4^X7^Y7", "Z2^X4^Y4", "Z1^Y5^X6", "X5^Y6", "0", "0", "0", "0"],
    ["X3", "Y3", "X6", "Y6", "X7", "Y7", "X8", "Y8", "X9", "Y4^X7^Y7", "Z2^X4^Y4", "Z1^Y5^X6", "Z0^X5^Y6", "0", "0", "0", "0"],
    ["X3", "Y3", "Y6", "X7", "Y7", "X8", "Y8", "X9", "Y9", "Y4^X7^Y7", "Z1^X4^Y4", "Z0^Y5^X6", "X5^Y6", "X6^Y6", "0", "0", "0"],
    ["X3", "Y3", "Y6", "X7", "Y7", "X8", "Y8", "X9", "Y9", "Y4^X7^Y7", "Z2^X4^Y4", "Z1^Y5^X6", "Z0^X5^Y6", "X6^Y6", "0", "0", "0"],
    ["X3", "Y3", "Y4", "X6", "Y6", "X7", "Y7", "X8", "Y8", "Z1^X4^Y4", "Z0^Y5^X6", "X5^Y6", "X9", "0", "0", "0", "0"],
    ["X3", "Y3", "Y4", "X6", "Y6", "X7", "Y7", "X8", "Y8", "Z2^X4^Y4", "Z1^Y5^X6", "Z0^X5^Y6", "X9", "0", "0", "0", "0"],
    ["X3", "Y3", "X6", "X7", "Y7", "X8", "Y8", "X9", "Y9", "Y4^X8^Y8", "Z1^X4^Y4", "Z0^Y5^X7", "X5^Y7", "X6^Y6", "0", "0", "0"],
    ["X3", "Y3", "X6", "X7", "Y7", "X8", "Y8", "X9", "Y9", "Y4^X8^Y8", "Z3^X4^Y4", "Z2^Y5^X7", "Z1^X5^Y7", "X6^Y6", "0", "0", "0"],
    ["X3", "Y3", "X6", "X7", "Y7", "X8", "Y8", "X9", "Y9", "Y4^X8^Y8", "Z3^X4^Y4", "Z2^Y5^X7", "Z1^X5^Y7", "Z0^X6^Y6", "0", "0", "0"],
    ["X3", "Y3", "X7", "Y7", "X8", "Y8", "X9", "Y9", "X10", "Y4^X8^Y8", "Z1^X4^Y4", "Z0^Y5^X7", "X5^Y7", "X6^Y6", "X6^Y8", "0", "0"],
    ["X3", "Y3", "X7", "Y7", "X8", "Y8", "X9", "Y9", "X10", "Y4^X8^Y8", "Z3^X4^Y4", "Z2^Y5^X7", "Z1^X5^Y7", "Z0^X6^Y6", "X6^Y8", "0", "0"],
    ["X3", "Y3", "Y4", "X6", "X7", "Y7", "X8", "Y8", "X9", "Z1^X4^Y4", "Z0^Y5^X7", "X5^Y7", "X6^Y6", "0", "0", "0", "0"],
    ["X3", "Y3", "Y4", "X6", "X7", "Y7", "X8", "Y8", "X9", "Z3^X4^Y4", "Z2^Y5^X7", "Z1^X5^Y7", "Z0^X6^Y6", "0", "0", "0", "0"],
    ["X3", "Y3", "X7", "Y7", "X8", "Y8", "X9", "Y9", "X10", "Y4^X9^Y9", "Z1^X4^Y4", "Z0^Y5^X8", "X5^Y8", "Y6^X7", "X6^Y7", "0", "0"],
    ["X3", "Y3", "X7", "Y7", "X8", "Y8", "X9", "Y9", "X10", "Y4^X9^Y9", "X4^Y4^Z4", "Z3^Y5^X8", "Z2^X5^Y8", "Z1^Y6^X7", "X6^Y7", "0", "0"],
    ["X3", "Y3", "X7", "Y7", "X8", "Y8", "X9", "Y9", "X10", "Y4^X9^Y9", "X4^Y4^Z4", "Z3^Y5^X8", "Z2^X5^Y8", "Z1^Y6^X7", "Z0^X6^Y7", "0", "0"],
    ["X3", "Y3", "X6", "X7", "Y7", "X8", "X9", "Y9", "X10", "Y4^X8^Y8", "Z3^X4^Y4", "Z2^Y5^X7", "Z1^X5^Y7", "Z0^X6^Y6", "X3^Y8", "0", "0"],
    ["X3", "Y3", "X7", "Y7", "X8", "Y8", "X9", "Y9", "X10", "Y4^X9^Y9", "Z3^X4^Y4", "Z2^Y5^X8", "Z1^X5^Y8", "Y6^X7", "X6^Y7", "0", "0"],
    ["X3", "Y3", "X7", "Y7", "X8", "Y8", "X9", "Y9", "X10", "Y4^X9^Y9", "Z3^X4^Y4", "Z2^Y5^X8", "Z1^X5^Y8", "Y6^X7", "Z0^X6^Y7", "0", "0"],
];

/// `GFX10_SW_64K_Z_X_1xaa_PATINFO` entries 20..=24 (16 pipes, 1 2 4 8 16 bytes an element): `[maxItemCount, nibble01Idx, nibble2Idx, nibble3Idx, nibble4Idx]`.
pub const Z_X_1XAA_16_PIPES_PATINFO: [[u16; 5]; 5] = [[3, 12, 74, 1, 0], [3, 9, 74, 30, 0], [3, 10, 74, 31, 0], [3, 11, 74, 32, 0], [3, 7, 74, 33, 0]];
/// `GFX10_SW_PATTERN_NIBBLE01` rows [7, 9, 10, 11, 12].
pub const NIBBLE_01: &[(u16, [&str; 8])] = &[
    (7, ["0", "0", "0", "0", "X0", "Y0", "X1", "Y1"]),
    (9, ["0", "X0", "Y0", "X1", "Y1", "X2", "Y2", "X3"]),
    (10, ["0", "0", "X0", "Y0", "X1", "Y1", "X2", "Y2"]),
    (11, ["0", "0", "0", "X0", "Y0", "X1", "Y1", "X2"]),
    (12, ["X0", "Y0", "X1", "Y1", "X2", "Y2", "X3", "Y4"]),
];

/// `GFX10_SW_PATTERN_NIBBLE2` rows [74].
pub const NIBBLE_2: &[(u16, [&str; 4])] = &[
    (74, ["X3^Y3^Z3", "Z2^X4^Y4", "Z1^Y5^X6", "Z0^X5^Y6"]),
];

/// `GFX10_SW_PATTERN_NIBBLE3` rows [1, 30, 31, 32, 33].
pub const NIBBLE_3: &[(u16, [&str; 4])] = &[
    (1, ["Y6", "X6", "Y7", "X7"]),
    (30, ["Y4", "X6", "Y6", "X7"]),
    (31, ["Y3", "X4", "Y6", "X6"]),
    (32, ["Y2", "X3", "Y4", "X6"]),
    (33, ["Y2", "X2", "Y3", "X4"]),
];

/// `GFX10_SW_PATTERN_NIBBLE4` rows [0].
pub const NIBBLE_4: &[(u16, [&str; 4])] = &[
    (0, ["0", "0", "0", "0"]),
];


/// `GFX10_DCC_64K_R_X_PATIDX` (the table `Gfx10Lib::HwlComputeDccAddrFromCoord` reads when `m_settings.supportRbPlus` is false), all 50 entries: 5 per pipe type and alignment
/// (1 2 4 8 16 bytes an element), the 15 unaligned (`ua`) entries first (1, 2 and 4+ pipes), then the pipe aligned (`pa`) ones for 1, 2, 4, 8, 16, 32 and 64 pipes.
pub const DCC_64K_R_X_PATIDX: [u8; 50] = [0, 1, 2, 3, 4, 5, 6, 2, 3, 4, 7, 6, 2, 3, 4, 0, 1, 2, 3, 4, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37];

/// `GFX10_DCC_64K_R_X_SW_PATTERN` rows 2, 3, 4, 6, 7 (the `4+ pipes` unaligned and `1 pipes` entries the console's 16 pipe library can pick) and 23..=27 (`16 pipes ... pa`): the 17 cells of each row,
/// cell for cell as the header writes them (bit 0 is the nibble offset, always `0`: a DCC key is a byte). Rows are `(index, cells)`.
pub const DCC_SW_PATTERN: &[(u16, [&str; 17])] = &[
    (2, ["0", "X3", "Y3", "X4", "Y4", "X5", "Y5", "X6", "Y6", "X7", "Y7", "X8", "Y8", "0", "0", "0", "0"]),
    (3, ["0", "Y2", "X3", "Y3", "X4", "Y4", "X5", "Y5", "X6", "Y6", "X7", "Y7", "X8", "0", "0", "0", "0"]),
    (4, ["0", "X2", "Y2", "X3", "Y3", "X4", "Y4", "X5", "Y5", "X6", "Y6", "X7", "Y7", "0", "0", "0", "0"]),
    (6, ["0", "X3^Y3", "X4", "Y4", "X5", "Y5", "X6", "Y6", "X7", "Y7", "X8", "Y8", "X9", "0", "0", "0", "0"]),
    (7, ["0", "X3^Y3", "X4^Y4", "X5", "Y5", "X6", "Y6", "X7", "Y7", "X8", "Y8", "X9", "Y9", "0", "0", "0", "0"]),
    (23, ["0", "X6", "Y6", "X7", "Y7", "X8", "Y8", "X9", "Y9", "X3^Y3^Z3", "Z2^X4^Y4", "Z1^Y5^X6", "Z0^X5^Y6", "0", "0", "0", "0"]),
    (24, ["0", "Y4", "X6", "Y6", "X7", "Y7", "X8", "Y8", "X9", "X3^Y3^Z3", "Z2^X4^Y4", "Z1^Y5^X6", "Z0^X5^Y6", "0", "0", "0", "0"]),
    (25, ["0", "X3", "Y4", "X6", "Y6", "X7", "Y7", "X8", "Y8", "X3^Y3^Z3", "Z2^X4^Y4", "Z1^Y5^X6", "Z0^X5^Y6", "0", "0", "0", "0"]),
    (26, ["0", "Y2", "X3", "Y4", "X6", "Y6", "X7", "Y7", "X8", "X3^Y3^Z3", "Z2^X4^Y4", "Z1^Y5^X6", "Z0^X5^Y6", "0", "0", "0", "0"]),
    (27, ["0", "X2", "Y2", "X3", "Y4", "X6", "Y6", "X7", "Y7", "X3^Y3^Z3", "Z2^X4^Y4", "Z1^Y5^X6", "Z0^X5^Y6", "0", "0", "0", "0"]),
];
