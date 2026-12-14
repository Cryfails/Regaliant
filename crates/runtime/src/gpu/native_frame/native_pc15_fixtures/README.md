# PC15 saved temporal inputs

`saved_frames.rs` holds small command and memory extracts from frames 0 to 3
of `title-0e11cdec`, `1-1-v1-0e11cdec`, and `4-2-v6-0e11cdec`. The source
directories are in `temp/perf-runs/saves/`. There are no images in these
fixtures. All addresses and register identifiers belong to those captures.

- Flip numbers come from `meta.txt`. In `cmd-N.nftrace`, find the graphics
  record by command-buffer base and submission. `capture_submit_ordinal` is
  the zero-based count of submission-start records in file order. The
  setter dword is zero-based within the indicated command buffer.
- Read the shader setter's pointed register pairs. The stored program
  words are the low program registers, in units of 256 bytes. The TAA
  dispatch begins eight dwords after its setter. The three thread words
  are the captured compute registers 0x207 through 0x209.
- Read the descriptors through each pass's user-data root. Use the blocks
  named by `frame-N.blocks` and `blocks.idx`. Where present, use the
  `cpuv-N.bin` page version for that submission ordinal over the frame
  block. Missing memory is an error. The TAA root's second pointer leads
  to the colour, previous history, motion, particle mask, exposure and
  output-history descriptors at dwords 28, 36, 44, 52, 60 and 64. Its first
  pointer leads to the projection at dword 0, depth at 608 and stencil at
  648. The exposure word comes from the address in the buffer descriptor.
- The scene composite samples the TAA output at dword 48 through its
  root's second pointer. The final display draw samples UI and scene at
  dwords 8 and 16 through its root's first pointer. Its program is
  `0x100888bc00` in all 12 observations.

The fixtures establish bindings and the exchange of history addresses. The
title's existing report records a motion clear. The gameplay reports list
unproven motion dependencies. See the original text under
`temp/perf-runs/m1-out/p0e11m47/`. Valid image contents, ordered native
versions, per-view jitter and completed readbacks still need native
observations.

The settings comparator takes a sink manifest defined independently of the
observations. For every setting, the combined test needs an Original
control and a candidate on the same game inputs. Supply complete bytes
from each run's own completed producers. Include GPU-only protected
consumers and use separate visual and protected observations for mixed
resources. Original uses an empty visual allowance. An override may list
only the visual sinks it affects. The controls in `readbacks.rs` use
unit-test bytes to exercise these comparisons and refusals.
