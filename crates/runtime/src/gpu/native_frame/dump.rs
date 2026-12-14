//! `--dump-image` of `dsport --native-replay`: a replay-only image dump (test and research tool, never in the live path).
//!
//! At the end of each replayed frame, after the frame's work is complete on the GPU (its final submit and fence), each
//! named image the engine built for a guest base is copied with `vkCmdCopyImageToBuffer` (after the recorder's image
//! barrier, outside any rendering instance) into a host-visible buffer and written as `<out>/dump-<what>-f<N>.png`, with
//! `<out>/dump-<what>-f<N>.txt` beside it. `<what>` is `display` or the guest base in lower-case hex, then `_l<level>` and
//! `_a<layer>` when they are not 0.
//!
//! A strict replay with one `--frame` can also set `RPERF_REPLAY_DUMP_FP16=hexbase[:level][@layer]`
//! to an exact, once-requested `--dump-image` subresource. It writes the same copy to `<stem>.rgba16f.raw`
//! (up to 16 MiB, fails if that file already exists). Use the dimensions in the adjacent text file.
//! The bytes are little-endian binary16 in R, G, B, A order, eight bytes per pixel, tightly packed in rows.
//! In Python, `struct.iter_unpack("<eeee", raw)` yields one four-channel pixel at a time.
//!
//! The pixel rules (Vulkan spec, "Numeric representation and computation", "Floating-point format conversion" and
//! "Packed formats"):
//! * 8-bit UNORM and SRGB colour formats are written as stored (an sRGB-coded value is not decoded); a one-channel format
//!   draws grey, a two-channel format draws (r, g, 0). The picture is opaque: the stored alpha of a four-channel format is
//!   not drawn; its minimum and maximum are in the .txt.
//! * 16-bit float, 11-11-10 float and 10-10-10-2 formats are clamped to [0,1] and rounded to 8 bits (UNORM conversion:
//!   `round(f * 255)`). A NaN draws 0 and is counted in the .txt.
//! * Depth formats draw grey scaled by the image's own minimum and maximum of that level's depth plane (an image whose
//!   depth is one value draws 0); the stencil plane is not dumped. The .txt says so and names both numbers.
//! * Any other format writes no PNG and names `dump_format_unsupported:<format>`.
//!
//! An image the engine never built for the base names `dump_image_not_built`; a level or layer the image does not have
//! names `dump_subresource_not_built`. A volume's slice 0 is what is copied.

use super::file_host::Display;
use super::issue::barrier::VkRecorder;
use super::issue::seam::{DumpFacts, ImageStore, Unrun};
use ash::vk;
use std::ffi::OsStr;
use std::io::Write as _;
use std::path::{Path, PathBuf};

/// One `--dump-image` argument.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DumpWhat {
    /// The image the frame presents at its flip: the image built at the save's display address, level 0, layer 0.
    Display,
    /// The image built for the guest base.
    Image { base: u64, level: u32, layer: u32 },
}

pub const USAGE_DUMP: &str = "--dump-image <display | hexbase[:level][@layer]> (repeatable)";

impl DumpWhat {
    /// `display`, or a guest base in hex (with or without `0x`), optionally `:<level>` (default 0) and `@<layer>` (default 0).
    pub fn parse(s: &str) -> Result<DumpWhat, String> {
        if s == "display" {
            return Ok(DumpWhat::Display);
        }
        let bad = || format!("--dump-image {s}: not display or hexbase[:level][@layer]");
        let (rest, layer) = match s.split_once('@') {
            Some((r, l)) => (r, l.parse::<u32>().map_err(|_| bad())?),
            None => (s, 0),
        };
        let (base, level) = match rest.split_once(':') {
            Some((b, l)) => (b, l.parse::<u32>().map_err(|_| bad())?),
            None => (rest, 0),
        };
        let hex = base.strip_prefix("0x").or_else(|| base.strip_prefix("0X")).unwrap_or(base);
        let base = u64::from_str_radix(hex, 16).map_err(|_| bad())?;
        Ok(DumpWhat::Image { base, level, layer })
    }

    /// The `<what>` of the file names.
    pub fn tag(&self) -> String {
        match *self {
            DumpWhat::Display => "display".to_string(),
            DumpWhat::Image { base, level, layer } => {
                let mut t = format!("{base:x}");
                if level != 0 {
                    t.push_str(&format!("_l{level}"));
                }
                if layer != 0 {
                    t.push_str(&format!("_a{layer}"));
                }
                t
            }
        }
    }
}

/// What the replay dumps and where.
#[derive(Debug, Clone)]
pub struct DumpPlan {
    pub out: PathBuf,
    pub what: Vec<DumpWhat>,
    /// A single-frame ledger query can omit the post-frame origin graph and its reports.
    pub no_all_reasons: bool,
    /// One explicit subresource whose existing dump readback also goes to a raw file.
    pub raw_fp16: Option<DumpWhat>,
}

pub(super) fn raw_fp16_selection(value: &OsStr, frame: Option<usize>, what: &[DumpWhat]) -> Result<DumpWhat, String> {
    let value = value.to_str().ok_or("RPERF_REPLAY_DUMP_FP16 requires an ASCII image selector")?;
    let selected = DumpWhat::parse(value).map_err(|e| format!("RPERF_REPLAY_DUMP_FP16: {e}"))?;
    if frame.is_none() || selected == DumpWhat::Display || what.iter().filter(|&&item| item == selected).take(2).count() != 1 {
        return Err("RPERF_REPLAY_DUMP_FP16 requires one --frame and exactly one matching --dump-image hexbase[:level][@layer]".into());
    }
    Ok(selected)
}

const RAW_FP16_LIMIT: u64 = 16 * 1024 * 1024;

fn raw_fp16_bytes(format: vk::Format, volume_depth: u32, width: u32, height: u32) -> Result<u64, &'static str> {
    if format != vk::Format::R16G16B16A16_SFLOAT || volume_depth != 0 {
        return Err("raw FP16 dump requires a 2D RGBA16F image");
    }
    let pixels = u64::from(width) * u64::from(height);
    if pixels == 0 || pixels > RAW_FP16_LIMIT / 8 {
        return Err("raw FP16 dump requires a nonempty subresource at most 16 MiB");
    }
    Ok(pixels * 8)
}

fn write_raw_fp16(path: &Path, raw: &[u8]) -> Result<(), String> {
    let fail = |e| format!("raw FP16 dump {}: {e}", path.display());
    let mut file = std::fs::File::create_new(path).map_err(fail)?;
    if let Err(e) = file.write_all(raw) {
        drop(file);
        let _ = std::fs::remove_file(path);
        return Err(fail(e));
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Unorm8 { channels: u32 },
    Half { channels: u32 },
    Ufloat11_11_10,
    A2B10G10R10,
    A2R10G10B10,
    DepthU16,
    DepthF32,
}

/// The copy's texel size and how the bytes convert, for the formats this tool draws.
fn kind_of(format: vk::Format) -> Option<(u32, Kind)> {
    use vk::Format as F;
    Some(match format {
        F::R8_UNORM => (1, Kind::Unorm8 { channels: 1 }),
        F::R8G8_UNORM => (2, Kind::Unorm8 { channels: 2 }),
        F::R8G8B8A8_UNORM | F::R8G8B8A8_SRGB | F::B8G8R8A8_UNORM | F::B8G8R8A8_SRGB => (4, Kind::Unorm8 { channels: 4 }),
        F::R16_SFLOAT => (2, Kind::Half { channels: 1 }),
        F::R16G16_SFLOAT => (4, Kind::Half { channels: 2 }),
        F::R16G16B16A16_SFLOAT => (8, Kind::Half { channels: 4 }),
        F::B10G11R11_UFLOAT_PACK32 => (4, Kind::Ufloat11_11_10),
        F::A2B10G10R10_UNORM_PACK32 => (4, Kind::A2B10G10R10),
        F::A2R10G10B10_UNORM_PACK32 => (4, Kind::A2R10G10B10),
        F::D16_UNORM => (2, Kind::DepthU16),
        // The depth plane of a depth and stencil image copies as D32_SFLOAT.
        F::D32_SFLOAT | F::D32_SFLOAT_S8_UINT => (4, Kind::DepthF32),
        _ => return None,
    })
}

/// A picture (opaque RGBA8) and the line of the .txt that says how it was made.
pub struct Converted {
    pub rgba: Vec<u8>,
    pub note: String,
}

/// Vulkan spec, 16-bit floating-point numbers: 1 sign bit, 5 exponent bits (bias 15), 10 mantissa bits.
pub(super) fn half(b: u16) -> f32 {
    let (s, e, m) = ((b >> 15) & 1, ((b >> 10) & 31) as i32, (b & 1023) as f32);
    let v = match e {
        0 => m * 2f32.powi(-24),
        31 => {
            if m == 0.0 {
                f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    };
    if s == 1 { -v } else { v }
}

/// Vulkan spec, unsigned 11-bit (6 mantissa bits) and 10-bit (5 mantissa bits) floating-point numbers: 5 exponent bits.
pub(super) fn ufloat(bits: u32, mant_bits: u32) -> f32 {
    let (e, m) = (((bits >> mant_bits) & 31) as i32, (bits & ((1 << mant_bits) - 1)) as f32);
    let scale = (1u32 << mant_bits) as f32;
    match e {
        0 => m / scale * 2f32.powi(-14),
        31 => {
            if m == 0.0 {
                f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => (1.0 + m / scale) * 2f32.powi(e - 15),
    }
}

/// UNORM conversion to 8 bits of a value clamped to [0,1]; a NaN counts and draws 0.
fn to8(x: f32, nans: &mut u64) -> u8 {
    if x.is_nan() {
        *nans += 1;
        return 0;
    }
    (x.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

/// Converts the copied bytes of `format` (`w` x `h` texels, row after row) to a picture; `Err` is the refusal name.
pub fn convert(format: vk::Format, raw: &[u8], w: u32, h: u32) -> Result<Converted, String> {
    let (size, kind) = kind_of(format).ok_or_else(|| format!("dump_format_unsupported:{format:?}"))?;
    let n = w as usize * h as usize;
    if raw.len() != n * size as usize {
        return Err(format!("dump_copy_size:{} bytes for {n} texels of {format:?}", raw.len()));
    }
    let mut rgba = Vec::with_capacity(n * 4);
    let mut nans = 0u64;
    let (mut amin, mut amax) = (255u8, 0u8);
    let note;
    match kind {
        Kind::DepthU16 | Kind::DepthF32 => {
            let depth: Vec<f32> = match kind {
                Kind::DepthU16 => raw.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]]) as f32 / 65535.0).collect(),
                _ => raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(),
            };
            let finite = depth.iter().copied().filter(|d| d.is_finite());
            let (lo, hi) = finite.fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), d| (lo.min(d), hi.max(d)));
            let mut odd = 0u64;
            for d in &depth {
                let g = if !d.is_finite() {
                    odd += 1;
                    0
                } else if hi > lo {
                    ((d - lo) / (hi - lo) * 255.0 + 0.5) as u8
                } else {
                    0
                };
                rgba.extend_from_slice(&[g, g, g, 255]);
            }
            note = format!("depth plane drawn grey scaled by this level's own min={lo} and max={hi} (black = min, white = max; one value draws 0); non-finite texels {odd} (draw 0); stencil plane not dumped");
        }
        Kind::Unorm8 { channels } => {
            let bgra = matches!(format, vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB);
            for t in raw.chunks_exact(size as usize) {
                let px = match channels {
                    1 => [t[0], t[0], t[0], 255],
                    2 => [t[0], t[1], 0, 255],
                    _ if bgra => [t[2], t[1], t[0], 255],
                    _ => [t[0], t[1], t[2], 255],
                };
                if channels == 4 {
                    amin = amin.min(t[3]);
                    amax = amax.max(t[3]);
                }
                rgba.extend_from_slice(&px);
            }
            note = format!("8-bit values as stored (sRGB-coded values not decoded); {}{}", chan_text(channels), alpha_text(channels, amin, amax));
        }
        Kind::Half { channels } => {
            for t in raw.chunks_exact(size as usize) {
                let c: Vec<f32> = t.chunks_exact(2).map(|b| half(u16::from_le_bytes([b[0], b[1]]))).collect();
                let px = match channels {
                    1 => {
                        let g = to8(c[0], &mut nans);
                        vec![g, g, g]
                    }
                    2 => vec![to8(c[0], &mut nans), to8(c[1], &mut nans), 0],
                    _ => vec![to8(c[0], &mut nans), to8(c[1], &mut nans), to8(c[2], &mut nans)],
                };
                if channels == 4 {
                    let a = to8(c[3], &mut nans);
                    amin = amin.min(a);
                    amax = amax.max(a);
                }
                rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
            }
            note = format!("16-bit float clamped to [0,1], rounded to 8 bits; {}{}; NaN texel components {nans} (draw 0)", chan_text(channels), alpha_text(channels, amin, amax));
        }
        Kind::Ufloat11_11_10 => {
            for t in raw.chunks_exact(4) {
                let v = u32::from_le_bytes([t[0], t[1], t[2], t[3]]);
                // Bits 10-0 R (11-bit float), 21-11 G (11-bit float), 31-22 B (10-bit float).
                let (r, g, b) = (ufloat(v & 0x7ff, 6), ufloat((v >> 11) & 0x7ff, 6), ufloat(v >> 22, 5));
                rgba.extend_from_slice(&[to8(r, &mut nans), to8(g, &mut nans), to8(b, &mut nans), 255]);
            }
            note = format!("11-11-10 float clamped to [0,1], rounded to 8 bits; NaN components {nans} (draw 0)");
        }
        Kind::A2B10G10R10 | Kind::A2R10G10B10 => {
            let swap = kind == Kind::A2R10G10B10;
            for t in raw.chunks_exact(4) {
                let v = u32::from_le_bytes([t[0], t[1], t[2], t[3]]);
                // A2B10G10R10: bits 9-0 R, 19-10 G, 29-20 B. A2R10G10B10: bits 9-0 B, 19-10 G, 29-20 R. Bits 31-30 A.
                let (lo, g, hi) = ((v & 1023) as f32 / 1023.0, ((v >> 10) & 1023) as f32 / 1023.0, ((v >> 20) & 1023) as f32 / 1023.0);
                let (r, b) = if swap { (hi, lo) } else { (lo, hi) };
                let a = (v >> 30) as u8;
                amin = amin.min(a * 85);
                amax = amax.max(a * 85);
                rgba.extend_from_slice(&[to8(r, &mut nans), to8(g, &mut nans), to8(b, &mut nans), 255]);
            }
            note = format!("10-10-10-2 UNORM rounded to 8 bits; alpha not drawn, stored 2-bit alpha min={} max={} (of 3)", amin / 85, amax / 85);
        }
    }
    Ok(Converted { rgba, note })
}

fn chan_text(channels: u32) -> &'static str {
    match channels {
        1 => "one channel drawn grey",
        2 => "two channels drawn as (r, g, 0)",
        _ => "four channels, rgb drawn",
    }
}

fn alpha_text(channels: u32, lo: u8, hi: u8) -> String {
    if channels == 4 { format!("; alpha not drawn, stored 8-bit alpha min={lo} max={hi}") } else { String::new() }
}

/// Dumps what `plan` names, for frame `frame`, after the frame's final submit. Returns the files written. Needs the
/// recorder idle (nothing recorded and unsubmitted) and no rendering instance open.
pub fn run<P: super::prtpics::policy::Policy, F: crate::gpu::native_frame::issue::allwhy::writer_log::WriterFence>(plan: &DumpPlan, frame: usize, display: Option<Display>, images: &dyn ImageStore, rec: &mut VkRecorder<P, F>, unrun: &Unrun) -> Result<Vec<PathBuf>, String> {
    let mut written = Vec::new();
    for what in &plan.what {
        let (base, level, layer, shown) = match (*what, display) {
            (DumpWhat::Display, Some(d)) => (Some(d.address), 0, 0, Some(d)),
            (DumpWhat::Display, None) => (None, 0, 0, None),
            (DumpWhat::Image { base, level, layer }, _) => (Some(base), level, layer, None),
        };
        let mut txt = format!("# dump {} frame {frame}\n", what.tag());
        match shown {
            Some(d) => txt.push_str(&format!("display {}x{} format word {:#x} at {:#x}\n", d.width, d.height, d.format, d.address)),
            None if *what == DumpWhat::Display => txt.push_str("display: the save names none for this frame\n"),
            None => {}
        }
        if let Some(b) = base {
            txt.push_str(&format!("image base {b:#x} level {level} layer {layer}\n"));
        }
        let facts = base.and_then(|b| images.dump_facts(b, level, layer));
        let stem = plan.out.join(format!("dump-{}-f{frame}", what.tag()));
        let raw_path = if plan.raw_fp16 == Some(*what) {
            if facts.is_none() {
                return Err(format!("raw FP16 dump {}: image was not built", what.tag()));
            }
            Some(stem.with_extension("rgba16f.raw"))
        } else {
            None
        };
        let mut png = None;
        match (&facts, base) {
            (None, _) => txt.push_str("result dump_image_not_built (the engine built no image for this base in this session)\n"),
            (Some(f), Some(b)) => png = one(&mut txt, f, b, level, layer, raw_path.as_deref(), rec, unrun)?,
            _ => {}
        }
        if let Some(path) = raw_path {
            written.push(path);
        }
        if let Some(bytes) = png {
            let p = stem.with_extension("png");
            std::fs::write(&p, bytes).map_err(|e| format!("{}: {e}", p.display()))?;
            written.push(p);
        }
        let t = stem.with_extension("txt");
        std::fs::write(&t, txt).map_err(|e| format!("{}: {e}", t.display()))?;
        written.push(t);
    }
    Ok(written)
}

/// The facts, the ledger's state and (when the format is drawn) the copy and conversion of one image. Returns the PNG.
#[allow(clippy::too_many_arguments)]
fn one<P: super::prtpics::policy::Policy, F: crate::gpu::native_frame::issue::allwhy::writer_log::WriterFence>(txt: &mut String, f: &DumpFacts, base: u64, level: u32, layer: u32, raw_path: Option<&Path>, rec: &mut VkRecorder<P, F>, unrun: &Unrun) -> Result<Option<Vec<u8>>, String> {
    let (lw, lh) = ((f.width >> level.min(31)).max(1), (f.height >> level.min(31)).max(1));
    txt.push_str(&format!("format {:?}\nsize {lw}x{lh} (level {level} of {}x{}; {} levels, {} layers{})\n", f.format, f.width, f.height, f.levels, f.layers, if f.volume_depth > 0 { format!(", volume of {} slices: slice 0 copied", f.volume_depth) } else { String::new() }));
    // The ledger's state of the level and layer.
    match f.unproven {
        None => txt.push_str("ledger proven (a recorded command wrote it this frame, or the save proves it)\n"),
        Some((name, refused)) => txt.push_str(&format!("ledger unproven {name} (a refused or skipped writer is the reason: {})\n", if refused { "yes" } else { "no" })),
    }
    if f.writers.is_empty() {
        txt.push_str("written this frame by: no recorded command\n");
    } else {
        let list: Vec<String> = f.writers.iter().map(|&c| if c == Unrun::NO_CMD { "cp-or-none".to_string() } else { super::compute::cmd_name(c) }).collect();
        txt.push_str(&format!("written this frame by commands: {}\n", list.join(" ")));
    }
    txt.push_str(&format!("refused or skipped writer since the last recorded write: {}\n", if f.refused_writer { "yes" } else { "no" }));
    let cn = |c: u64| if c == Unrun::NO_CMD { "no command".to_string() } else { super::compute::cmd_name(c) };
    txt.push_str(&format!("first refused or skipped writer since the last recorded write (this level and layer): {}\n", f.first_refused.map_or("none".to_string(), cn)));
    txt.push_str(&format!("first refused or skipped writer of any level and layer of the base: {}\n", f.first_refused_any.map_or("none".to_string(), |((_, l, y), c)| format!("{} (level {l} layer {y})", cn(c)))));
    if f.removals.is_empty() {
        txt.push_str("ledger rows removed this frame by alias_write, park (take_rows) or reshape: none\n");
    } else {
        txt.push_str(&format!("ledger rows removed this frame by alias_write, park (take_rows) or reshape: {} events\n", f.removals.len()));
        for r in &f.removals {
            txt.push_str(&format!("  {r}\n"));
        }
    }
    if f.checks.is_empty() {
        txt.push_str("reads that named the image's contents unproven this frame: none
");
    } else {
        txt.push_str(&format!("reads that named the image's contents unproven this frame: {} (each change of answer or rows; first 64)
", f.checks.len()));
        for r in &f.checks {
            txt.push_str(&format!("  {r}
"));
        }
    }
    txt.push_str(&format!("reads of the image with the T# and S# fields that decide their levels (each change; first 64): {}
", f.read_fields.len()));
    for r in &f.read_fields {
        txt.push_str(&format!("  {r}
"));
    }
    txt.push_str(&format!("reads given the device value of a non-resident layer this frame (prt_nonresident_device_value), by image format: {}
", if f.prt_device_value.is_empty() { "none".to_string() } else { f.prt_device_value.iter().map(|(n, reads, layers)| format!("{n} {reads} reads over {layers} layers")).collect::<Vec<_>>().join(", ") }));
    txt.push_str(&format!("images whose contents a read named unproven this frame (first name of each): {}
", f.named_by_image.len()));
    for (b, n, c, cmds) in &f.named_by_image {
        let list: Vec<String> = cmds.iter().map(|&x| cn(x)).collect();
        txt.push_str(&format!("  {b:#x} {n} by {c} reads, commands: {}
", list.join(" ")));
    }
    txt.push_str(&format!("frame-start holes not yet named: {}\n", if f.start_holes.is_empty() { "none".to_string() } else { f.start_holes.join(" ") }));
    if unrun.run_all {
        let tainted: Vec<String> = f.writers.iter().filter(|&&c| unrun.taint.is_tainted(c)).map(|c| super::compute::cmd_name(*c)).collect();
        txt.push_str(&format!("run-all: tainted writers of it: {}\n", if tainted.is_empty() { "none".to_string() } else { tainted.join(" ") }));
        match unrun.taint.images.get(&base) {
            Some(v) => {
                let list: Vec<String> = v.iter().map(|((x0, y0, x1, y1), c)| format!("[{x0},{y0},{x1},{y1}) by {}", if *c == Unrun::NO_CMD { "cp-or-none".to_string() } else { super::compute::cmd_name(*c) })).collect();
                txt.push_str(&format!("run-all: tainted or refused writes to the surface (screen rectangles, level 0 pixels): {}\n", list.join("; ")));
            }
            None => txt.push_str("run-all: tainted or refused writes to the surface: none\n"),
        }
    } else {
        txt.push_str("run-all: off (no taint book)\n");
    }
    if level >= f.levels || layer >= f.layers.max(1) {
        if raw_path.is_some() {
            return Err(format!("raw FP16 dump {base:#x}: level {level}, layer {layer} was not built"));
        }
        txt.push_str(&format!("result dump_subresource_not_built (the image has {} levels and {} layers)\n", f.levels, f.layers));
        return Ok(None);
    }
    let fp16_bytes = raw_path.map(|_| raw_fp16_bytes(f.format, f.volume_depth, lw, lh)).transpose()?;
    let Some((size, kind)) = kind_of(f.format) else {
        txt.push_str(&format!("result dump_format_unsupported:{:?}\n", f.format));
        return Ok(None);
    };
    let copy_aspect = if matches!(kind, Kind::DepthU16 | Kind::DepthF32) { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::COLOR };
    let bytes = fp16_bytes.unwrap_or(lw as u64 * lh as u64 * size as u64);
    let raw = rec.read_image_sub(f.image, f.aspect, copy_aspect, level, layer, lw, lh, bytes).map_err(|e| format!("dump {base:#x}: read back: {e}"))?;
    if let Some(path) = raw_path {
        write_raw_fp16(path, &raw)?;
        txt.push_str(&format!("raw_fp16 {lw}x{lh} RGBA binary16 little-endian bytes={bytes}\n"));
    }
    match convert(f.format, &raw, lw, lh) {
        Ok(c) => {
            txt.push_str(&format!("conversion {}\nresult png written\n", c.note));
            Ok(Some(crate::gpu::png::encode(lw, lh, &c.rgba)))
        }
        Err(name) => {
            txt.push_str(&format!("result {name}\n"));
            Ok(None)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_what() {
        assert_eq!(DumpWhat::parse("display"), Ok(DumpWhat::Display));
        assert_eq!(DumpWhat::parse("0x1F00"), Ok(DumpWhat::Image { base: 0x1f00, level: 0, layer: 0 }));
        assert_eq!(DumpWhat::parse("1f00:2@3"), Ok(DumpWhat::Image { base: 0x1f00, level: 2, layer: 3 }));
        assert_eq!(DumpWhat::parse("1f00@1").unwrap().tag(), "1f00_a1");
        assert!(DumpWhat::parse("zz").is_err());
        assert!(DumpWhat::parse("10:x").is_err());
    }

    #[test]
    fn raw_fp16_selects_one_exact_subresource_and_checks_its_size() {
        let value = OsStr::new("0x1f00:2@3");
        let picked = DumpWhat::Image { base: 0x1f00, level: 2, layer: 3 };
        let other = DumpWhat::Image { base: 0x1f00, level: 0, layer: 3 };
        assert_eq!(raw_fp16_selection(value, Some(3), &[picked, other]), Ok(picked));
        assert!(raw_fp16_selection(value, Some(3), &[other]).is_err());
        assert!(raw_fp16_selection(value, Some(3), &[picked, picked]).is_err());
        assert!(raw_fp16_selection(value, None, &[picked]).is_err());
        assert!(raw_fp16_selection(OsStr::new("display"), Some(3), &[DumpWhat::Display]).is_err());

        let rgba16f = vk::Format::R16G16B16A16_SFLOAT;
        assert_eq!(raw_fp16_bytes(rgba16f, 0, 1920, 540), Ok(8_294_400));
        assert!(raw_fp16_bytes(rgba16f, 0, 3840, 2160).is_err());
        assert!(raw_fp16_bytes(rgba16f, 4, 1, 1).is_err());
        assert!(raw_fp16_bytes(vk::Format::R8G8B8A8_UNORM, 0, 1, 1).is_err());
    }

    #[test]
    fn convert_colour_float_depth() {
        // Colour: one B8G8R8A8_SRGB texel (b=1, g=2, r=3, a=4) draws (3, 2, 1) opaque, values as stored.
        let c = convert(vk::Format::B8G8R8A8_SRGB, &[1, 2, 3, 4], 1, 1).unwrap();
        assert_eq!(c.rgba, vec![3, 2, 1, 255]);
        assert!(c.note.contains("min=4 max=4"));
        // Float: 0.5, 2.0 (clamps to 1), -1.0 (clamps to 0), 1.0 as half floats.
        let h = |v: u16| v.to_le_bytes();
        let raw: Vec<u8> = [0x3800u16, 0x4000, 0xbc00, 0x3c00].iter().flat_map(|&v| h(v)).collect();
        let c = convert(vk::Format::R16G16B16A16_SFLOAT, &raw, 1, 1).unwrap();
        assert_eq!(c.rgba, vec![128, 255, 0, 255]);
        // 11-11-10: R = 1.0 (exp 15, mantissa 0 = 0x3c0), G = 0, B = 0.5 (exp 14 = 0x1c0 of 10 bits).
        let v: u32 = 0x3c0 | (0x1c0 << 22);
        let c = convert(vk::Format::B10G11R11_UFLOAT_PACK32, &v.to_le_bytes(), 1, 1).unwrap();
        assert_eq!(c.rgba, vec![255, 0, 128, 255]);
        // Depth: 0.25 and 0.75 scale to black and white by the level's own min and max; one value draws 0.
        let raw: Vec<u8> = [0.25f32, 0.75].iter().flat_map(|v| v.to_le_bytes()).collect();
        let c = convert(vk::Format::D32_SFLOAT, &raw, 2, 1).unwrap();
        assert_eq!(c.rgba, vec![0, 0, 0, 255, 255, 255, 255, 255]);
        assert!(c.note.contains("min=0.25") && c.note.contains("max=0.75"));
        let raw: Vec<u8> = [0.5f32, 0.5].iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(convert(vk::Format::D32_SFLOAT, &raw, 2, 1).unwrap().rgba, vec![0, 0, 0, 255, 0, 0, 0, 255]);
        // Anything else names its refusal.
        assert_eq!(convert(vk::Format::R32_SFLOAT, &[0; 4], 1, 1).err().as_deref(), Some("dump_format_unsupported:R32_SFLOAT"));
    }

    /// IEEE 754-2008 binary16 (1 sign, 5 exponent with bias 15, 10 mantissa bits; Vulkan spec, 16-bit floating-point numbers) as an f32,
    /// built from the bits another way than `half`: every one of the 65536 patterns must agree (NaNs as NaN).
    fn half_reference(b: u16) -> f32 {
        let (s, e, m) = ((b as u32 >> 15) & 1, (b as u32 >> 10) & 31, b as u32 & 1023);
        let bits = match (e, m) {
            (0, 0) => s << 31,
            // Subnormal: m * 2^-24; normalize it into an f32 exponent (the top set bit of m is bit k, value 2^(k-24)).
            (0, m) => {
                let k = 31 - m.leading_zeros();
                (s << 31) | ((k + 103) << 23) | (((m << (23 - k)) & 0x7f_ffff))
            }
            (31, 0) => (s << 31) | (0xff << 23),
            (31, m) => (s << 31) | (0xff << 23) | (m << 13),
            (e, m) => (s << 31) | ((e + 112) << 23) | (m << 13),
        };
        f32::from_bits(bits)
    }

    #[test]
    fn half_to_f32_covers_subnormal_inf_nan() {
        // Named values: zero and negative zero, the smallest and largest subnormal, the smallest normal, one, the largest finite.
        assert_eq!(half(0x0000).to_bits(), 0.0f32.to_bits());
        assert_eq!(half(0x8000).to_bits(), (-0.0f32).to_bits());
        assert_eq!(half(0x0001), 2f32.powi(-24));
        assert_eq!(half(0x03ff), 1023.0 * 2f32.powi(-24));
        assert_eq!(half(0x8001), -(2f32.powi(-24)));
        assert_eq!(half(0x0400), 2f32.powi(-14));
        assert_eq!(half(0x3c00), 1.0);
        assert_eq!(half(0xc000), -2.0);
        assert_eq!(half(0x7bff), 65504.0);
        assert_eq!(half(0x7c00), f32::INFINITY);
        assert_eq!(half(0xfc00), f32::NEG_INFINITY);
        // Exponent 31 with any mantissa bit is NaN, of either sign (mantissa 1, 0x200 the quiet bit, 0x3ff all ones).
        for b in [0x7c01u16, 0x7e00, 0x7fff, 0xfc01, 0xfe00, 0xffff] {
            assert!(half(b).is_nan(), "{b:#06x}");
        }
        // Every pattern, against the other construction.
        for b in 0..=u16::MAX {
            let (got, want) = (half(b), half_reference(b));
            if want.is_nan() {
                assert!(got.is_nan(), "{b:#06x}");
            } else {
                assert_eq!(got.to_bits(), want.to_bits(), "{b:#06x}");
            }
        }
    }

    fn h2(vs: &[u16]) -> Vec<u8> {
        vs.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    #[test]
    fn convert_rgba8_unorm_and_srgb_draw_as_stored_and_bgra_swaps() {
        // R8G8B8A8: (r, g, b, a) = (1, 2, 3, 4) draws (1, 2, 3) opaque for UNORM and SRGB (values as stored, not decoded).
        for f in [vk::Format::R8G8B8A8_UNORM, vk::Format::R8G8B8A8_SRGB] {
            let c = convert(f, &[1, 2, 3, 4, 9, 8, 7, 255], 2, 1).unwrap();
            assert_eq!(c.rgba, vec![1, 2, 3, 255, 9, 8, 7, 255], "{f:?}");
            assert!(c.note.contains("min=4 max=255"), "{}", c.note);
        }
        // Must change nothing: B8G8R8A8 UNORM swaps the first and third byte.
        assert_eq!(convert(vk::Format::B8G8R8A8_UNORM, &[1, 2, 3, 4], 1, 1).unwrap().rgba, vec![3, 2, 1, 255]);
        // A size that is not the texel count is the named refusal.
        assert_eq!(convert(vk::Format::R8G8B8A8_UNORM, &[0; 7], 2, 1).err().as_deref(), Some("dump_copy_size:7 bytes for 2 texels of R8G8B8A8_UNORM"));
    }

    #[test]
    fn convert_2_10_10_10_unorm_both_orders() {
        // Vulkan spec: A2B10G10R10_UNORM_PACK32 holds R in bits 9:0, G 19:10, B 29:20, A 31:30; A2R10G10B10 holds B in 9:0, G 19:10, R 29:20.
        let word = |lo: u32, g: u32, hi: u32, a: u32| (lo | (g << 10) | (hi << 20) | (a << 30)).to_le_bytes();
        // lo 1023 (1.0), g 512 (0.5005, 128), hi 0, a 3.
        let c = convert(vk::Format::A2B10G10R10_UNORM_PACK32, &word(1023, 512, 0, 3), 1, 1).unwrap();
        assert_eq!(c.rgba, vec![255, 128, 0, 255]);
        assert!(c.note.contains("min=3 max=3"), "{}", c.note);
        let c = convert(vk::Format::A2R10G10B10_UNORM_PACK32, &word(1023, 512, 0, 3), 1, 1).unwrap();
        assert_eq!(c.rgba, vec![0, 128, 255, 255], "the 2R10G10B10 order puts bits 29:20 in red");
        // Alpha is not drawn; its 2-bit min and max over the texels are in the note. Zero draws zero.
        let raw: Vec<u8> = [word(0, 0, 0, 1), word(1023, 1023, 1023, 3)].concat();
        let c = convert(vk::Format::A2B10G10R10_UNORM_PACK32, &raw, 2, 1).unwrap();
        assert_eq!(c.rgba, vec![0, 0, 0, 255, 255, 255, 255, 255]);
        assert!(c.note.contains("min=1 max=3"), "{}", c.note);
    }

    #[test]
    fn convert_one_and_two_channel_8_bit() {
        // R8_UNORM draws grey; R8G8_UNORM draws (r, g, 0).
        assert_eq!(convert(vk::Format::R8_UNORM, &[0, 10, 255], 3, 1).unwrap().rgba, vec![0, 0, 0, 255, 10, 10, 10, 255, 255, 255, 255, 255]);
        assert_eq!(convert(vk::Format::R8G8_UNORM, &[10, 20, 255, 0], 2, 1).unwrap().rgba, vec![10, 20, 0, 255, 255, 0, 0, 255]);
        // Must change nothing: the integer two-channel format has no arm and is named.
        assert_eq!(convert(vk::Format::R8G8_UINT, &[0, 0], 1, 1).err().as_deref(), Some("dump_format_unsupported:R8G8_UINT"));
        assert_eq!(convert(vk::Format::R8_UINT, &[0], 1, 1).err().as_deref(), Some("dump_format_unsupported:R8_UINT"));
    }

    #[test]
    fn convert_one_and_two_channel_half_float() {
        // R16_SFLOAT: grey of the half value clamped to [0,1] and rounded: 0.5 -> 128, 1.0 -> 255, 2.0 and +inf clamp to 255, -1.0, -inf
        // and a subnormal draw 0, a NaN draws 0 and is counted.
        let raw = h2(&[0x3800, 0x3c00, 0x4000, 0x7c00, 0xbc00, 0xfc00, 0x0001, 0x7e00]);
        let c = convert(vk::Format::R16_SFLOAT, &raw, 8, 1).unwrap();
        let grey: Vec<u8> = c.rgba.chunks(4).map(|p| p[0]).collect();
        assert_eq!(grey, vec![128, 255, 255, 255, 0, 0, 0, 0]);
        assert!(c.rgba.chunks(4).all(|p| p[0] == p[1] && p[1] == p[2] && p[3] == 255));
        assert!(c.note.contains("NaN texel components 1 "), "{}", c.note);
        // R16G16_SFLOAT: (r, g, 0): (0.5, 2.0) and (NaN, 1.0).
        let c = convert(vk::Format::R16G16_SFLOAT, &h2(&[0x3800, 0x4000, 0x7e00, 0x3c00]), 2, 1).unwrap();
        assert_eq!(c.rgba, vec![128, 255, 0, 255, 0, 255, 0, 255]);
        assert!(c.note.contains("NaN texel components 1 "), "{}", c.note);
        // Must change nothing: four channels still draw rgb with the alpha range in the note.
        let c = convert(vk::Format::R16G16B16A16_SFLOAT, &h2(&[0x3800, 0x3c00, 0, 0x3c00]), 1, 1).unwrap();
        assert_eq!(c.rgba, vec![128, 255, 0, 255]);
    }
}
