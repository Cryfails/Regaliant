//! `--compare-gimg` of `dsport --native-replay`: a replay-only picture diagnosis tool (test and research tool, never in the live
//! path; the strict replay and the live engine do not build or read any of it).
//!
//! At the end of a replayed frame `N` (after the frame's final submit and fence), each image the save's `gimg-<N>.bin` holds
//! (`savefmt`: the old core's GPU images at the hold that starts frame `N`; a record says base, `VkFormat`, extent, layers,
//! levels) is looked up in the image store by its guest base, read back with `vkCmdCopyImageToBuffer` (all its levels and
//! layers in one copy) and compared with the saved bytes. `<out>/gimg-compare-f<N>.txt` gets:
//!
//! 1. one row per saved image, ordered by the command that wrote it last (walk order): base, formats, extent, the writer
//!    (walk index, command, kind, program, what the consumer said of it), and a status: `match`; `differs` with the share of
//!    differing texels, the share beyond the tolerance, the largest difference, the first differing texel and the zero shares;
//!    `no_native_image`; `native_other_format`; `native_other_extent`; `format_not_compared` (a format this tool has no
//!    numeric reading of); `volume_not_compared`.
//! 2. the walk back from the display image: the display's writers, and for each writer the images it read (through a
//!    texture), each with its row's status or, for an image the table has no row for, whether the frame wrote it (a
//!    transient) or not (a texture from memory), then the writers of those images that ran before the reader, and so on.
//!
//! What the numbers mean: `gimg-<N>` is the old core's contents at the START of frame `N`; the native image is read at the
//! END of the frame. An image no command of the frame wrote (`writers none`) must match: a difference there is wrong
//! contents the native session started the frame with. An image the frame wrote differs by design where the frame overwrote
//! it; its row says `written` and the status is then a hint (the share that did not change), not a check. A transient target
//! (written and read inside the frame) has no saved reference at all: the walk names it and the native target can be dumped
//! with `--dump-image`.
//!
//! Numeric reading (Vulkan spec, "Numeric representation and computation"): 8, 16 and 32-bit components are compared as
//! stored (unsigned, signed, 16-bit float, 32-bit float); the 10-10-10-2 and 11-11-10 packed formats per field. The
//! tolerance for "beyond" is one stored unit for integer components, and `max(1/255, 1% of the saved value)` for floating
//! point ones. An sRGB and a UNORM format of the same layout, and a colour float format and the depth format of the same width,
//! are compared raw (the row names both formats).
//!
//! Cost (test tool only): one copy and one submit per saved image, the staging buffer of the largest, one pass over the texels.

use super::dump::{half, ufloat};
use super::file_host::Save;
use super::issue::barrier::VkRecorder;
use super::issue::seam::{CmdNote, CompareFacts, ImageStore, Unrun};
use ash::vk;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;

/// What `--compare-gimg` needs of the replay.
#[derive(Debug, Clone)]
pub struct ComparePlan {
    pub out: PathBuf,
}

/// How the components of one texel are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum El {
    U8,
    I8,
    U16,
    I16,
    F16,
    U32,
    I32,
    F32,
    /// Bits 9-0, 19-10, 29-20 and 31-30 as unsigned integers (A2B10G10R10 and A2R10G10B10: the field order is the same).
    P2101010,
    /// B10G11R11_UFLOAT_PACK32: 11-bit, 11-bit and 10-bit unsigned floats.
    P111110,
}

/// (bytes per texel, components, how they are stored) of a format this tool can read numerically.
fn layout_of(f: vk::Format) -> Option<(u32, u32, El)> {
    let name = format!("{f:?}");
    if name.starts_with("BC") || name.starts_with("ETC") || name.starts_with("EAC") || name.starts_with("ASTC") || name.starts_with("PVRTC") || name.contains("422") || name.contains("420") || name.contains("444") {
        return None;
    }
    match f {
        vk::Format::A2B10G10R10_UNORM_PACK32 | vk::Format::A2B10G10R10_UINT_PACK32 | vk::Format::A2R10G10B10_UNORM_PACK32 | vk::Format::A2R10G10B10_UINT_PACK32 => return Some((4, 4, El::P2101010)),
        vk::Format::B10G11R11_UFLOAT_PACK32 => return Some((4, 3, El::P111110)),
        vk::Format::D16_UNORM => return Some((2, 1, El::U16)),
        vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT => return Some((4, 1, El::F32)),
        _ => {}
    }
    if name.contains("PACK") || name.contains('_') && name.starts_with('D') || name.starts_with('S') || name.starts_with("X8") || name.starts_with("E5") {
        return None;
    }
    let (chans, kind) = name.split_once('_')?;
    // `R16G16B16A16`: a letter then its bit count, for each component.
    let mut bits = Vec::new();
    let b = chans.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if !b[i].is_ascii_alphabetic() {
            return None;
        }
        i += 1;
        let start = i;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        bits.push(chans[start..i].parse::<u32>().ok()?);
    }
    let w = *bits.first()?;
    if bits.iter().any(|&x| x != w) || !matches!(w, 8 | 16 | 32) {
        return None;
    }
    let c = bits.len() as u32;
    let el = match (w, kind) {
        (8, "UNORM" | "UINT" | "SRGB" | "USCALED") => El::U8,
        (8, "SNORM" | "SINT" | "SSCALED") => El::I8,
        (16, "UNORM" | "UINT" | "USCALED") => El::U16,
        (16, "SNORM" | "SINT" | "SSCALED") => El::I16,
        (16, "SFLOAT") => El::F16,
        (32, "UINT") => El::U32,
        (32, "SINT") => El::I32,
        (32, "SFLOAT") => El::F32,
        _ => return None,
    };
    Some((w / 8 * c, c, el))
}

/// Whether the two formats may be compared raw: the same format, an sRGB and a UNORM of one layout, or a colour float format and
/// the depth format of the same width. Others (channel order, width, type) differ for a reason and are named, not compared.
fn raw_compatible(saved: vk::Format, native: vk::Format) -> bool {
    use vk::Format as F;
    if saved == native {
        return true;
    }
    let norm = |f: vk::Format| format!("{f:?}").replace("_SRGB", "_UNORM");
    if norm(saved) == norm(native) {
        return true;
    }
    matches!((saved, native), (F::R32_SFLOAT, F::D32_SFLOAT) | (F::R32_SFLOAT, F::D32_SFLOAT_S8_UINT) | (F::D32_SFLOAT, F::R32_SFLOAT) | (F::R16_UNORM, F::D16_UNORM) | (F::D16_UNORM, F::R16_UNORM))
}

fn read_f(el: El, t: &[u8], c: usize) -> f64 {
    match el {
        El::U8 => t[c] as f64,
        El::I8 => t[c] as i8 as f64,
        El::U16 => u16::from_le_bytes([t[2 * c], t[2 * c + 1]]) as f64,
        El::I16 => i16::from_le_bytes([t[2 * c], t[2 * c + 1]]) as f64,
        El::F16 => half(u16::from_le_bytes([t[2 * c], t[2 * c + 1]])) as f64,
        El::U32 => u32::from_le_bytes([t[4 * c], t[4 * c + 1], t[4 * c + 2], t[4 * c + 3]]) as f64,
        El::I32 => i32::from_le_bytes([t[4 * c], t[4 * c + 1], t[4 * c + 2], t[4 * c + 3]]) as f64,
        El::F32 => f32::from_le_bytes([t[4 * c], t[4 * c + 1], t[4 * c + 2], t[4 * c + 3]]) as f64,
        El::P2101010 => {
            let v = u32::from_le_bytes([t[0], t[1], t[2], t[3]]);
            match c {
                0 => (v & 1023) as f64,
                1 => ((v >> 10) & 1023) as f64,
                2 => ((v >> 20) & 1023) as f64,
                _ => (v >> 30) as f64,
            }
        }
        El::P111110 => {
            let v = u32::from_le_bytes([t[0], t[1], t[2], t[3]]);
            match c {
                0 => ufloat(v & 0x7ff, 6) as f64,
                1 => ufloat((v >> 11) & 0x7ff, 6) as f64,
                _ => ufloat(v >> 22, 5) as f64,
            }
        }
    }
}

fn is_float(el: El) -> bool {
    matches!(el, El::F16 | El::F32 | El::P111110)
}

/// The numbers of one image's comparison.
#[derive(Default, Clone, Debug)]
struct Stat {
    texels: u64,
    differing: u64,
    beyond: u64,
    max: f64,
    /// The first differing texel: (level, layer, x, y), saved and native components.
    first: Option<(u32, u32, u32, u32, Vec<f64>, Vec<f64>)>,
    saved_zero: u64,
    native_zero: u64,
}

/// Compares one level and layer (`w` x `h` texels, rows tightly packed).
#[allow(clippy::too_many_arguments)]
fn compare_sub(el: El, tb: usize, comps: usize, saved: &[u8], native: &[u8], w: u32, level: u32, layer: u32, st: &mut Stat) {
    let n = saved.len().min(native.len()) / tb;
    let float = is_float(el);
    for i in 0..n {
        let (a, b) = (&saved[i * tb..(i + 1) * tb], &native[i * tb..(i + 1) * tb]);
        st.texels += 1;
        let (za, zb) = (a.iter().all(|&x| x == 0), b.iter().all(|&x| x == 0));
        st.saved_zero += za as u64;
        st.native_zero += zb as u64;
        if a == b {
            continue;
        }
        let (mut texel_diff, mut texel_beyond) = (false, false);
        for c in 0..comps {
            let (x, y) = (read_f(el, a, c), read_f(el, b, c));
            if x.is_nan() && y.is_nan() {
                continue;
            }
            let d = if x.is_nan() || y.is_nan() { f64::INFINITY } else { (x - y).abs() };
            if d == 0.0 {
                continue;
            }
            texel_diff = true;
            if d > st.max {
                st.max = d;
            }
            let tol = if float { (1.0 / 255.0f64).max(0.01 * x.abs()) } else { 1.0 };
            if d > tol {
                texel_beyond = true;
            }
        }
        if texel_diff {
            st.differing += 1;
            if texel_beyond {
                st.beyond += 1;
            }
            if st.first.is_none() {
                let (px, py) = (i as u32 % w.max(1), i as u32 / w.max(1));
                st.first = Some((level, layer, px, py, (0..comps).map(|c| read_f(el, a, c)).collect(), (0..comps).map(|c| read_f(el, b, c)).collect()));
            }
        }
    }
}

/// One row of the table.
struct Row {
    base: u64,
    saved_format: vk::Format,
    native_format: Option<vk::Format>,
    extent: String,
    writers: Vec<u64>,
    last: Option<u64>,
    status: String,
    /// `match` or `differs` for the walk's short tags.
    short: String,
}

fn fnv1a64(data: &[u8]) -> u64 {
    super::savefmt::fnv1a64(data)
}

fn cmd_text(cmd: u64, notes: &BTreeMap<u64, CmdNote>) -> String {
    match notes.get(&cmd) {
        Some(n) => format!("{}@{} {} {} prog[{}] {}", n.order, super::compute::cmd_name(cmd), n.kind, format_args!("{:#x}", n.packet), n.program, n.verdict),
        None => format!("{}", super::compute::cmd_name(cmd)),
    }
}

/// The writer facts of a base, with its walk order.
fn last_writer(writers: &[u64], notes: &BTreeMap<u64, CmdNote>) -> Option<u64> {
    writers.iter().copied().max_by_key(|c| notes.get(c).map_or(u64::MAX, |n| n.order))
}

/// Runs the comparison for `frame` and writes `<out>/gimg-compare-f<frame>.txt`. Needs the recorder idle (the frame's final submit
/// done) and no rendering instance open. Returns the file and a one-line summary.
pub fn run(plan: &ComparePlan, frame: usize, save: &Save, images: &dyn ImageStore, rec: &mut VkRecorder, unrun: &Unrun) -> Result<(PathBuf, String), String> {
    let empty = BTreeMap::new();
    let notes = unrun.notes.as_ref().unwrap_or(&empty);
    let path = plan.out.join(format!("gimg-compare-f{frame}.txt"));
    let mut txt = format!("# gimg compare, frame {frame} of {}: native image at the end of the frame against the old core's image at the hold that starts it\n", save.dir.file_name().and_then(|n| n.to_str()).unwrap_or(""));
    let Some(Some(meta)) = save.meta.gimg.get(frame) else {
        txt.push_str("the save holds no gimg for this frame\n");
        std::fs::write(&path, &txt).map_err(|e| format!("{}: {e}", path.display()))?;
        return Ok((path, "no gimg for the frame".to_string()));
    };
    let gpath = save.dir.join(format!("gimg-{frame}.bin"));
    let mut file = std::fs::File::open(&gpath).map_err(|e| format!("{}: {e}", gpath.display()))?;
    let mut rows: Vec<Row> = Vec::new();
    let mut by_base: BTreeMap<u64, String> = BTreeMap::new();
    let mut counts: BTreeMap<String, u64> = BTreeMap::new();
    let mut max_shown = 0usize;
    for (k, r) in meta.recs.iter().enumerate() {
        let saved_format = vk::Format::from_raw(r.vkformat);
        let facts = images.compare_facts(r.base);
        let extent = format!("{}x{} l{} a{}{}", r.width, r.height, r.levels, r.layers, if r.depth > 1 { format!(" d{}", r.depth) } else { String::new() });
        let mut row = Row { base: r.base, saved_format, native_format: facts.as_ref().map(|f| f.format), extent, writers: facts.as_ref().map(|f| f.writers.clone()).unwrap_or_default(), last: None, status: String::new(), short: String::new() };
        row.last = last_writer(&row.writers, notes);
        let status = (|| -> Result<String, String> {
            let Some(f) = facts.as_ref() else { return Ok("no_native_image".to_string()) };
            if r.depth > 1 || f.volume_depth > 0 {
                return Ok("volume_not_compared".to_string());
            }
            if (f.width, f.height) != (r.width, r.height) {
                return Ok(format!("native_other_extent {}x{} l{} a{}", f.width, f.height, f.levels, f.layers));
            }
            if !raw_compatible(saved_format, f.format) {
                return Ok(format!("native_other_format {:?}", f.format));
            }
            let (Some((tb, comps, el)), Some(_)) = (layout_of(saved_format), layout_of(f.format)) else { return Ok("format_not_compared".to_string()) };
            let (levels, layers) = (r.levels.min(f.levels), r.layers.min(f.layers));
            // The saved bytes, checked against the meta line, then the native copy in the same layout.
            let mut saved = vec![0u8; r.bytes as usize];
            file.seek(SeekFrom::Start(r.offset)).map_err(|e| format!("{}: {e}", gpath.display()))?;
            file.read_exact(&mut saved).map_err(|e| format!("{}: image {k}: {e}", gpath.display()))?;
            if fnv1a64(&saved) != r.fnv {
                return Err(format!("{}: image {k} ({:x}) does not match its fnv", gpath.display(), r.base));
            }
            let at = |l: u32| super::savefmt::level_extent(r.width, r.height, l);
            let mut regions = Vec::new();
            let mut off = 0u64;
            for l in 0..r.levels {
                let (lw, lh) = at(l);
                for y in 0..r.layers {
                    if l < levels && y < layers {
                        regions.push((l, y, lw, lh, off));
                    }
                    off += lw as u64 * lh as u64 * tb as u64;
                }
            }
            if off != r.bytes {
                return Err(format!("image {k} ({:x}): {} bytes, the layout of {:?} {}x{} l{} a{} makes {off}", r.base, r.bytes, saved_format, r.width, r.height, r.levels, r.layers));
            }
            let depth = matches!(f.format, vk::Format::D16_UNORM | vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT);
            let copy_aspect = if depth { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::COLOR };
            let native = rec.read_image_regions(f.image, f.aspect, copy_aspect, &regions, r.bytes).map_err(|e| format!("image {:x}: read back: {e}", r.base))?;
            let mut st = Stat::default();
            for &(l, y, lw, lh, o) in &regions {
                let n = lw as usize * lh as usize * tb as usize;
                compare_sub(el, tb as usize, comps as usize, &saved[o as usize..o as usize + n], &native[o as usize..o as usize + n], lw, l, y, &mut st);
            }
            let note = if f.format != saved_format { format!(" (compared raw: saved {saved_format:?}, native {:?})", f.format) } else { String::new() };
            let part = if levels < r.levels || layers < r.layers { format!(" (only {levels} of {} levels and {layers} of {} layers compared)", r.levels, r.layers) } else { String::new() };
            Ok(if st.differing == 0 {
                format!("match{note}{part} saved_zero {:.1}% native_zero {:.1}%", pct(st.saved_zero, st.texels), pct(st.native_zero, st.texels))
            } else {
                let first = st.first.as_ref().map_or(String::new(), |(l, y, x, yy, a, b)| format!(" first l{l} a{y} ({x},{yy}) saved {} native {}", fmt_v(a), fmt_v(b)));
                format!(
                    "differs{note}{part} {:.2}% of {} texels differ, {:.2}% beyond tolerance, largest {:.6}; saved_zero {:.1}% native_zero {:.1}%;{first}",
                    pct(st.differing, st.texels),
                    st.texels,
                    pct(st.beyond, st.texels),
                    st.max,
                    pct(st.saved_zero, st.texels),
                    pct(st.native_zero, st.texels)
                )
            })
        })()?;
        row.short = status.split_whitespace().next().unwrap_or("").to_string();
        let written = if row.writers.is_empty() { "unwritten" } else { "written" };
        *counts.entry(format!("{written}:{}", row.short)).or_default() += 1;
        row.status = status;
        by_base.insert(r.base, format!("{} {}", written, row.short));
        max_shown = max_shown.max(row.writers.len());
        rows.push(row);
        // The staging buffer of a very large image is not kept for the next.
        if r.bytes > (256 << 20) {
            rec.release_read_staging();
        }
    }
    rec.release_read_staging();
    // Ordered by the last writer's place in the walk (images no command wrote first).
    rows.sort_by_key(|r| (r.last.map_or(0, |c| notes.get(&c).map_or(u64::MAX - 1, |n| n.order + 1)), r.base));
    let _ = writeln!(txt, "# {} saved images; {}", rows.len(), counts.iter().map(|(k, v)| format!("{k} {v}")).collect::<Vec<_>>().join(", "));
    txt.push_str("# row: base | saved format | native format | extent (saved) | writers this frame (n, last) | status\n");
    for r in &rows {
        let w = match r.last {
            None => "writers none".to_string(),
            Some(c) => format!("writers {} last {}", r.writers.len(), cmd_text(c, notes)),
        };
        let _ = writeln!(txt, "{:#x} | {:?} | {} | {} | {} | {}", r.base, r.saved_format, r.native_format.map_or("-".to_string(), |f| format!("{f:?}")), r.extent, w, r.status);
    }
    // The walk back from the display image.
    let reads = images.command_reads();
    let display = save.meta.display.get(frame).copied().flatten();
    txt.push_str("\n# walk back from the display image: each writer, the images it read (tag: row status, or for an image with no row whether the frame wrote it), then the writers of those that ran before it\n");
    match display {
        None => txt.push_str("the save names no display for this frame\n"),
        Some(d) => {
            let _ = writeln!(txt, "display {}x{} at {:#x}", d.width, d.height, d.address);
            let tag = |base: u64| -> String {
                if let Some(s) = by_base.get(&base) {
                    return format!("row {s}");
                }
                match images.compare_facts(base) {
                    None => "no native image".to_string(),
                    Some(f) if f.writers.is_empty() => "texture from memory (no writer this frame, no saved row)".to_string(),
                    Some(f) => format!("transient, written by {} (no saved row: no reference)", f.writers.len()),
                }
            };
            let mut seen: BTreeSet<u64> = BTreeSet::new();
            let mut queue: Vec<(u64, usize)> = Vec::new();
            let writers_of = |base: u64, before: u64| -> Vec<u64> {
                let Some(f) = images.compare_facts(base) else { return Vec::new() };
                let mut w: Vec<u64> = f.writers.iter().copied().filter(|c| notes.get(c).is_some_and(|n| n.order < before)).collect();
                w.sort_by_key(|c| std::cmp::Reverse(notes.get(c).map_or(0, |n| n.order)));
                w.truncate(6);
                w
            };
            for c in writers_of(d.address, u64::MAX) {
                queue.push((c, 0));
            }
            let mut lines = 0;
            while let Some((c, depth)) = queue.pop() {
                if !seen.insert(c) || depth > 10 || lines > 400 {
                    continue;
                }
                lines += 1;
                let pad = "  ".repeat(depth);
                let _ = writeln!(txt, "{pad}{}", cmd_text(c, notes));
                let order = notes.get(&c).map_or(0, |n| n.order);
                for b in reads.get(&c).into_iter().flatten() {
                    let _ = writeln!(txt, "{pad}  reads {b:#x}: {}", tag(*b));
                    for w in writers_of(*b, order) {
                        queue.push((w, depth + 1));
                    }
                }
            }
        }
    }
    std::fs::write(&path, &txt).map_err(|e| format!("{}: {e}", path.display()))?;
    let summary = counts.iter().map(|(k, v)| format!("{k} {v}")).collect::<Vec<_>>().join(", ");
    Ok((path, summary))
}

fn pct(a: u64, n: u64) -> f64 {
    if n == 0 { 0.0 } else { a as f64 * 100.0 / n as f64 }
}

fn fmt_v(v: &[f64]) -> String {
    format!("[{}]", v.iter().map(|x| format!("{x:.4}")).collect::<Vec<_>>().join(","))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layouts() {
        assert_eq!(layout_of(vk::Format::R16G16B16A16_SFLOAT), Some((8, 4, El::F16)));
        assert_eq!(layout_of(vk::Format::R8G8B8A8_SRGB), Some((4, 4, El::U8)));
        assert_eq!(layout_of(vk::Format::R32_SFLOAT), Some((4, 1, El::F32)));
        assert_eq!(layout_of(vk::Format::R16_UINT), Some((2, 1, El::U16)));
        assert_eq!(layout_of(vk::Format::B10G11R11_UFLOAT_PACK32), Some((4, 3, El::P111110)));
        assert_eq!(layout_of(vk::Format::BC1_RGB_UNORM_BLOCK), None);
        assert_eq!(layout_of(vk::Format::D24_UNORM_S8_UINT), None);
    }

    #[test]
    fn raw_pairs() {
        assert!(raw_compatible(vk::Format::R8G8B8A8_UNORM, vk::Format::R8G8B8A8_SRGB));
        assert!(raw_compatible(vk::Format::R32_SFLOAT, vk::Format::D32_SFLOAT));
        assert!(!raw_compatible(vk::Format::R8G8B8A8_UNORM, vk::Format::B8G8R8A8_UNORM));
    }

    #[test]
    fn compares_texels() {
        // Two R16_SFLOAT texels: 1.0 and 0.5 against 1.0 and 0.25 (0x3c00, 0x3800, 0x3400).
        let a: Vec<u8> = [0x3c00u16, 0x3800].iter().flat_map(|v| v.to_le_bytes()).collect();
        let b: Vec<u8> = [0x3c00u16, 0x3400].iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut st = Stat::default();
        compare_sub(El::F16, 2, 1, &a, &b, 2, 0, 0, &mut st);
        assert_eq!((st.texels, st.differing, st.beyond), (2, 1, 1));
        assert!((st.max - 0.25).abs() < 1e-9);
        assert_eq!(st.first.as_ref().map(|f| (f.2, f.3)), Some((1, 0)));
        // A match and a zero count.
        let z = [0u8; 4];
        let mut st = Stat::default();
        compare_sub(El::U8, 4, 4, &z, &z, 1, 0, 0, &mut st);
        assert_eq!((st.differing, st.saved_zero, st.native_zero), (0, 1, 1));
    }
}
