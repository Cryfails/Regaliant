//! `--compare-gimg` of `dsport --native-replay`: a replay-only picture diagnosis tool (test and research tool, never in the live
//! path; the strict replay and the live engine do not build or read any of it).
//!
//! At the end of a replayed frame `N` (after the frame's final submit and fence), each image the save's `gimg-<N>.bin` holds
//! (`savefmt`: the old core's GPU images at the hold that starts frame `N`; a record says base, `VkFormat`, extent, layers,
//! levels) is looked up in the image store by its guest base, read back with `vkCmdCopyImageToBuffer` (all its levels and
//! layers in one copy) and compared with the old core's bytes. `<out>/gimg-compare-f<N>.txt` gets:
//!
//! 1. one row per saved image, ordered by the command that wrote it last (walk order): base, formats, extent, the writer
//!    (walk index, command, kind, program, what the consumer said of it), the reference the native image was compared with,
//!    and a status: `match`; `differs` with the share of differing texels, the share beyond the tolerance, the largest
//!    difference, the first differing texel and the zero shares; `no_native_image`; `native_other_format`;
//!    `native_other_extent`; `format_not_compared` (a format this tool has no numeric reading of); `volume_not_compared`.
//!    `close` is a `differs` with no texel beyond the tolerance (the same picture to the eye; read as `match` by the frontier).
//!    A `differs` row also names the first texel beyond the tolerance, the bounding box of those texels and, for an image of
//!    several layers or levels, the first six that carry them; `refused_writer yes` says a refused or skipped writer of the
//!    image is not followed by a recorded write.
//!    The row ends with the old core's own change of that image from `gimg-<N>` to `gimg-<N+1>` (share of differing texels,
//!    same tolerance) and, for an image the frame did not write, whether the CPU wrote pages of its guest range in between.
//! 2. the walk back from the display image: the display's writers, and for each writer the images it read (through a
//!    texture), each with its row's status or, for an image the table has no row for, whether the frame wrote it (a
//!    transient) or not (a texture from memory), then the writers of those that ran before the reader, and so on.
//!
//! Pairing (what the numbers mean): `gimg-<N>` is the old core's contents at the START of frame `N`, so `gimg-<N+1>` (the saved
//! frames are consecutive flips) is what frame `N` left behind. The native image is read at the END of the frame.
//! - An image a command of the frame wrote (`writers >= 1`, row `written`) is compared with the `gimg-<N+1>` record of the same
//!   base, `VkFormat`, extent, layers and levels (ref `gimg-<N+1>`): a real check. With no such record (the save has no frame
//!   `N+1`, or `gimg-<N+1>` lacks the image or holds it in another shape) the row falls back to `gimg-<N>`, says "no next-frame
//!   reference" and counts as `hint_<status>`: a hint (the share that did not change), not a check.
//! - An image no command wrote (`writers none`, row `unwritten`) is compared with `gimg-<N>` and must match: a difference is
//!   wrong contents the native session started the frame with. The row also says whether `gimg-<N>` and `gimg-<N+1>` of it are
//!   equal; where they differ and the CPU wrote pages of its guest range, `cpu_written_between_frames`. The CPU's writes are
//!   `cpuw-<N>.pages`: that list holds the pages written from the hold that starts frame `N` through the take after the frame
//!   was written (`savefmt`), so it covers the time from `gimg-<N>` to `gimg-<N+1>`; a list with failed takes is incomplete and
//!   says so, a save with no list or an image with no guest range says `cpu_written_unknown`.
//! A transient target (written and read inside the frame) has no saved reference at all: the walk names it and the native target
//! can be dumped with `--dump-image`.
//!
//! Numeric reading (Vulkan spec, "Numeric representation and computation"): 8, 16 and 32-bit components are compared as
//! stored (unsigned, signed, 16-bit float, 32-bit float); the 10-10-10-2 and 11-11-10 packed formats per field. The
//! tolerance for "beyond" is one stored unit for integer components, and `max(1/255, 1% of the saved value)` for floating
//! point ones. An sRGB and a UNORM format of the same layout, and a colour float format and the depth format of the same width,
//! are compared raw (the row names both formats).
//!
//! Cost (test tool only): per saved image one record read from `gimg-<N>`, one from `gimg-<N+1>` (seek by offset, never a whole
//! file), one copy and one submit, the staging buffer of the largest, and two passes over its texels (native against the
//! reference, `gimg-<N>` against `gimg-<N+1>`; a byte-equal pair is one memory compare). The CPU page list is read once.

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
    saved_zero: u64,
    native_zero: u64,
    /// The first texel beyond the tolerance: (level, layer, x, y), saved and native components.
    first_beyond: Option<(u32, u32, u32, u32, Vec<f64>, Vec<f64>)>,
    /// Per (level, layer) of a multi-layer or multi-level image: (texels beyond the tolerance, texels).
    per_sub: BTreeMap<(u32, u32), (u64, u64)>,
    /// Bounding box (x0, y0, x1, y1) of the texels beyond the tolerance, level 0 only.
    bbox: Option<(u32, u32, u32, u32)>,
}

/// Compares one level and layer (`w` x `h` texels, rows tightly packed).
#[allow(clippy::too_many_arguments)]
fn compare_sub(el: El, tb: usize, comps: usize, saved: &[u8], native: &[u8], w: u32, level: u32, layer: u32, st: &mut Stat) {
    let n = saved.len().min(native.len()) / tb;
    let float = is_float(el);
    let (mut sub_beyond, mut sub_texels) = (0u64, 0u64);
    for i in 0..n {
        let (a, b) = (&saved[i * tb..(i + 1) * tb], &native[i * tb..(i + 1) * tb]);
        st.texels += 1;
        sub_texels += 1;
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
                sub_beyond += 1;
                let (px, py) = (i as u32 % w.max(1), i as u32 / w.max(1));
                if level == 0 {
                    st.bbox = Some(match st.bbox {
                        None => (px, py, px, py),
                        Some((x0, y0, x1, y1)) => (x0.min(px), y0.min(py), x1.max(px), y1.max(py)),
                    });
                }
                if st.first_beyond.is_none() {
                    st.first_beyond = Some((level, layer, px, py, (0..comps).map(|c| read_f(el, a, c)).collect(), (0..comps).map(|c| read_f(el, b, c)).collect()));
                }
            }
        }
    }
    let e = st.per_sub.entry((level, layer)).or_default();
    e.0 += sub_beyond;
    e.1 += sub_texels;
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
    /// `match` or `differs` for the walk's short tags (`hint_` first for a written image with no next-frame reference).
    short: String,
    /// Which saved frame the native image was compared with.
    refer: String,
    /// A refused or skipped writer of the image is not followed by a recorded write (the walk's own ledger).
    refused: bool,
    /// The old core's own change of the image between the two saved frames, and what the CPU did in between.
    change: String,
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

/// The 4 KiB page of `cpuw-<i>.pages`.
const PAGE: u64 = 4096;

/// Whether the sorted page list holds any page of the guest range `[base, base + bytes)`.
fn range_hits_pages(pages: &[u64], base: u64, bytes: u64) -> bool {
    if bytes == 0 {
        return false;
    }
    let (lo, hi) = (base & !(PAGE - 1), base.saturating_add(bytes - 1) & !(PAGE - 1));
    let i = pages.partition_point(|&p| p < lo);
    pages.get(i).is_some_and(|&p| p <= hi)
}

/// What the save says of the CPU's writes from the hold of frame `frame` to the take after it: the sorted pages and the count of
/// failed takes (the list is then incomplete), or why there is none.
fn cpuw_of(save: &Save, frame: usize) -> Result<(Vec<u64>, u32), String> {
    let meta = std::fs::read_to_string(save.dir.join("meta.txt")).map_err(|e| format!("meta.txt: {e}"))?;
    let key = format!("frame.{frame}.cpuw=");
    let Some(line) = meta.lines().find_map(|l| l.strip_prefix(&key)) else { return Err(format!("the save has no cpuw list for frame {frame}")) };
    let failed = line.split_whitespace().find_map(|t| t.strip_prefix("failed_takes=")).and_then(|v| v.parse::<u32>().ok()).ok_or_else(|| format!("meta.txt: {key}{line:?} has no failed_takes"))?;
    Ok((super::savefmt::read_cpuw_pages(&save.dir, frame)?, failed))
}

/// The record of `next` (`gimg-<N+1>`) that is the same image as `r`: same base, `VkFormat`, extent, layers, levels and bytes; or
/// why there is none.
fn next_record<'a>(next: Option<&'a super::savefmt::GimgMeta>, frame: usize, r: &super::savefmt::GimgRec) -> Result<&'a super::savefmt::GimgRec, String> {
    let Some(m) = next else { return Err(format!("the save holds no gimg for frame {}", frame + 1)) };
    let Some(n) = m.recs.iter().find(|n| n.base == r.base) else { return Err(format!("gimg-{} has no record of this base", frame + 1)) };
    let same = (n.vkformat, n.width, n.height, n.layers, n.depth, n.levels, n.bytes) == (r.vkformat, r.width, r.height, r.layers, r.depth, r.levels, r.bytes);
    if same { Ok(n) } else { Err(format!("gimg-{} holds it as {:?} {}x{} l{} a{}", frame + 1, vk::Format::from_raw(n.vkformat), n.width, n.height, n.levels, n.layers)) }
}

/// One saved record's bytes, read by offset and checked against the meta line's fnv.
fn read_saved(file: &mut std::fs::File, path: &std::path::Path, k: usize, r: &super::savefmt::GimgRec) -> Result<Vec<u8>, String> {
    let mut b = vec![0u8; r.bytes as usize];
    file.seek(SeekFrom::Start(r.offset)).map_err(|e| format!("{}: {e}", path.display()))?;
    file.read_exact(&mut b).map_err(|e| format!("{}: image {k}: {e}", path.display()))?;
    if fnv1a64(&b) != r.fnv {
        return Err(format!("{}: image {k} ({:x}) does not match its fnv", path.display(), r.base));
    }
    Ok(b)
}

/// The old core's own change of an image between two saved frames (same shape): `equal`, or the share of differing texels.
fn change_text(format: vk::Format, a: &[u8], b: &[u8], w: u32) -> String {
    if a == b {
        return "equal".to_string();
    }
    let Some((tb, comps, el)) = layout_of(format) else { return "differs (format not read numerically)".to_string() };
    if a.len() % tb as usize != 0 || a.len() != b.len() {
        return "differs (not a whole number of texels)".to_string();
    }
    let mut st = Stat::default();
    compare_sub(el, tb as usize, comps as usize, a, b, w, 0, 0, &mut st);
    if st.differing == 0 {
        return "equal as numbers (bytes differ)".to_string();
    }
    format!("{:.2}% of {} texels differ, {:.2}% beyond tolerance, largest {:.6}", pct(st.differing, st.texels), st.texels, pct(st.beyond, st.texels), st.max)
}

/// Runs the comparison for `frame` and writes `<out>/gimg-compare-f<frame>.txt`. Needs the recorder idle (the frame's final submit
/// done) and no rendering instance open. Returns the file and a one-line summary.
pub fn run(plan: &ComparePlan, frame: usize, save: &Save, images: &dyn ImageStore, rec: &mut VkRecorder, unrun: &Unrun) -> Result<(PathBuf, String), String> {
    let empty = BTreeMap::new();
    let notes = unrun.notes.as_ref().unwrap_or(&empty);
    let path = plan.out.join(format!("gimg-compare-f{frame}.txt"));
    let mut txt = format!("# gimg compare, frame {frame} of {}: native image at the end of the frame against the old core's images (see the pairing line)\n", save.dir.file_name().and_then(|n| n.to_str()).unwrap_or(""));
    let Some(Some(meta)) = save.meta.gimg.get(frame) else {
        txt.push_str("the save holds no gimg for this frame\n");
        std::fs::write(&path, &txt).map_err(|e| format!("{}: {e}", path.display()))?;
        return Ok((path, "no gimg for the frame".to_string()));
    };
    let next = save.meta.gimg.get(frame + 1).and_then(|m| m.as_ref());
    let gpath = save.dir.join(format!("gimg-{frame}.bin"));
    let mut file = std::fs::File::open(&gpath).map_err(|e| format!("{}: {e}", gpath.display()))?;
    let npath = save.dir.join(format!("gimg-{}.bin", frame + 1));
    let mut nfile = match next {
        Some(_) => Some(std::fs::File::open(&npath).map_err(|e| format!("{}: {e}", npath.display()))?),
        None => None,
    };
    // The CPU's writes from the hold of frame N to the take after it: read once, only when there is a next frame to pair with.
    let cpuw = next.map(|_| cpuw_of(save, frame));
    let mut rows: Vec<Row> = Vec::new();
    let mut by_base: BTreeMap<u64, String> = BTreeMap::new();
    let mut counts: BTreeMap<String, u64> = BTreeMap::new();
    let mut max_shown = 0usize;
    for (k, r) in meta.recs.iter().enumerate() {
        let saved_format = vk::Format::from_raw(r.vkformat);
        let facts = images.compare_facts(r.base);
        let extent = format!("{}x{} l{} a{}{}", r.width, r.height, r.levels, r.layers, if r.depth > 1 { format!(" d{}", r.depth) } else { String::new() });
        let mut row = Row { base: r.base, saved_format, native_format: facts.as_ref().map(|f| f.format), extent, writers: facts.as_ref().map(|f| f.writers.clone()).unwrap_or_default(), last: None, status: String::new(), short: String::new(), refer: String::new(), refused: facts.as_ref().is_some_and(|f| f.refused_writer), change: String::new() };
        row.last = last_writer(&row.writers, notes);
        let written = !row.writers.is_empty();
        // The pairing: the next frame's record of a written image; the frame's own start otherwise (and for a written image with no next record, as a hint).
        let pair = next_record(next, frame, r);
        let this = read_saved(&mut file, &gpath, k, r)?;
        let next_bytes = match (&pair, nfile.as_mut()) {
            (Ok(n), Some(f)) => Some(read_saved(f, &npath, k, n)?),
            _ => None,
        };
        let reference: &[u8] = match (&next_bytes, written) {
            (Some(nb), true) => nb,
            _ => &this,
        };
        let hint = written && next_bytes.is_none();
        row.refer = match (&pair, written) {
            (Ok(_), true) => format!("ref gimg-{}", frame + 1),
            (Ok(_), false) => format!("ref gimg-{frame}"),
            (Err(why), true) => format!("ref gimg-{frame} (hint, no next-frame reference: {why})"),
            (Err(_), false) => format!("ref gimg-{frame}"),
        };
        row.change = match &next_bytes {
            Some(nb) => format!("old core gimg-{frame} to gimg-{}: {}", frame + 1, change_text(saved_format, &this, nb, r.width)),
            None => match &pair {
                Err(why) => format!("old core change n/a ({why})"),
                Ok(_) => "old core change n/a".to_string(),
            },
        };
        if !written {
            if let (Some(nb), Some(cw)) = (&next_bytes, &cpuw) {
                if this != *nb {
                    let hit = match (cw, facts.as_ref().and_then(|f| f.guest_range)) {
                        (Ok((p, _)), Some((b, n))) => Some(range_hits_pages(p, b, n)),
                        _ => None,
                    };
                    let failed = matches!(cw, Ok((_, f)) if *f > 0);
                    row.change.push_str(match (cw, hit) {
                        (Err(_), _) => "; cpu_written_unknown (no cpuw list)",
                        (_, None) => "; cpu_written_unknown (no native image or guest range)",
                        (_, Some(true)) => "; cpu_written_between_frames",
                        (_, Some(false)) if failed => "; cpu_written_unknown (no listed page in its range, and the list is incomplete: failed takes)",
                        (_, Some(false)) => "; no cpu write listed in its guest range",
                    });
                }
            }
        }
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
            let saved = reference;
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
            } else if st.beyond == 0 {
                // Every differing texel is inside the tolerance (one stored unit, or 1% / 1/255 of a float): the same picture to the eye.
                format!("close{note}{part} {:.2}% of {} texels differ, none beyond the tolerance, largest {:.6}; saved_zero {:.1}% native_zero {:.1}%", pct(st.differing, st.texels), st.texels, st.max, pct(st.saved_zero, st.texels), pct(st.native_zero, st.texels))
            } else {
                let first = st.first_beyond.as_ref().map_or(String::new(), |(l, y, x, yy, a, b)| format!(" first beyond l{l} a{y} ({x},{yy}) saved {} native {}", fmt_v(a), fmt_v(b)));
                let bbox = st.bbox.map_or(String::new(), |(x0, y0, x1, y1)| format!("; beyond box l0 ({x0},{y0})-({x1},{y1})"));
                // Which layers or levels carry the difference (an image of many layers: the first six that differ beyond the tolerance).
                let subs: Vec<String> = if st.per_sub.len() > 1 {
                    st.per_sub.iter().filter(|(_, v)| v.0 > 0).take(6).map(|((l, y), v)| format!("l{l}a{y}:{:.0}%", pct(v.0, v.1))).collect()
                } else {
                    Vec::new()
                };
                let nsubs = st.per_sub.values().filter(|v| v.0 > 0).count();
                let subs = if subs.is_empty() { String::new() } else { format!("; {nsubs} of {} subimages beyond: {}", st.per_sub.len(), subs.join(" ")) };
                format!(
                    "differs{note}{part} {:.2}% of {} texels differ, {:.2}% beyond tolerance, largest {:.6}; saved_zero {:.1}% native_zero {:.1}%;{first}{bbox}{subs}",
                    pct(st.differing, st.texels),
                    st.texels,
                    pct(st.beyond, st.texels),
                    st.max,
                    pct(st.saved_zero, st.texels),
                    pct(st.native_zero, st.texels)
                )
            })
        })()?;
        let word = status.split_whitespace().next().unwrap_or("");
        row.short = if hint { format!("hint_{word}") } else { word.to_string() };
        let wtag = if written { "written" } else { "unwritten" };
        *counts.entry(format!("{wtag}:{}", row.short)).or_default() += 1;
        row.status = status;
        by_base.insert(r.base, format!("{} {}", wtag, row.short));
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
    let n1 = frame + 1;
    let pairing = if next.is_some() {
        format!("# pairing: a written image (writers >= 1) is compared with gimg-{n1} (the old core at the start of frame {n1}, what frame {frame} left), same base, format and extent; an unwritten image with gimg-{frame}, and its row says whether gimg-{frame} and gimg-{n1} are equal and whether the CPU wrote pages of its range between (cpuw-{frame}); a written image with no gimg-{n1} record is a hint (counted hint_*)")
    } else {
        format!("# pairing: the save has no frame {n1}: no next-frame reference; every image is compared with gimg-{frame} (the old core at the start of frame {frame}); a written image is then a hint (counted hint_*), not a check; an unwritten image must match")
    };
    let _ = writeln!(txt, "{pairing}");
    let _ = writeln!(txt, "# {} saved images; {}", rows.len(), counts.iter().map(|(k, v)| format!("{k} {v}")).collect::<Vec<_>>().join(", "));
    txt.push_str("# row: base | saved format | native format | extent (saved) | writers this frame (n, last) | reference | status | the old core's own change of the image between the two frames\n");
    for r in &rows {
        let w = match r.last {
            None => "writers none".to_string(),
            Some(c) => format!("writers {} last {}", r.writers.len(), cmd_text(c, notes)),
        };
        let refused = if r.refused { " | refused_writer yes (a refused or skipped writer is not followed by a recorded write)" } else { "" };
        let _ = writeln!(txt, "{:#x} | {:?} | {} | {} | {} | {} | {}{} | {}", r.base, r.saved_format, r.native_format.map_or("-".to_string(), |f| format!("{f:?}")), r.extent, w, r.refer, r.status, refused, r.change);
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
    // The frontier: in walk order, each checked image (written, with a next-frame reference) whose contents differ, with the images its
    // last writer read and whether each of them matches (an image the frame did not write and the save has no row for is a texture
    // from memory). A row whose reads all match is where the first wrong output starts: the cause is that command.
    txt.push_str("
# frontier: checked written images that differ, in walk order, with the last writer's reads (ok = matches the saved reference or a texture from memory; BAD = differs, hint only, or no native image)
");
    let ok_read = |base: u64| -> (bool, String) {
        if let Some(s) = by_base.get(&base) {
            return (s.ends_with(" match") || s.ends_with(" close"), format!("{base:#x} {s}"));
        }
        match images.compare_facts(base) {
            None => (false, format!("{base:#x} no native image")),
            Some(f) if f.writers.is_empty() => (true, format!("{base:#x} texture from memory")),
            Some(f) => (false, format!("{base:#x} transient (written by {}, no reference)", f.writers.len())),
        }
    };
    for r in &rows {
        if r.writers.is_empty() || r.short != "differs" {
            continue;
        }
        let Some(c) = r.last else { continue };
        let mut bad = Vec::new();
        let mut ok = 0usize;
        for b in reads.get(&c).into_iter().flatten() {
            let (good, text) = ok_read(*b);
            if good { ok += 1 } else { bad.push(text) }
        }
        let verdict = match (bad.is_empty(), r.refused) {
            (true, false) => "INPUTS_OK: first wrong output",
            (true, true) => "INPUTS_OK, but a refused or skipped writer follows: the refusal explains it",
            (false, _) => "inputs not all ok",
        };
        let _ = writeln!(txt, "{:#x} {:?} {} | {} | {verdict} | reads ok {ok}, not ok {}: {}", r.base, r.saved_format, r.extent, cmd_text(c, notes), bad.len(), bad.join("; "));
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
    fn page_ranges() {
        let pages = [0x1000u64, 0x5000, 0x9000];
        assert!(range_hits_pages(&pages, 0x1000, 1));
        assert!(range_hits_pages(&pages, 0x0f00, 0x200), "a range that starts in the page before and ends inside the listed one");
        assert!(!range_hits_pages(&pages, 0x2000, 0x3000), "pages 0x2000..0x4fff hold none");
        assert!(range_hits_pages(&pages, 0x2000, 0x3001), "the last byte is in 0x5000");
        assert!(!range_hits_pages(&pages, 0x9001, 0), "an empty range");
        assert!(!range_hits_pages(&[], 0, 1 << 20));
    }

    #[test]
    fn change_between_frames() {
        let a: Vec<u8> = [0x3c00u16, 0x3800].iter().flat_map(|v| v.to_le_bytes()).collect();
        let b: Vec<u8> = [0x3c00u16, 0x3400].iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(change_text(vk::Format::R16_SFLOAT, &a, &a, 2), "equal");
        assert!(change_text(vk::Format::R16_SFLOAT, &a, &b, 2).starts_with("50.00% of 2 texels differ, 50.00% beyond tolerance"));
        assert!(change_text(vk::Format::BC1_RGB_UNORM_BLOCK, &a, &b, 2).contains("format not read"));
    }

    #[test]
    fn next_record_pairs_same_shape_only() {
        use super::super::savefmt::{GimgMeta, GimgRec};
        let rec = |base, fmt, w| GimgRec { base, vkformat: fmt, width: w, height: 4, layers: 1, depth: 1, levels: 1, offset: 0, bytes: 64, fnv: 0, from: None };
        let r = rec(0x1000, 37, 4);
        let m = GimgMeta { bytes: 128, recs: vec![rec(0x1000, 37, 4), rec(0x2000, 37, 4)] };
        assert!(next_record(Some(&m), 3, &r).is_ok());
        assert!(next_record(Some(&m), 3, &rec(0x3000, 37, 4)).unwrap_err().contains("no record of this base"));
        assert!(next_record(Some(&m), 3, &rec(0x1000, 38, 4)).unwrap_err().contains("holds it as"));
        assert!(next_record(None, 3, &r).unwrap_err().contains("no gimg for frame 4"));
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
        assert_eq!(st.first_beyond.as_ref().map(|f| (f.2, f.3)), Some((1, 0)));
        // A match and a zero count.
        let z = [0u8; 4];
        let mut st = Stat::default();
        compare_sub(El::U8, 4, 4, &z, &z, 1, 0, 0, &mut st);
        assert_eq!((st.differing, st.saved_zero, st.native_zero), (0, 1, 1));
    }
}
