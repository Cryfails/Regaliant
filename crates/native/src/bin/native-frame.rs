//! `native-frame <capture-N.txt> [--rounds K]`: a captured frame's commands
//! through N4's record writer (docs/NATIVE-DESIGN.md order step 2's bound,
//! measured): each command's stages get their native layout and record
//! from the guest memory the capture's reads rebuild, through a registry
//! that names T#s, S#s and buffers by identity (hash lookups). Prints the
//! CPU time a command's records take, by kind, after a first round that
//! fills the caches, and what the writer could not read. Offline: no game,
//! no GPU. `--gpu-data`: data-only loads left to the GPU (not read).

use native::capture;
use native::record::{Memory, Registry, View, Writer};
use std::collections::HashMap;
use std::time::Instant;

/// The rebuilt memory as pages (one lookup a read, then copies: closer to
/// the game's direct reads of guest memory than a lookup per dword).
struct Pages {
    pages: HashMap<u64, (Box<[u32; 1024]>, Box<[u64; 16]>)>,
}
impl Pages {
    fn new(m: &HashMap<u64, u32>) -> Pages {
        let mut pages: HashMap<u64, (Box<[u32; 1024]>, Box<[u64; 16]>)> = HashMap::new();
        for (&a, &v) in m {
            let e = pages.entry(a >> 12).or_insert_with(|| (Box::new([0; 1024]), Box::new([0; 16])));
            let k = ((a & 0xFFF) >> 2) as usize;
            e.0[k] = v;
            e.1[k / 64] |= 1 << (k % 64);
        }
        Pages { pages }
    }
}
struct CapMem<'a>(&'a Pages, u64);
impl Memory for CapMem<'_> {
    fn read(&mut self, addr: u64, out: &mut [u32]) -> bool {
        let mut a = addr;
        let mut done = 0;
        while done < out.len() {
            let Some((words, present)) = self.0.pages.get(&(a >> 12)) else {
                self.1 += 1;
                return false;
            };
            let k = ((a & 0xFFF) >> 2) as usize;
            let n = (1024 - k).min(out.len() - done);
            for j in 0..n {
                if present[(k + j) / 64] & (1 << ((k + j) % 64)) == 0 {
                    self.1 += 1;
                    return false;
                }
            }
            out[done..done + n].copy_from_slice(&words[k..k + n]);
            done += n;
            a += 4 * n as u64;
        }
        true
    }
}

/// Identities by content: what a registry with memoized native objects does
/// per descriptor at least (one hash lookup).
#[derive(Default)]
struct IdRegistry {
    images: HashMap<([u32; 8], View), u32>,
    samplers: HashMap<([u32; 4], bool), u32>,
}
impl Registry for IdRegistry {
    fn image(&mut self, t: &[u32; 8], view: View) -> Result<u32, String> {
        let n = self.images.len() as u32;
        Ok(*self.images.entry((*t, view)).or_insert(n))
    }
    fn sampler(&mut self, s: &[u32; 4], compare: bool) -> Result<u32, String> {
        let n = self.samplers.len() as u32;
        Ok(*self.samplers.entry((*s, compare)).or_insert(n))
    }
    fn address(&mut self, addr: u64, _size: u64) -> Option<(u64, u64)> {
        (0x10_0000_0000..0x18_0000_0000).contains(&addr).then(|| (0xD000_0000_0000 + (addr - 0x10_0000_0000), 0x18_0000_0000 - addr))
    }
    fn zero_page(&self) -> u64 {
        0xD100_0000_0000
    }
}

struct Prog {
    plan: rdna::analysis::Plan,
    spec: rdna::translate::Spec,
    layout: rdna::translate::native::Layout,
}

fn main() {
    let mut args = std::env::args().skip(1);
    let Some(path) = args.next() else {
        eprintln!("native-frame <capture-N.txt> [--rounds K]");
        std::process::exit(2);
    };
    let mut rounds = 5usize;
    let mut gpu_data = false;
    while let Some(a) = args.next() {
        if a == "--rounds" {
            rounds = args.next().and_then(|v| v.parse().ok()).unwrap_or(5).max(2);
        } else if a == "--gpu-data" {
            gpu_data = true;
        }
    }
    let path = std::path::PathBuf::from(path);
    let text = std::fs::read_to_string(&path).expect("capture");
    let t0 = Instant::now();
    let cap = capture::read(&text);
    println!("capture: {} commands, {} memory dwords rebuilt, {} loads not placed ({:.1} s)", cap.commands.len(), cap.memory.len(), cap.unplaced_loads, t0.elapsed().as_secs_f64());
    let shaders = path.parent().unwrap_or(std::path::Path::new(".")).join("shaders");
    // The programs.
    let mut progs: HashMap<(u64, String, usize), Option<Prog>> = HashMap::new();
    let mut missing = 0usize;
    for c in &cap.commands {
        for s in &c.stages {
            let key = (s.addr, s.kind.clone(), s.user.len());
            if progs.contains_key(&key) {
                continue;
            }
            let f = shaders.join(format!("{:012x}.bin", s.addr));
            let p = std::fs::read(&f).ok().and_then(|b| {
                let words: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                let insts = rdna::decode_program(&words).ok()?;
                let (stage, base) = match s.kind.as_str() {
                    "cs" => (rdna::translate::Stage::Compute, 0),
                    "ps" => (rdna::translate::Stage::Fragment, 0),
                    _ => (rdna::translate::Stage::Vertex, 8),
                };
                let plan = rdna::analysis::analyze(&insts, s.user.len() as u16, base);
                let mut spec = native::compile::native_spec_plain(stage);
                spec.user_sgprs = s.user.len() as u16;
                spec.user_base = base;
                spec.resources = native::compile::resources_for(&insts, &plan);
                let layout = rdna::translate::native::layout(&insts, &plan, &spec).ok()?;
                Some(Prog { plan, spec, layout })
            });
            if p.is_none() {
                missing += 1;
            }
            progs.insert(key, p);
        }
    }
    println!("programs: {} distinct stages, {missing} without their code or layout", progs.len());
    // One writer per program, made once.
    let writers: HashMap<&(u64, String, usize), Writer> = progs
        .iter()
        .filter_map(|(k, p)| {
            p.as_ref().map(|p| {
                let mut w = Writer::new(&p.plan, &p.spec, &p.layout);
                w.gpu_data = gpu_data;
                (k, w)
            })
        })
        .collect();
    let pages = Pages::new(&cap.memory);
    // Rounds over the frame.
    let mut reg = IdRegistry::default();
    let mut times: Vec<Vec<u64>> = vec![Vec::new(); cap.commands.len()];
    let mut unread = 0u64;
    let mut outcome = native::record::Outcome::default();
    let mut buf = vec![0u32; 1 << 14];
    for round in 0..rounds {
        for (ci, c) in cap.commands.iter().enumerate() {
            let t = Instant::now();
            for s in &c.stages {
                let Some(w) = writers.get(&(s.addr, s.kind.clone(), s.user.len())) else { continue };
                let n = w.dwords();
                if buf.len() < n {
                    buf.resize(n, 0);
                }
                let mut mem = CapMem(&pages, 0);
                if let Ok(o) = w.write(&s.user, s.addr, &mut mem, &mut reg, &mut buf[..n]) {
                    if round == 0 {
                        outcome.read += o.read;
                        outcome.unread += o.unread;
                        outcome.unresolved += o.unresolved;
                        outcome.unplaced += o.unplaced;
                        unread += mem.1;
                    }
                }
            }
            if round > 0 {
                times[ci].push(t.elapsed().as_nanos() as u64);
            }
        }
    }
    // Per command: the median over the warm rounds.
    let mut by_kind: HashMap<String, Vec<u64>> = HashMap::new();
    for (ci, c) in cap.commands.iter().enumerate() {
        let mut v = times[ci].clone();
        v.sort_unstable();
        let m = v.get(v.len() / 2).copied().unwrap_or(0);
        let kind = if !c.draw {
            "dispatch".to_string()
        } else if c.head.contains("indirect") {
            "indirect draw".into()
        } else {
            "other draw".into()
        };
        by_kind.entry(kind).or_default().push(m);
        by_kind.entry("all".into()).or_default().push(m);
    }
    let mut kinds: Vec<_> = by_kind.into_iter().collect();
    kinds.sort_by(|a, b| a.0.cmp(&b.0));
    for (k, mut v) in kinds {
        v.sort_unstable();
        let sum: u64 = v.iter().sum();
        let q = |f: f64| v[((v.len() as f64 - 1.0) * f).round() as usize];
        println!("{k}: {} commands, record CPU a command p50 {:.2} us, p90 {:.2} us, max {:.2} us, mean {:.2} us; {:.2} ms for the frame", v.len(), q(0.5) as f64 / 1e3, q(0.9) as f64 / 1e3, q(1.0) as f64 / 1e3, sum as f64 / v.len() as f64 / 1e3, sum as f64 / 1e6);
    }
    println!(
        "first round: {} dwords read, {} reads unread ({} words missing from the rebuilt memory), {} unresolved, {} unplaced; identities: {} image views, {} samplers",
        outcome.read,
        outcome.unread,
        unread,
        outcome.unresolved,
        outcome.unplaced,
        reg.images.len(),
        reg.samplers.len()
    );
}
