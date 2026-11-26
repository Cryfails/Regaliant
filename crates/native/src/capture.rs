//! Main's frame captures (`DS_CAPTURE`, DIAGNOSTICS.md) read back: each
//! command's programs and user data, the scalar loads and descriptors the
//! translated executor read for it, and guest memory rebuilt from those
//! reads (the words at the addresses they came from). The programs' code is
//! in the capture's `shaders/<address>.bin`.
//!
//! Lines read (indentation dropped):
//! - `draw #N [queue] ...` / `dispatch #N [queue] ...` start a command;
//! - `cs|es|ps 0x<addr> rsrc1 0x.. rsrc2 0x.. user[N] <words>`;
//! - `[<stage> ]<n>: V# 0x<base> stride S records R format F dst_sel 0xD oob O r|w [@0x<addr>]`,
//!   `T# ... [@0x<addr>] [<8 words>]`, `S# <4 words> [@0x<addr>]`, `global 0x<base> ... [@0x<addr>]`;
//! - `<stage> load <chain> + 0x<off>: <words>` (floats annotated in parentheses).

use std::collections::HashMap;

#[derive(Clone, Debug, Default)]
pub struct Stage {
    pub kind: String,
    pub addr: u64,
    pub rsrc2: u32,
    pub user: Vec<u32>,
}

#[derive(Clone, Debug, Default)]
pub struct CmdRec {
    pub draw: bool,
    pub queue: String,
    pub head: String,
    pub stages: Vec<Stage>,
    /// (stage kind, chain text, offset, words).
    pub loads: Vec<(String, String, u32, Vec<u32>)>,
    /// (stage kind, descriptor words, the address it was read from).
    pub descriptors: Vec<(String, Vec<u32>, Option<u64>)>,
}

/// A capture: its commands and the guest memory their reads saw.
#[derive(Default)]
pub struct Capture {
    pub commands: Vec<CmdRec>,
    pub memory: HashMap<u64, u32>,
    /// Loads whose address could not be worked out.
    pub unplaced_loads: usize,
}

fn hex(s: &str) -> Option<u64> {
    u64::from_str_radix(s.trim_start_matches("0x"), 16).ok()
}

fn words(s: &str) -> Vec<u32> {
    s.split_whitespace().filter_map(|w| u32::from_str_radix(w.split('(').next().unwrap_or(""), 16).ok()).collect()
}

/// A chain of the analysis' printed form: `User(n)`, `Pc(n)`, `Mem(<chain>, <offset>)`.
#[derive(Clone, Debug, PartialEq)]
enum Chain {
    User(usize),
    Pc(u64),
    Mem(Box<Chain>, u64),
}

fn parse_chain(s: &str) -> Option<Chain> {
    let s = s.trim();
    if let Some(r) = s.strip_prefix("User(").and_then(|r| r.strip_suffix(')')) {
        return r.parse().ok().map(Chain::User);
    }
    if let Some(r) = s.strip_prefix("Pc(").and_then(|r| r.strip_suffix(')')) {
        return r.parse().ok().map(Chain::Pc);
    }
    let r = s.strip_prefix("Mem(")?.strip_suffix(')')?;
    let k = r.rfind(',')?;
    Some(Chain::Mem(Box::new(parse_chain(&r[..k])?), r[k + 1..].trim().parse().ok()?))
}

fn eval(c: &Chain, user: &[u32], mem: &HashMap<u64, u32>) -> Option<u64> {
    match c {
        Chain::User(i) => Some((*user.get(*i)? as u64 | ((*user.get(*i + 1)? as u64) << 32)) & ((1 << 48) - 1)),
        Chain::Pc(_) => None,
        Chain::Mem(inner, off) => {
            let a = eval(inner, user, mem)? + off;
            Some((*mem.get(&a)? as u64 | ((*mem.get(&(a + 4))? as u64) << 32)) & ((1 << 48) - 1))
        }
    }
}

/// A V# from the capture's fields (the bits the record writer reads).
fn vsharp_words(rest: &str) -> Option<Vec<u32>> {
    let f: Vec<&str> = rest.split_whitespace().collect();
    let base = hex(f.first()?)?;
    let field = |name: &str| f.iter().position(|&x| x == name).and_then(|k| f.get(k + 1)).copied();
    let stride: u32 = field("stride")?.parse().ok()?;
    let records: u32 = field("records")?.parse().ok()?;
    let format: u32 = field("format")?.parse().ok()?;
    let dst = hex(field("dst_sel")?)? as u32;
    let oob: u32 = field("oob")?.parse().ok()?;
    Some(vec![base as u32, ((base >> 32) as u32 & 0xFFFF) | (stride << 16), records, dst | (format << 12) | (oob << 28)])
}

pub fn read(text: &str) -> Capture {
    let mut cap = Capture::default();
    for line in text.lines() {
        let t = line.trim();
        if t.starts_with("draw #") || t.starts_with("dispatch #") {
            let q = t.find('[').and_then(|a| t[a + 1..].find(']').map(|b| t[a + 1..a + 1 + b].to_string())).unwrap_or_default();
            cap.commands.push(CmdRec { draw: t.starts_with("draw"), queue: q, head: t.chars().take(120).collect(), ..Default::default() });
            continue;
        }
        let Some(cmd) = cap.commands.last_mut() else { continue };
        let mut it = t.splitn(2, ' ');
        let first = it.next().unwrap_or("");
        let rest = it.next().unwrap_or("");
        // A stage's program and user data.
        if matches!(first, "cs" | "es" | "ps" | "gs" | "hs" | "ls") && rest.starts_with("0x") {
            let f: Vec<&str> = rest.split_whitespace().collect();
            let addr = hex(f[0]).unwrap_or(0);
            let rsrc2 = f.iter().position(|&x| x == "rsrc2").and_then(|k| f.get(k + 1)).and_then(|v| hex(v)).unwrap_or(0) as u32;
            let user = match rest.find("user[") {
                Some(k) => words(rest[k..].split_once(']').map(|x| x.1).unwrap_or("")),
                None => Vec::new(),
            };
            cmd.stages.push(Stage { kind: first.to_string(), addr, rsrc2, user });
            continue;
        }
        // Loads.
        let (stage, body) = if matches!(first, "cs" | "es" | "ps" | "gs" | "hs" | "ls") { (first, rest) } else { ("cs", t) };
        if let Some(l) = body.strip_prefix("load ") {
            if let Some((chain, after)) = l.split_once(" + 0x") {
                if let Some((off, data)) = after.split_once(':') {
                    cmd.loads.push((stage.to_string(), chain.to_string(), u32::from_str_radix(off, 16).unwrap_or(0), words(data)));
                }
            }
            continue;
        }
        // Descriptors: `<n>: V# ...`.
        if let Some((n, d)) = body.split_once(": ") {
            if n.chars().all(|c| c.is_ascii_digit()) && !n.is_empty() {
                let at = d.find('@').and_then(|k| hex(d[k + 1..].split_whitespace().next().unwrap_or("")));
                let w = if let Some(r) = d.strip_prefix("V# ") {
                    vsharp_words(r)
                } else if d.starts_with("T# ") {
                    d.rfind('[').map(|k| words(d[k + 1..].trim_end_matches(']')))
                } else if let Some(r) = d.strip_prefix("S# ") {
                    Some(words(r.split('@').next().unwrap_or("")).into_iter().take(4).collect())
                } else if let Some(r) = d.strip_prefix("global ") {
                    hex(r.split_whitespace().next().unwrap_or("")).map(|b| vec![b as u32, (b >> 32) as u32])
                } else {
                    None
                };
                if let Some(w) = w {
                    if let Some(a) = at {
                        for (k, &x) in w.iter().enumerate() {
                            cap.memory.insert(a + 4 * k as u64, x);
                        }
                    }
                    cmd.descriptors.push((stage.to_string(), w, at));
                }
            }
        }
    }
    // Memory from the loads: chains resolve through earlier loads' words.
    for ci in 0..cap.commands.len() {
        let mut pending: Vec<usize> = (0..cap.commands[ci].loads.len()).collect();
        loop {
            let before = pending.len();
            pending.retain(|&li| {
                let c = &cap.commands[ci];
                let (stage, chain, off, ws) = &c.loads[li];
                let user = c.stages.iter().find(|s| &s.kind == stage).map(|s| s.user.as_slice()).unwrap_or(&[]);
                let Some(ch) = parse_chain(chain) else { return false };
                match eval(&ch, user, &cap.memory) {
                    Some(base) => {
                        for (k, &x) in ws.iter().enumerate() {
                            cap.memory.insert(base + *off as u64 + 4 * k as u64, x);
                        }
                        false
                    }
                    None => true,
                }
            });
            if pending.len() == before {
                cap.unplaced_loads += pending.len();
                break;
            }
            if pending.is_empty() {
                break;
            }
        }
    }
    cap
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_commands_loads_and_descriptors() {
        let text = "draw #1 [gpu-gfx] indirect draw\n    es 0x145f2ede00 rsrc1 0x622c00c4 rsrc2 0x00030006 user[3] 99db7480 00000013 000000cc\n      es 0: V# 0x1398883870 stride 160 records 3867 format 5 dst_sel 0x204 oob 0 r @0x100fa16030\n      es load User(0) + 0x10: 0fa16020 00000010\n      es load Mem(User(0), 16) + 0x10: 98883870 00a00013 00000f1b 00005204\n";
        let c = read(text);
        assert_eq!(c.commands.len(), 1);
        assert_eq!(c.commands[0].stages[0].user, vec![0x99db7480, 0x13, 0xcc]);
        assert_eq!(c.unplaced_loads, 0);
        // The pointer at user(0) + 0x10, and the words behind it.
        assert_eq!(c.memory.get(&0x13_99db_7490), Some(&0x0fa1_6020));
        assert_eq!(c.memory.get(&(0x10_0fa1_6020 + 0x10)), Some(&0x9888_3870));
        assert_eq!(c.commands[0].descriptors[0].1, vec![0x9888_3870, 0x13 | (160 << 16), 3867, 0x204 | (5 << 12)]);
    }
}
