//! The saved-capture count of the vertex stage's viewport and output states (covpa2v3): at every draw of every frame of the saves named by `DS_SAVES` (folders
//! separated by `;`), how many draws carry the kill flag, a viewport index output, a window-space or mirrored transform, a zero scale and the conservative modes, and
//! the combinations the third pass names. Research only (read only; it walks each frame's commands on the file host as the census does, with no memory mapping:
//! registers come from the commands), run by hand with `DS_SAVES` set (a no-op without it).

use super::*;
use std::collections::BTreeMap;

struct Count {
    shared: Arc<Mutex<BTreeMap<&'static str, u64>>>,
}

fn bump(m: &mut BTreeMap<&'static str, u64>, k: &'static str) {
    *m.entry(k).or_default() += 1;
}

impl CommandHook for Count {
    fn command(&mut self, c: &CommandCtx) {
        let (kind, _) = kind_of(c.opcode);
        if kind == "dispatch" || kind == "other" {
            return;
        }
        let r = c.regs;
        let mut m = self.shared.lock();
        bump(&mut m, "draws");
        let (vs_out, vte, clip) = (raw_ctx(r, 0x2881C), raw_ctx(r, 0x28818), raw_ctx(r, 0x28810));
        if [vs_out, vte, clip].contains(&UNSET) {
            bump(&mut m, "draws_with_an_unset_word");
            return;
        }
        let kill = vs_out >> 20 & 1 != 0;
        let by_index = super::super::drawstate::vs_out_viewports(vs_out);
        let formats = vte & 0x300 != 0 || vte & 0x400 == 0;
        let w0_clear = vte & 0x400 == 0;
        let xy_or_z = vte & 0x300 != 0;
        let n = if by_index { 16 } else { 1 };
        let (mut zero, mut mirrored) = (false, false);
        for k in 0..n {
            let words = super::super::drawstate::viewport_words(r, k);
            if k > 0 && super::super::drawstate::viewport_unprogrammed(words) {
                continue;
            }
            let eff = super::super::pastate::effective_words(vte, words).map(f32::from_bits);
            zero |= eff[0] == 0.0 || eff[2] == 0.0;
            mirrored |= eff[0] < 0.0;
        }
        let cons = super::super::pastate::conservative(r);
        use super::super::pastate::Conservative as C;
        if kill {
            bump(&mut m, "kill_flag");
        }
        if by_index {
            bump(&mut m, "viewport_index_output");
        }
        if vs_out >> 19 & 1 != 0 && !by_index {
            bump(&mut m, "viewport_index_bit_without_misc_vector");
        }
        if xy_or_z {
            bump(&mut m, "window_space_xy_or_z_format");
        }
        if w0_clear {
            bump(&mut m, "w0_format_clear");
        }
        if mirrored {
            bump(&mut m, "negative_x_scale_in_use");
        }
        if zero {
            bump(&mut m, "zero_scale_in_use");
        }
        match cons {
            Ok(C::Over) => bump(&mut m, "conservative_over"),
            Ok(C::Under) => bump(&mut m, "conservative_under"),
            Ok(C::Off) => {}
            Err(_) => bump(&mut m, "conservative_word_unsourced"),
        }
        if zero && matches!(cons, Ok(C::Over)) {
            bump(&mut m, "zero_scale_with_overestimate");
        }
        if zero && matches!(cons, Ok(C::Under)) {
            bump(&mut m, "zero_scale_with_underestimate");
        }
        if by_index && (formats || mirrored || zero) {
            bump(&mut m, "viewport_index_with_window_space_mirrored_or_zero_scale");
        }
        if by_index && (formats || mirrored) {
            bump(&mut m, "viewport_index_with_window_space_or_mirrored");
        }
        let _ = clip;
    }
}

/// Runs only where `DS_SAVES` names the saves (a no-op everywhere else), so a lane's one test run can carry it.
#[test]
fn covpa2v3_register_census_of_saves() {
    let Ok(dirs) = std::env::var("DS_SAVES") else { return };
    for dir in dirs.split(';').filter(|d| !d.is_empty()) {
        let save = Arc::new(Save::open(Path::new(dir)).expect("the save opens"));
        let total = Arc::new(Mutex::new(BTreeMap::<&'static str, u64>::new()));
        for frame in 0..save.meta.frames {
            let host = Arc::new(FileHost::new(save.clone(), frame).expect("host"));
            host.reset(frame).expect("reset");
            let records = save.records(frame).expect("records");
            let seeds = save.regs(frame).expect("regs");
            let seeds = seeds.unwrap_or_default();
            let mirror: Arc<dyn Host> = Arc::new(MirrorHost { inner: host.clone() });
            let h2 = host.clone();
            let book = Arc::new(LabelBook::default());
            let mut readers: Vec<Reader> = Vec::new();
            for r in &records {
                let i = match readers.iter().position(|x| x.queue == r.queue) {
                    Some(i) => i,
                    None => {
                        let name = queue_name(r.queue);
                        let mut rd = Reader::new(&name, r.queue, r.queue != crate::gpu::GFX, mirror.clone(), book.clone());
                        rd.regs.ctx.fill(UNSET);
                        rd.regs.sh.fill(UNSET);
                        rd.regs.uc.fill(UNSET);
                        if let Some((_, seed)) = seeds.iter().find(|(q, _)| *q == r.queue) {
                            rd.seed(seed);
                        }
                        rd.hook = Some(Box::new(Count { shared: total.clone() }));
                        readers.push(rd);
                        readers.len() - 1
                    }
                };
                match r.kind {
                    trace::KIND_SUBMISSION_START => readers[i].counts.submits += 1,
                    trace::KIND_INDIRECT_BUFFER | trace::KIND_SUBMISSION_BUFFER => {
                        h2.put(r.base, &r.words);
                        if r.kind == trace::KIND_SUBMISSION_BUFFER {
                            readers[i].run(r.base, r.words.len() as u32);
                        }
                    }
                    _ => {}
                }
            }
        }
        let m = total.lock();
        println!("COVPA2V3 SAVE {dir} frames={}", save.meta.frames);
        for (k, v) in m.iter() {
            println!("COVPA2V3 SAVE {} {k}={v}", Path::new(dir).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default());
        }
    }
}
