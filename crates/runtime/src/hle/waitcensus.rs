//! `DS_WAIT_CENSUS=1` (diagnosis): the title's sleeps, event-queue waits and
//! flip-status polls by thread and kind (control command `waits`: counts, the
//! requested and the measured time), to find what a thread waits on between
//! frames.

use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::OnceLock;

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_WAIT_CENSUS").ok().as_deref() == Some("1"))
}

/// (thread, kind, argument bucket) -> [calls, measured ns].
static M: Mutex<Option<HashMap<(String, String, u64), [u64; 2]>>> = Mutex::new(None);

/// A wait of `kind` with its argument (a sleep's or a timeout's microseconds;
/// 0: none) that took `ns`.
pub fn note(kind: &str, arg: u64, ns: u64) {
    // Threads that differ in a number are one row (the job workers).
    let thread: String = crate::log::thread_name().chars().map(|c| if c.is_ascii_digit() { '#' } else { c }).collect();
    // Arguments by power of two above 16 us.
    let bucket = if arg <= 16 { arg } else { arg.next_power_of_two() };
    let mut g = M.lock();
    let e = g.get_or_insert_with(HashMap::new).entry((thread, kind.to_string(), bucket)).or_default();
    e[0] += 1;
    e[1] += ns;
}

/// The census since the last report, largest measured time first.
pub fn report() -> String {
    let m = M.lock().take().unwrap_or_default();
    let mut v: Vec<_> = m.into_iter().collect();
    v.sort_by(|a, b| b.1[1].cmp(&a.1[1]).then(b.1[0].cmp(&a.1[0])));
    let mut s = String::from("    waits by thread and kind (`DS_WAIT_CENSUS`; argument in us, by power of two):\n");
    for ((thread, kind, arg), [n, ns]) in v.into_iter().take(40) {
        s.push_str(&format!("      {thread}: {kind} (up to {arg} us): {n} calls, {:.1} ms in all, {:.0} us each\n", ns as f64 / 1e6, ns as f64 / n.max(1) as f64 / 1e3));
    }
    s
}

/// Times a wait from here to its drop (nothing when the census is off), and
/// for the title's render and main threads as a wait of kind `fr` in the
/// flight recorder (`gpu::flightrec::GK_*`; nothing when it is off).
/// With `tune gate_inst` (test instrument inst3) bit 1 it also keeps the thread's last wait
/// (`ginst::scope_end`), with bit 2 it counts the wait by thread, kind and asked time with the
/// asked sum (`titlesleep_line`).
pub struct Scope(Option<(std::time::Instant, String, u64)>, u64, u8, bool, u64);

pub fn scope(fr: u8, kind: impl FnOnce() -> String, arg: u64) -> Scope {
    let census = on();
    let inst = crate::gpu::tune::gate_inst() & 3;
    Scope((census || inst != 0).then(|| (std::time::Instant::now(), kind(), arg)), crate::gpu::flightrec::guest_begin(), fr, census, inst)
}

/// A scope for a call the flight recorder does not count (`sceKernelSleep`, `sleep`): only the
/// instrument's (`tune gate_inst`), nothing when it is off.
pub fn scope_inst(kind: &str, arg: u64) -> Scope {
    let inst = crate::gpu::tune::gate_inst() & 3;
    Scope((inst != 0).then(|| (std::time::Instant::now(), kind.to_string(), arg)), 0, 0, false, inst)
}

impl Drop for Scope {
    fn drop(&mut self) {
        if let Some((t, kind, arg)) = self.0.take() {
            let ns = t.elapsed().as_nanos() as u64;
            if self.3 {
                note(&kind, arg, ns);
            }
            if self.4 & 2 != 0 {
                note2(&kind, arg, ns);
            }
            if self.4 & 1 != 0 {
                crate::ginst::scope_end(&kind, arg, ns);
            }
        }
        crate::gpu::flightrec::guest_end(self.1, self.2);
    }
}

/// (thread, kind, argument bucket) -> [calls, asked us, measured ns] (`tune gate_inst` bit 2).
static M2: Mutex<Option<HashMap<(String, String, u64), [u64; 3]>>> = Mutex::new(None);

fn note2(kind: &str, asked: u64, ns: u64) {
    let thread: String = crate::log::thread_name().chars().map(|c| if c.is_ascii_digit() { '#' } else { c }).collect();
    let bucket = if asked <= 16 { asked } else { asked.next_power_of_two() };
    let mut g = M2.lock();
    let e = g.get_or_insert_with(HashMap::new).entry((thread, kind.replace(' ', "_"), bucket)).or_default();
    e[0] += 1;
    e[1] += asked;
    e[2] += ns;
}

/// `std::thread::yield_now()`, counted as kind "yield" with `tune gate_inst` bit 2.
pub fn yield_now_counted() {
    if crate::ginst::on2() {
        let t = std::time::Instant::now();
        std::thread::yield_now();
        note2("yield", 0, t.elapsed().as_nanos() as u64);
    } else {
        std::thread::yield_now();
    }
}

/// The title's sleeps and waits since the last report (`tune gate_inst` bit 2), the status line:
/// by thread (digits collapsed), kind and asked time (a power of two above 16 us), per flip.
pub fn titlesleep_line(flips: u64) -> String {
    let m = M2.lock().take().unwrap_or_default();
    let mut v: Vec<_> = m.into_iter().collect();
    v.sort_by(|a, b| b.1[2].cmp(&a.1[2]).then(b.1[0].cmp(&a.1[0])).then(a.0.cmp(&b.0)));
    let f = flips.max(1) as f64;
    let mut s = format!("    titlesleep flips {flips} | ");
    for ((thread, kind, bucket), [n, asked, ns]) in v.into_iter().take(30) {
        s.push_str(&format!("{thread} {kind} {bucket} c {:.2} a {:.2} s {:.2}; ", n as f64 / f, asked as f64 / f, ns as f64 / 1e3 / f));
    }
    s.push('\n');
    s
}
