//! Event queues (kqueue-like `SceKernelEqueue`).

use super::errno::*;
use super::sce;
use crate::hle::{Registry, cstr};
use crate::{reg, sysv};
use parking_lot::{Condvar, Mutex};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

static NEXT_HANDLE: AtomicU64 = AtomicU64::new(1);
static QUEUES: Mutex<BTreeMap<u64, Arc<Equeue>>> = Mutex::new(BTreeMap::new());

pub const EVFILT_TIMER: i16 = -7;
pub const EVFILT_USER: i16 = -11;
pub const EVFILT_DISPLAY: i16 = -13;
pub const EVFILT_GRAPHICS: i16 = -14;
pub const EVFILT_HRTIMER: i16 = -15;

pub const EV_CLEAR: u16 = 0x20;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Kevent {
    pub ident: u64,
    pub filter: i16,
    pub flags: u16,
    pub fflags: u32,
    pub data: u64,
    pub udata: u64,
}

#[derive(Clone, Debug)]
struct Entry {
    ev: Kevent,
    triggered: bool,
}

pub struct Equeue {
    handle: u64,
    pub name: String,
    state: Mutex<State>,
    cv: Condvar,
}

#[derive(Default)]
struct State {
    closed: bool,
    events: Vec<Entry>,
}

impl Equeue {
    pub fn add(&self, ident: u64, filter: i16, flags: u16, udata: u64) -> bool {
        let mut state = self.state.lock();
        if state.closed {
            return false;
        }
        state.events.retain(|x| !(x.ev.ident == ident && x.ev.filter == filter));
        state.events.push(Entry { ev: Kevent { ident, filter, flags, fflags: 0, data: 0, udata }, triggered: false });
        true
    }
    pub fn remove(&self, ident: u64, filter: i16) -> bool {
        let mut state = self.state.lock();
        let n = state.events.len();
        state.events.retain(|x| !(x.ev.ident == ident && x.ev.filter == filter));
        n != state.events.len()
    }
    /// Triggers matching events; returns whether any matched.
    pub fn trigger(&self, ident: u64, filter: i16, data: Option<u64>, udata: Option<u64>) -> bool {
        let mut state = self.state.lock();
        let mut any = false;
        for x in state.events.iter_mut().filter(|x| x.ev.ident == ident && x.ev.filter == filter) {
            x.triggered = true;
            if let Some(d) = data {
                x.ev.data = d;
            }
            if let Some(u) = udata {
                x.ev.udata = u;
            }
            any = true;
        }
        drop(state);
        if any {
            crate::ginst::signal(self.handle);
            self.cv.notify_all();
        }
        any
    }
    pub fn has(&self, ident: u64, filter: i16) -> bool {
        self.state.lock().events.iter().any(|x| x.ev.ident == ident && x.ev.filter == filter)
    }
    fn wait(&self, out: &mut [Kevent], deadline: Option<Instant>) -> Result<usize, i32> {
        let _c = crate::hle::waitcensus::scope(crate::gpu::flightrec::GK_EQUEUE, || format!("equeue '{}'", self.name), deadline.map_or(0, |d| d.saturating_duration_since(Instant::now()).as_micros() as u64));
        let mut state = self.state.lock();
        let mut _w = None;
        let mut expired = false;
        loop {
            if state.closed {
                return Err(EBADF);
            }
            let mut n = 0;
            for x in state.events.iter_mut() {
                if n == out.len() {
                    break;
                }
                if x.triggered {
                    out[n] = x.ev;
                    n += 1;
                    x.triggered = false;
                }
            }
            if n > 0 {
                return Ok(n);
            }
            if expired {
                crate::ginst::note_timeout();
                return Err(ETIMEDOUT);
            }
            if _w.is_none() {
                _w = Some(crate::thread::waiting(if deadline.is_some() { "equeue (timed)" } else { "equeue" }, self.handle, Some(equeue_detail)));
            }
            match deadline {
                Some(d) => expired = self.cv.wait_until(&mut state, d).timed_out(),
                None => self.cv.wait(&mut state),
            }
        }
    }
}

fn equeue_detail(handle: u64) -> String {
    let Some(q) = QUEUES.try_lock().and_then(|queues| queues.get(&handle).cloned()) else {
        return String::new();
    };
    match q.state.try_lock() {
        Some(state) => {
            let evs: Vec<String> = state.events.iter().take(8).map(|x| format!("({},{})", x.ev.ident, x.ev.filter)).collect();
            format!("'{}' {} event(s) {}", q.name, state.events.len(), evs.join(" "))
        }
        None => format!("'{}'", q.name),
    }
}

pub fn from_handle(handle: u64) -> Option<Arc<Equeue>> {
    QUEUES.lock().get(&handle).cloned()
}

fn create(name: String) -> u64 {
    let handle = NEXT_HANDLE.fetch_add(1, Ordering::Relaxed);
    QUEUES.lock().insert(handle, Arc::new(Equeue { handle, name, state: Mutex::new(State::default()), cv: Condvar::new() }));
    handle
}

fn close(handle: u64) -> bool {
    let mut queues = QUEUES.lock();
    let Some(q) = queues.remove(&handle) else {
        return false;
    };
    {
        let mut state = q.state.lock();
        state.closed = true;
        state.events.clear();
    }
    drop(queues);
    q.cv.notify_all();
    crate::hle::libs::agcdriver::forget_eq(handle);
    true
}

sysv! {
    fn sceKernelCreateEqueue(out: *mut u64, name: *const u8) -> i32 {
        if out.is_null() { return sce(EINVAL); }
        let name = cstr(name);
        *out = create(name.to_string());
        crate::debug!("equeue '{}' created {:#x}", name, *out);
        0
    }
    fn sceKernelDeleteEqueue(h: u64) -> i32 { if close(h) { 0 } else { sce(EBADF) } }
    fn sceKernelWaitEqueue(h: u64, ev: *mut Kevent, num: i32, out: *mut i32, timeout: *const u32) -> i32 {
        let Some(q) = from_handle(h) else { return sce(EBADF) };
        if ev.is_null() || num < 1 { return sce(EINVAL); }
        let deadline = if timeout.is_null() { None } else { Some(Instant::now() + Duration::from_micros(*timeout as u64)) };
        let buf = std::slice::from_raw_parts_mut(ev, num as usize);
        match q.wait(buf, deadline) {
            Ok(n) => {
                if !out.is_null() { *out = n as i32; }
                0
            }
            Err(error) => {
                if !out.is_null() { *out = 0; }
                if error == ETIMEDOUT {
                    super::note_timeout("equeue", h, &q.name, if timeout.is_null() { 0 } else { *timeout as u64 });
                }
                sce(error)
            }
        }
    }
    fn sceKernelAddUserEvent(h: u64, id: i32) -> i32 {
        let Some(q) = from_handle(h) else { return sce(EBADF) };
        if q.add(id as u64, EVFILT_USER, 0, 0) { 0 } else { sce(EBADF) }
    }
    fn sceKernelAddUserEventEdge(h: u64, id: i32) -> i32 {
        let Some(q) = from_handle(h) else { return sce(EBADF) };
        if q.add(id as u64, EVFILT_USER, EV_CLEAR, 0) { 0 } else { sce(EBADF) }
    }
    fn sceKernelTriggerUserEvent(h: u64, id: i32, udata: u64) -> i32 {
        let Some(q) = from_handle(h) else { return sce(EBADF) };
        if q.trigger(id as u64, EVFILT_USER, None, Some(udata)) { 0 } else { sce(ENOENT) }
    }
    fn sceKernelDeleteUserEvent(h: u64, id: i32) -> i32 {
        let Some(q) = from_handle(h) else { return sce(EBADF) };
        if q.remove(id as u64, EVFILT_USER) { 0 } else { sce(ENOENT) }
    }
    fn sceKernelGetEventId(ev: *const Kevent) -> u64 { (*ev).ident }
    fn sceKernelGetEventFilter(ev: *const Kevent) -> i32 { (*ev).filter as i32 }
    fn sceKernelGetEventData(ev: *const Kevent) -> u64 { (*ev).data }
    fn sceKernelGetEventUserData(ev: *const Kevent) -> u64 { (*ev).udata }
    fn sceKernelGetEventFflags(ev: *const Kevent) -> u32 { (*ev).fflags }
    fn sceKernelGetEventError(ev: *const Kevent) -> i32 { 0 }
}

pub fn register(r: &mut Registry) {
    reg!(r, "libkernel", [
        sceKernelCreateEqueue, sceKernelDeleteEqueue, sceKernelWaitEqueue, sceKernelAddUserEvent,
        sceKernelAddUserEventEdge, sceKernelTriggerUserEvent, sceKernelDeleteUserEvent, sceKernelGetEventId,
        sceKernelGetEventFilter, sceKernelGetEventData, sceKernelGetEventUserData, sceKernelGetEventFflags,
        sceKernelGetEventError,
    ]);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equeue_close_releases_a_wait_and_invalidates_its_handle() {
        let handle = create("close-test".into());
        let queue = from_handle(handle).unwrap();
        assert!(queue.add(4, EVFILT_USER, EV_CLEAR, 3));
        let waiter = Arc::clone(&queue);
        let (send, result) = std::sync::mpsc::channel();
        let thread = std::thread::spawn(move || {
            let mut events = [Kevent::default()];
            let deadline = Instant::now() + Duration::from_secs(3);
            send.send(waiter.wait(&mut events, Some(deadline))).unwrap();
        });
        assert!(close(handle));
        assert_eq!(result.recv_timeout(Duration::from_secs(2)).unwrap(), Err(EBADF));
        thread.join().unwrap();
        assert!(from_handle(handle).is_none());
        assert!(!close(handle));
        assert!(!queue.add(5, EVFILT_USER, EV_CLEAR, 0));
        assert!(!queue.trigger(4, EVFILT_USER, None, None));
    }

    #[test]
    fn equeue_open_preserves_event_delivery_and_empty_poll() {
        let handle = create("deliver-test".into());
        let queue = from_handle(handle).unwrap();
        assert!(queue.add(9, EVFILT_GRAPHICS, EV_CLEAR, 5));
        assert!(queue.trigger(9, EVFILT_GRAPHICS, Some(17), None));
        let mut events = [Kevent::default()];
        assert_eq!(queue.wait(&mut events, Some(Instant::now())), Ok(1));
        assert_eq!((events[0].ident, events[0].data, events[0].udata), (9, 17, 5));
        assert_eq!(queue.wait(&mut events, Some(Instant::now())), Err(ETIMEDOUT));
        assert!(close(handle));
    }
}
