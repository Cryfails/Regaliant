use super::reach;

// The merge with C2-W points this at keymap::armed.
pub(in crate::gpu) fn armed() -> bool {
    #[cfg(test)]
    if TRACE.with_borrow_mut(|trace| trace.as_mut().is_some_and(|trace| {
        trace.armed_checks += 1;
        true
    })) {
        return true;
    }
    crate::gpu::native_pass::packet::keymap::armed()
}

// The merge with C2-W points this at keymap::reserve.
pub(in crate::gpu) fn reserve(walk_ordinal: u32, member: u32, key: Option<reach::DrawKey>) -> bool {
    #[cfg(test)]
    if TRACE.with_borrow_mut(|trace| trace.as_mut().is_some_and(|trace| {
        trace.reservations.push((walk_ordinal, member, key, trace.cells_set));
        true
    })) {
        return true;
    }
    crate::gpu::native_pass::packet::keymap::reserve(walk_ordinal, member, key)
}

#[cfg(test)]
#[derive(Default)]
pub(in crate::gpu) struct Trace {
    pub armed_checks: usize,
    pub reservations: Vec<(u32, u32, Option<reach::DrawKey>, usize)>,
    pub cells_set: usize,
}

#[cfg(test)]
thread_local! {
    static TRACE: std::cell::RefCell<Option<Trace>> = const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(super) fn note_cell_set() {
    TRACE.with_borrow_mut(|trace| {
        if let Some(trace) = trace { trace.cells_set += 1; }
    });
}

#[cfg(test)]
pub(in crate::gpu) fn trace(f: impl FnOnce()) -> Trace {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) { TRACE.with_borrow_mut(|trace| *trace = None); }
    }

    TRACE.with_borrow_mut(|trace| {
        assert!(trace.is_none());
        *trace = Some(Trace::default());
    });
    let _reset = Reset;
    f();
    TRACE.with_borrow_mut(|trace| trace.take().unwrap())
}
