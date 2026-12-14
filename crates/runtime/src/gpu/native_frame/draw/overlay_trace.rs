use super::{At, DrawCall, EmitState, Group, PassViews, Surface, color_pass};
use ash::vk;
use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::sync::{Arc, Mutex};

pub(in crate::gpu::native_frame) const ENV: &str = "RPERF_REPLAY_OVERLAY_BASE";
pub(in crate::gpu::native_frame) const LIMIT: usize = 2048;

#[derive(Debug, Default)]
struct Events {
    rows: String,
    count: usize,
    overflow: bool,
    recorded: BTreeSet<u64>,
    commands: BTreeSet<u64>,
    open: BTreeSet<usize>,
    bad_link: bool,
}

impl Events {
    fn row(&mut self, append: impl FnOnce(&mut String, usize)) -> Option<usize> {
        if self.count == LIMIT {
            self.overflow = true;
            return None;
        }
        let id = self.count;
        self.count += 1;
        append(&mut self.rows, id);
        Some(id)
    }
}

#[derive(Debug)]
pub(in crate::gpu::native_frame) struct Trace {
    pub base: u64,
    pub frame: usize,
    events: Mutex<Events>,
}

pub(super) struct Pass {
    trace: Arc<Trace>,
    id: usize,
    cb: vk::CommandBuffer,
    recording: u64,
    opening: At,
}

impl Trace {
    pub(in crate::gpu::native_frame) fn select(
        value: &std::ffi::OsStr,
        strict_compare: bool,
        frame: Option<usize>,
    ) -> Result<Arc<Self>, String> {
        let Some(frame) = frame.filter(|_| strict_compare) else {
            return Err(format!(
                "{ENV} requires strict --compare-gimg with one explicit --frame"
            ));
        };
        let base = value
            .to_str()
            .and_then(|raw| raw.strip_prefix("0x"))
            .filter(|digits| !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_hexdigit()))
            .and_then(|digits| u64::from_str_radix(digits, 16).ok())
            .filter(|base| *base != 0)
            .ok_or_else(|| {
                format!("{ENV} requires one nonzero 0x-prefixed hexadecimal color base")
            })?;
        Ok(Arc::new(Self {
            base,
            frame,
            events: Mutex::default(),
        }))
    }

    pub(super) fn has_color(&self, colors: &[Option<Surface>]) -> bool {
        colors.iter().flatten().any(|r| r.base == self.base)
    }

    pub(super) fn begin(
        self: &Arc<Self>,
        at: At,
        cb: vk::CommandBuffer,
        recording: u64,
        views: &PassViews,
        reads: &[Option<color_pass::Read>],
        resolve: Option<color_pass::Read>,
    ) -> Option<Pass> {
        let binds = |(read, entry): (
            &Option<color_pass::Read>,
            &Option<(vk::ImageView, super::ColorLoad)>,
        )| {
            (*read)
                .zip(*entry)
                .filter(|(r, (view, _))| r.surface.view == *view)
        };
        let selected = reads
            .iter()
            .zip(&views.colors)
            .filter_map(binds)
            .any(|(r, _)| r.surface.base == self.base)
            || resolve.is_some_and(|r| r.surface.base == self.base);
        if !selected {
            return None;
        }
        let mut events = self.events.lock().expect("overlay trace lock");
        let id = events.row(|out, id| {
            let _ = write!(out, "overlay event={id} begin pass={id} cmd={} recording={recording} cb={cb:?} area={:?} layers={} depth={:?} depth_load={:?}",
                command(at), views.area, views.layers, views.depth, views.depth_load);
            for (slot, (read, entry)) in reads.iter().zip(&views.colors).enumerate() {
                if let Some((read, (_, load))) = binds((read, entry)) {
                    let _ = write!(out, " color[{slot}]=({}; load={load:?}; general={}; feedback={})",
                        subresource(read), views.general[slot], views.feedback[slot]);
                } else {
                    let _ = write!(out, " color[{slot}]=unbound");
                }
            }
            if let Some(dest) = resolve {
                let mode = views.resolves.first().and_then(|entry| *entry).map(|(_, mode)| mode);
                let _ = write!(out, " resolve_color[0]_guest_slot[1]=({}; mode={mode:?})", subresource(dest));
            }
            out.push('\n');
        })?;
        events.commands.insert(at.cmd());
        events.open.insert(id);
        let selected_clear =
            reads
                .iter()
                .zip(&views.colors)
                .filter_map(binds)
                .any(|(r, (_, load))| {
                    r.surface.base == self.base && matches!(load, super::ColorLoad::Clear(_))
                });
        if selected_clear || resolve.is_some_and(|r| r.surface.base == self.base) {
            events.recorded.insert(at.cmd());
        }
        Some(Pass {
            trace: self.clone(),
            id,
            cb,
            recording,
            opening: at,
        })
    }

    pub(in crate::gpu::native_frame) fn report(
        &self,
        out: &mut String,
        writers: &[u64],
        notes_complete: bool,
        note: impl Fn(u64) -> String,
    ) {
        let events = self.events.lock().expect("overlay trace lock");
        let missing = writers
            .iter()
            .filter(|cmd| !events.recorded.contains(cmd))
            .count();
        let complete = notes_complete
            && !events.overflow
            && !events.bad_link
            && events.open.is_empty()
            && missing == 0;
        let _ = writeln!(
            out,
            "overlay command_coverage complete={complete} missing_writer_events={missing} event_limit_exceeded={} budget={LIMIT} events={} unclosed_passes={} broken_link={}",
            events.overflow,
            events.count,
            events.open.len(),
            events.bad_link
        );
        if !events.overflow {
            out.push_str(&events.rows);
            for &cmd in events.commands.iter().filter(|cmd| !writers.contains(cmd)) {
                let _ = writeln!(out, "overlay other_packet cmd={cmd:#x} note={}", note(cmd));
            }
            for cmd in writers.iter().filter(|cmd| !events.recorded.contains(cmd)) {
                let _ = writeln!(out, "overlay missing_writer_event cmd={cmd:#x}");
            }
        }
    }
}

impl Pass {
    pub(super) fn end(self, reason: &str) {
        let mut events = self.trace.events.lock().expect("overlay trace lock");
        if !events.open.remove(&self.id) {
            events.bad_link = true;
        }
        let _ = events.row(|out, id| {
            let _ = writeln!(out, "overlay event={id} end pass={} opening_cmd={} recording={} cb={:?} reason={reason}",
                self.id, command(self.opening), self.recording, self.cb);
        });
    }
}

pub(super) fn draw(
    group: Option<&Group>,
    state: Option<&EmitState>,
    at: At,
    cb: vk::CommandBuffer,
    call: DrawCall,
) {
    let Some((group, pass)) = group.and_then(|g| Some((g, g.overlay_pass.as_ref()?))) else {
        return;
    };
    let mut events = pass.trace.events.lock().expect("overlay trace lock");
    let same_recording =
        (pass.cb, pass.recording) == (cb, group.rec) && events.open.contains(&pass.id);
    let entry = events.row(|out, id| {
        let _ = write!(out, "overlay event={id} draw pass={} cmd={} recording={} cb={cb:?} pass_link={same_recording} {} args={call:?}",
            pass.id, command(at), group.rec, api(call));
        if let Some((index, ty)) = group.index {
            let _ = write!(out, " bound_index=({:?}, byte_offset={}, type={ty:?})", index.buffer, index.offset);
        }
        if let Some(s) = state {
            let _ = write!(out, " discard={} locations={:?} state_masks=[", s.rasterizer_discard, group.locations);
            for (slot, blend) in s.colors.iter().take(usize::from(s.color_count)).enumerate() {
                let _ = write!(out, "{slot}:{:#x}{} ", blend.write_mask.as_raw(), if blend.enable { "+blend" } else { "" });
            }
            let _ = write!(out, "] scissor_xyxy=[");
            for (v, r) in std::iter::once(&s.scissor).chain(s.extra.iter().map(|e| &e.1)).enumerate() {
                let x0 = i64::from(r.offset.x);
                let y0 = i64::from(r.offset.y);
                let _ = write!(out, "{v}:({x0},{y0},{},{}) ", x0 + i64::from(r.extent.width), y0 + i64::from(r.extent.height));
            }
            out.push(']');
        } else {
            out.push_str(" dynamic_state=unavailable");
        }
        out.push('\n');
    });
    if entry.is_some() {
        events.commands.insert(at.cmd());
        if same_recording && state.is_some() {
            events.recorded.insert(at.cmd());
        } else {
            events.bad_link = true;
        }
    }
}

fn command(at: At) -> String {
    format!(
        "{:#x}:{}:sub{}:packet{:#x}",
        at.cmd(),
        super::super::compute::cmd_name(at.cmd()),
        at.submit,
        at.packet
    )
}

fn subresource(read: color_pass::Read) -> String {
    let s = read.surface;
    format!(
        "base={:#x} image={:?} view={:?} format={:?} extent={:?} mip={} first_layer={} layers={} samples={}",
        s.base,
        s.image,
        s.view,
        s.format,
        s.extent,
        read.level,
        read.layers.0,
        read.layers.1,
        read.samples
    )
}

fn api(call: DrawCall) -> &'static str {
    match call {
        DrawCall::Mesh { .. } => "vkCmdDrawMeshTasksEXT",
        DrawCall::Direct { indexed: true, .. } => "vkCmdDrawIndexed",
        DrawCall::Direct { .. } => "vkCmdDraw",
        DrawCall::Indirect {
            indexed: true,
            count_offset: None,
            ..
        } => "vkCmdDrawIndexedIndirect",
        DrawCall::Indirect {
            indexed: false,
            count_offset: None,
            ..
        } => "vkCmdDrawIndirect",
        DrawCall::Indirect {
            indexed: true,
            count_offset: Some(_),
            ..
        } => "vkCmdDrawIndexedIndirectCount",
        DrawCall::Indirect {
            indexed: false,
            count_offset: Some(_),
            ..
        } => "vkCmdDrawIndirectCount",
    }
}
