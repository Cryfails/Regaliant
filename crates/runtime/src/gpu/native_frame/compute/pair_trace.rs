//! Observes the live compute path, using the values passed to the recorder.

use std::fmt;
use std::sync::{
    OnceLock,
    atomic::{AtomicU8, Ordering::Relaxed},
};

use super::super::images::Fetch;
use super::{
    At, Bound, BufRef, ComputeSlots, DispatchPacket, ImageDim, Launch, Plan, ResKind, ResSpec,
    Surface, Why, compare, tr, vk,
};

const ENV: &str = "DS_LIVE_COMPUTE_PAIR_TRACE";
const FORMAT: &str = "expected up to eight distinct HASH, QUEUE:HASH or paired selectors";
/// Explicitly selected paired traces only. The resolver's USE records are
/// diagnostic and cannot turn a refused producer into a proven writer.
pub(super) fn reserve_resolve() -> bool {
    static PROBES: AtomicU8 = AtomicU8::new(0);
    super::super::live_ring::pair_probe_enabled()
        && PROBES.fetch_update(Relaxed, Relaxed, |n| (n < 4).then_some(n + 1)).is_ok()
}

const MAX_TARGETS: usize = 8;
const MAX_BINDINGS: usize = 12;
const MAX_ROWS: usize = 64;
const PER_OUTCOME: u8 = 2;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Selector {
    Code { queue: Option<u32>, hash: u64 },
    Paired,
}

impl Selector {
    fn parse(text: &str) -> Option<Self> {
        if text == "paired" {
            return Some(Self::Paired);
        }
        let (queue, hash) = if let Some((queue, hash)) = text.split_once(':') {
            if queue.is_empty() || !queue.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            (Some(queue.parse().ok()?), hash)
        } else {
            (None, text)
        };
        if hash.len() != 16 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        Some(Self::Code {
            queue,
            hash: u64::from_str_radix(hash, 16).ok()?,
        })
    }
}

pub(super) struct Config {
    targets: Vec<Target>,
}

impl Config {
    fn parse(text: &str) -> Result<Self, &'static str> {
        let mut targets = Vec::<Target>::new();
        for text in text.split(',') {
            let selector = Selector::parse(text).ok_or(FORMAT)?;
            if targets.len() == MAX_TARGETS || targets.iter().any(|t| t.selector == selector) {
                return Err(FORMAT);
            }
            targets.push(Target {
                selector,
                counts: std::array::from_fn(|_| AtomicU8::new(0)),
            });
        }
        Ok(Self { targets })
    }

    pub(super) fn current() -> Option<&'static Self> {
        static CONFIG: OnceLock<Option<Config>> = OnceLock::new();
        CONFIG
            .get_or_init(|| match std::env::var(ENV) {
                Ok(value) => match Self::parse(&value) {
                    Ok(config) => Some(config),
                    Err(message) => {
                        crate::warn!("{ENV}: {message}");
                        None
                    }
                },
                Err(std::env::VarError::NotPresent) => None,
                Err(_) => {
                    crate::warn!("{ENV}: {FORMAT}");
                    None
                }
            })
            .as_ref()
    }

    pub(super) fn explicit(&'static self, at: &At, code: u64) -> Option<Box<Dispatch>> {
        // A queue-specific selector takes priority over the same all-queue hash.
        let matches = |queue| Selector::Code { queue, hash: code };
        let target = self
            .targets
            .iter()
            .find(|t| t.selector == matches(Some(at.queue)))
            .or_else(|| self.targets.iter().find(|t| t.selector == matches(None)))?;
        Some(Dispatch::new(target))
    }

    pub(super) fn paired(&'static self, slots: &ComputeSlots) -> Option<Box<Dispatch>> {
        let target = self
            .targets
            .iter()
            .find(|t| t.selector == Selector::Paired)?;
        slots
            .res
            .iter()
            .any(|row| {
                matches!(
                    row.spec,
                    ResSpec::Image {
                        dim: ImageDim::D3OrD2,
                        ..
                    }
                )
            })
            .then(|| Dispatch::new(target))
    }
}

struct Target {
    selector: Selector,
    // A separate budget for each combination of observed T# type and terminal outcome.
    counts: [AtomicU8; 4 * 3],
}

#[derive(Clone, Copy, Debug)]
enum Outcome {
    Refused = 0,
    NoWork = 1,
    Recorded = 2,
}

impl Target {
    fn admit(&self, types: usize, outcome: Outcome) -> bool {
        self.counts[types * 3 + outcome as usize]
            .fetch_update(Relaxed, Relaxed, |count| {
                (count < PER_OUTCOME).then_some(count + 1)
            })
            .is_ok()
    }
}

pub(super) struct Dispatch {
    target: &'static Target,
    key: Option<u64>,
    lookup: &'static str,
    shader: Option<vk::ShaderEXT>,
    images: Vec<usize>,
    samples: Vec<(usize, usize)>,
    comparisons: Vec<(usize, usize)>,
    types: usize,
    phase: &'static str,
    current_resource: Option<usize>,
    requested_launch: Option<Launch>,
    recorded: bool,
    truncated: bool,
    events: Vec<(bool, String)>,
}

impl Dispatch {
    fn new(target: &'static Target) -> Box<Self> {
        Box::new(Self {
            target,
            key: None,
            lookup: "unselected",
            shader: None,
            images: Vec::new(),
            samples: Vec::new(),
            comparisons: Vec::new(),
            types: 0,
            phase: "packet",
            current_resource: None,
            requested_launch: None,
            recorded: false,
            truncated: false,
            events: Vec::new(),
        })
    }

    pub(super) fn selected(
        &mut self,
        lookup: &'static str,
        shader: vk::ShaderEXT,
        key: Option<u64>,
    ) {
        self.key = key;
        self.lookup = lookup;
        self.shader = Some(shader);
        self.phase("selected");
    }

    pub(super) fn resources(
        &mut self,
        slots: &ComputeSlots,
        fetches: &[Vec<Fetch>],
        eligible: &[usize],
    ) {
        self.phase("resources");
        let explicit = self.target.selector != Selector::Paired;
        for row in &slots.res {
            let resource = row.res as usize;
            let pair = matches!(
                row.spec,
                ResSpec::Image {
                    dim: ImageDim::D3OrD2,
                    ..
                }
            );
            let legacy = explicit
                && eligible.binary_search(&resource).is_ok()
                && matches!(
                    row.spec,
                    ResSpec::Image {
                        dim: ImageDim::D3,
                        ..
                    }
                );
            if !pair && !legacy {
                continue;
            }
            self.event(format_args!(
                "event=stored_slot resource={resource} row={row:?}"
            ));
            if self.images.contains(&resource) {
                continue;
            }
            if self.images.len() == MAX_BINDINGS {
                self.truncated = true;
                continue;
            }
            self.images.push(resource);
            for fetch in fetches.get(resource).into_iter().flatten() {
                let Fetch::SampleLz(sampler) = *fetch else {
                    continue;
                };
                let sample = (resource, sampler);
                if self.samples.contains(&sample) {
                    continue;
                }
                if self.samples.len() == MAX_BINDINGS {
                    self.truncated = true;
                } else {
                    self.samples.push(sample);
                }
            }
        }
    }

    pub(super) fn compare_resources(
        &mut self,
        plan: &Plan,
        slots: &ComputeSlots,
        comparisons: &[(usize, usize)],
    ) {
        for &(image, sampler) in comparisons {
            // The image table path can select a different view per shader invocation.
            if !plan.resources.get(image).is_some_and(|r| r.kind == ResKind::Image)
                || !compare::has_compare_row(slots, sampler)
            {
                continue;
            }
            if self.comparisons.len() == MAX_BINDINGS {
                self.truncated = true;
                break;
            }
            self.comparisons.push((image, sampler));
            self.comparison_event(format_args!(
                "event=pair image_resource={image} sampler_resource={sampler}"
            ));
        }
    }

    fn compares_image(&self, resource: usize) -> bool {
        self.comparisons.iter().any(|&(image, _)| image == resource)
    }

    pub(super) fn compare_snapshot(&mut self, resource: usize, source: &Surface, copy: &Surface) {
        if self.compares_image(resource) {
            self.comparison_event(format_args!(
                "event=snapshot resource={resource} source_image={:?} source_view={:?} copy_image={:?} copy_view={:?}",
                source.image, source.view, copy.image, copy.view,
            ));
        }
    }

    pub(super) fn compare_image_binding(
        &mut self,
        resource: usize,
        surface: &Surface,
        binding: u32,
        layout: Option<vk::ImageLayout>,
        sgpr_word_index: Option<(usize, u32)>,
    ) {
        if !self.compares_image(resource) {
            return;
        }
        if sgpr_word_index.is_some() && self.images.contains(&resource) {
            // The ordinary image_index event already records the view, binding and SGPR word.
            self.comparison_event(format_args!(
                "event=image_layout resource={resource} image={:?} format={:?} layout={layout:?}",
                surface.image, surface.format,
            ));
        } else {
            self.comparison_event(format_args!(
                "event=image_binding resource={resource} base={:#x} image={:?} view={:?} format={:?} binding={binding} layout={layout:?} sgpr_word_index={sgpr_word_index:?}",
                surface.base, surface.image, surface.view, surface.format,
            ));
        }
    }

    pub(super) fn compare_sampler_descriptor(
        &mut self,
        resource: usize,
        binding: u32,
        sampler: vk::Sampler,
    ) {
        if self.comparisons.iter().any(|&(_, smp)| smp == resource) {
            self.comparison_event(format_args!(
                "event=sampler_binding sampler_resource={resource} source=descriptor binding={binding} handle={sampler:?}"
            ));
        }
    }

    pub(super) fn compare_indirect_arguments(
        &mut self,
        source: BufRef,
        job: &super::super::resolve::ArgsJob,
    ) {
        if !self.comparisons.is_empty() {
            self.comparison_event(format_args!(
                "event=indirect_arguments source_buffer={:?} source_offset={:#x} device_address={:#x} flags={:#x} empty_last={:#x} local={:?} limits={:?} groups_source=device",
                source.buffer, source.offset, job.src, job.flags, job.empty_last, job.local, job.limits,
            ));
        }
    }

    pub(super) fn compare_recording(&mut self, cb: vk::CommandBuffer, recording: u64) {
        if !self.comparisons.is_empty() {
            self.comparison_event(format_args!(
                "event=command_buffer handle={cb:?} recording={recording}"
            ));
        }
    }

    pub(super) fn phase(&mut self, phase: &'static str) {
        self.phase = phase;
        self.current_resource = None;
    }

    pub(super) fn resource(&mut self, resource: usize, phase: &'static str) {
        self.phase = phase;
        self.current_resource = Some(resource);
    }

    pub(super) fn descriptor(&mut self, resource: usize, words: &[u32; 8], on_device: bool) {
        if self.images.contains(&resource) {
            if on_device {
                self.event(format_args!(
                    "event=image_descriptor resource={resource} source=device"
                ));
            } else {
                let image_type = words[3] >> 28;
                self.types |= type_mask(image_type);
                let base = super::Tsharp::decode(words).base;
                self.event(format_args!(
                    "event=image_descriptor resource={resource} source=read_words type={image_type} base={base:#x} words={words:08x?}"
                ));
            }
        } else if self.samples.iter().any(|&(_, sampler)| sampler == resource) {
            if on_device {
                self.event(format_args!(
                    "event=sampler_descriptor resource={resource} source=device"
                ));
            } else {
                self.event(format_args!(
                    "event=sampler_descriptor resource={resource} source=read_words words={:08x?}",
                    &words[..4]
                ));
            }
        }
    }

    pub(super) fn device_sources(&mut self, resource: usize, words: &[super::Src]) {
        for (index, word) in words.iter().enumerate() {
            if let super::Src::Chain(chain) = word {
                self.event(format_args!(
                    "event=pair_chain resource={resource} word={index} base={:#x} ops={:x?}",
                    chain.base, chain.ops
                ));
            }
        }
    }

    pub(super) fn image_decision(
        &mut self,
        resource: usize,
        base: u64,
        actual: ResSpec,
        result: Option<ImageDim>,
    ) {
        self.event(format_args!(
            "event=descriptor_dimension resource={resource} base={base:#x} actual={actual:?} accepted={result:?}"
        ));
    }

    pub(super) fn producer(&mut self, batch: u64, path: &'static str, ready: bool) {
        let resource = self.current_resource;
        self.event(format_args!(
            "event=producer resource={resource:?} batch={batch:#x} path={path} complete={ready}"
        ));
    }

    /// The first proof a retry of the paired producer's data lacked, and the load, word or job it stopped on.
    /// `phase` says which attempt (`before_bind` or `late`).
    pub(super) fn retry_stopped(&mut self, phase: &'static str, step: &'static str, at: u32) {
        let resource = self.current_resource;
        self.event(format_args!(
            "event=pair_retry_stopped resource={resource:?} phase={phase} step={step} at={at}"
        ));
    }

    pub(super) fn decision(&mut self, name: &'static str, decision: bool) {
        let resource = self.current_resource;
        self.event(format_args!(
            "event=decision resource={resource:?} check={name} pass={decision}"
        ));
    }

    pub(super) fn image_selected(
        &mut self,
        resource: usize,
        binding: u32,
        dimension: ImageDim,
        word: u8,
    ) {
        self.event(format_args!(
            "event=typed_selection resource={resource} dimension={dimension:?} binding={binding} typed_word={word}"
        ));
    }

    pub(super) fn plain_fit(&mut self, resource: usize, spec: ResSpec, fit: super::PlainFit) {
        if self.images.contains(&resource) {
            self.event(format_args!(
                "event=plain_fit resource={resource} actual={spec:?} fit={fit:?}"
            ));
        }
    }

    pub(super) fn image_index(
        &mut self,
        resource: usize,
        surface: &super::Surface,
        binding: u32,
        word: Option<u8>,
        row: usize,
        words: &[u32],
    ) {
        if self.images.contains(&resource) {
            let index = words[usize::from(word.unwrap_or(0))];
            self.event(format_args!(
                "event=image_index resource={resource} base={:#x} binding={binding} typed_word={word:?} index={index} sgpr_row={row} sgpr_words={words:?} view={:?}",
                surface.base, surface.view,
            ));
        }
    }

    pub(super) fn sampler_slots(
        &mut self,
        plan: &Plan,
        pairs: &[(usize, usize)],
        block: &[u32],
        bound: &[Bound],
        pair_fills: &[(usize, usize)],
        pair_samplers: &[(u32, vk::Sampler, super::Key)],
    ) {
        for sample in 0..self.samples.len() + self.comparisons.len() {
            let comparison = sample >= self.samples.len();
            let (image, resource) = if comparison {
                self.comparisons[sample - self.samples.len()]
            } else {
                self.samples[sample]
            };
            let pair = pairs.iter().position(|p| *p == (image, resource));
            let shift = usize::from(comparison);
            let (row, source) = match pair {
                Some(k) => (tr::pair_row_offset(plan, pairs, k) as usize + shift, "pair"),
                None => (
                    (tr::bind_info_offset(plan) + tr::BIND_INFO_DWORDS * resource as u32) as usize + shift,
                    "resource",
                ),
            };
            let sampler = if pair.is_some() {
                pair_fills
                    .iter()
                    .rev()
                    .find(|&&(at, _)| at == row)
                    .and_then(|&(_, slot)| pair_samplers.get(slot))
                    .map(|&(binding, handle, _)| (binding, handle))
            } else {
                bound.iter().find_map(|entry| match entry {
                    Bound::Sampler {
                        res,
                        binding,
                        sampler,
                        compare,
                        ..
                    } if *res == resource && *compare == comparison => Some((*binding, *sampler)),
                    _ => None,
                })
            };
            if comparison {
                self.comparison_event(format_args!(
                    "event=sampler_binding image_resource={image} sampler_resource={resource} source={source} binding_handle={sampler:?} sgpr_word={row} index={:?}",
                    block.get(row),
                ));
            } else {
                self.event(format_args!(
                    "event=sampler_index image={image} sampler={resource} source={source} binding_handle={sampler:?} sgpr_word={row} index={:?}",
                    block.get(row),
                ));
            }
        }
    }

    // Keep the alignment and range only. A relative vector offset alone cannot establish alignment.
    pub(super) fn global_range(&mut self, resource: usize, va: u64, len: u64, proven: Option<u32>) {
        self.event(format_args!(
            "event=global_range resource={resource} device_mod16={} len={len} proven={proven:?}",
            va & 15,
        ));
    }

    fn event(&mut self, args: fmt::Arguments<'_>) {
        self.push_event(false, args);
    }

    fn comparison_event(&mut self, args: fmt::Arguments<'_>) {
        self.push_event(true, args);
    }

    fn push_event(&mut self, comparison: bool, args: fmt::Arguments<'_>) {
        if self.events.len() == MAX_ROWS {
            self.truncated = true;
        } else {
            self.events.push((comparison, args.to_string()));
        }
    }

    pub(super) fn launch(&mut self, launch: Launch) {
        self.requested_launch = Some(launch);
    }

    pub(super) fn recorded(&mut self) {
        self.recorded = true;
        self.phase("launch_recorded");
    }

    fn outcome(&self, result: &Result<(), Why>) -> Outcome {
        match result {
            Err(_) => Outcome::Refused,
            Ok(()) if self.recorded => Outcome::Recorded,
            Ok(()) => Outcome::NoWork,
        }
    }

    pub(super) fn report(
        self,
        at: &At,
        packet_words: &DispatchPacket,
        code: u64,
        result: &Result<(), Why>,
    ) {
        let outcome = self.outcome(result);
        if !self.target.admit(self.types, outcome) {
            return;
        }
        let At {
            queue,
            submit,
            packet,
            seq,
        } = *at;
        let types = match self.types {
            1 => "D2",
            2 => "D3",
            3 => "D2+D3",
            _ => "unavailable",
        };
        let key = self
            .key
            .map_or_else(|| "unavailable".into(), |key| format!("{key:016x}"));
        let shader = self.shader;
        let lookup = self.lookup;
        let phase = self.phase;
        let resource = self.current_resource;
        let launch = self.requested_launch;
        let recorded = self.recorded;
        let truncated = self.truncated;
        let why = result.as_ref().err();
        let groups = packet_words.groups;
        let indirect = packet_words.indirect;
        let initiator = packet_words.initiator;
        crate::info!(
            "NFRAME LIVE compute_pair queue={queue} submit={submit} seq={seq} packet={packet:#x} code={code:016x} key={key} event=outcome lookup={lookup} shader={shader:?} types={types} phase={phase} resource={resource:?} outcome={outcome:?} refusal={why:?} initiator={initiator:#x} groups={groups:?} indirect={indirect:?} launch={launch:?} recorded={recorded} truncated={truncated}",
        );
        for (comparison, event) in self.events {
            // Keep existing paired-dimension log readers on their current event schema.
            let lane = if comparison { "compute_comparison" } else { "compute_pair" };
            crate::info!(
                "NFRAME LIVE {lane} queue={queue} submit={submit} seq={seq} packet={packet:#x} code={code:016x} key={key} {event}"
            );
        }
    }
}

fn type_mask(ty: u32) -> usize {
    match ty {
        9 => 1,
        10 => 2,
        _ => 0,
    }
}

pub(super) fn decision(
    trace: &mut Option<Box<Dispatch>>,
    name: &'static str,
    passed: bool,
) -> bool {
    if let Some(trace) = trace.as_deref_mut() {
        trace.decision(name, passed);
    }
    passed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_pair_trace_matches_dynamic_code_and_queue() {
        let config = Box::leak(Box::new(
            Config::parse("80:c01e26d9a5ed225b,e268d175bf164d0c,paired").unwrap(),
        ));
        let at = At {
            queue: 80,
            submit: 1,
            packet: 0x1234,
            seq: 42,
        };
        let other = At { queue: 64, ..at };
        assert!(config.explicit(&at, 0xc01e26d9a5ed225b).is_some());
        assert!(config.explicit(&other, 0xc01e26d9a5ed225b).is_none());
        assert!(config.explicit(&other, 0xe268d175bf164d0c).is_some());
        assert!(config.explicit(&at, 0).is_none());
        for invalid in [
            "",
            "80:",
            "80:0",
            "q80:c01e26d9a5ed225b",
            "paired,paired",
            "paired,",
        ] {
            assert!(Config::parse(invalid).is_err(), "{invalid}");
        }
    }

    #[test]
    fn live_pair_trace_wildcard_requires_a_paired_slot_and_keeps_raw_types() {
        use super::super::{NumClass, RUNTIME_IMAGE, ResSlot};

        let config = Box::leak(Box::new(Config::parse("paired").unwrap()));
        let ordinary = ResSlot {
            res: 0,
            binding: 7,
            spec: ResSpec::Image {
                dim: ImageDim::D3,
                class: NumClass::Float,
                depth: false,
            },
            unsupported: None,
            address: false,
            mips: false,
        };
        let mut slots = ComputeSlots {
            sgpr: 0,
            res: vec![ordinary],
            watchdog: None,
            bindings: 0,
        };
        assert!(config.paired(&slots).is_none());
        slots.res[0].spec = RUNTIME_IMAGE;
        slots.res.push(ResSlot {
            binding: 4,
            unsupported: Some("image_alt"),
            ..slots.res[0]
        });
        let mut trace = config.paired(&slots).unwrap();
        trace.resources(&slots, &[vec![Fetch::SampleLz(1)]], &[0]);
        let mut words = [
            0x10088300, 0xc3800000, 0xc000, 0x90900fac, 0, 0x700000, 0, 0,
        ];
        trace.descriptor(0, &words, false);
        assert_eq!(trace.types, type_mask(9));
        assert!(
            trace
                .events
                .iter()
                .any(|(_, line)| line.contains("base=0x1008830000"))
        );
        words[3] = 10 << 28;
        trace.descriptor(0, &words, true);
        assert_eq!(trace.types, type_mask(9));
        assert!(
            trace
                .events
                .iter()
                .any(|(_, line)| line == "event=image_descriptor resource=0 source=device")
        );
        trace.descriptor(0, &words, false);
        assert_eq!(trace.types, type_mask(9) | type_mask(10));
    }

    #[test]
    fn live_pair_trace_keeps_recording_and_dimensions_independent() {
        let config = Box::leak(Box::new(Config::parse("paired").unwrap()));
        let target = &config.targets[0];
        let mut trace = Dispatch::new(target);
        let closed = Err(Why::new("test_refusal"));
        assert!(matches!(trace.outcome(&closed), Outcome::Refused));
        trace.launch(Launch::Direct([1, 2, 3]));
        assert!(!trace.recorded);
        assert!(matches!(trace.outcome(&Ok(())), Outcome::NoWork));
        trace.recorded();
        assert!(matches!(trace.outcome(&Ok(())), Outcome::Recorded));
        assert!(matches!(trace.outcome(&closed), Outcome::Refused));
        for _ in 0..PER_OUTCOME {
            assert!(target.admit(type_mask(9), Outcome::Refused));
        }
        assert!(!target.admit(type_mask(9), Outcome::Refused));
        assert!(target.admit(type_mask(9), Outcome::Recorded));
        assert!(target.admit(type_mask(10), Outcome::Recorded));
        assert!(target.admit(type_mask(9) | type_mask(10), Outcome::Recorded));
        assert!(target.admit(type_mask(0), Outcome::Refused));
    }
}
