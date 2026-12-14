//! Whole-walk validation and translation, before the sink can record.

use ash::vk;

use super::record::*;
use super::super::tables;

fn need<T: Copy>(field: Field<T>, name: &'static str, accepts: impl FnOnce(Class, Version) -> bool)
    -> Result<T, NotOwned>
{
    match field {
        Field::Read { value, class, version } if accepts(class, version) => Ok(value),
        Field::Read { .. } => Err(NotOwned::at(name, "wrong_source_class_or_version", 0)),
        Field::Unreadable { field, trace } => Err(NotOwned::at(field, trace.reason, trace.next_rva)),
    }
}

pub(super) fn title<T: Copy>(field: Field<T>, name: &'static str) -> Result<T, NotOwned> {
    need(field, name, |class, version| class == Class::Title && matches!(version, Version::Receipt(_)))
}

pub(super) fn card<T: Copy>(field: Field<T>, name: &'static str) -> Result<T, NotOwned> {
    need(field, name, |class, version| class == Class::CardData && matches!(version, Version::Reaching { .. }))
}

fn title_or_card<T: Copy>(field: Field<T>, name: &'static str) -> Result<T, NotOwned> {
    need(field, name, |class, version| matches!((class, version),
        (Class::Title, Version::Receipt(_)) | (Class::CardData, Version::Reaching { .. })))
}

fn header<T: Copy>(field: Field<T>, stage: Stage, name: &'static str) -> Result<T, NotOwned> {
    need(field, name, |class, version| class == Class::HeaderPair && matches!(version,
        Version::HeaderPair(origin) if origin.header == stage.header && origin.from <= origin.through))
}

fn mapped<T>(value: tables::Mapped<T>, name: &'static str) -> Result<T, NotOwned> {
    value.map_err(|tables::Unsupported(trace)| NotOwned::at(name, trace, 0))
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ProgramShape {
    pub vs_hash: u64,
    pub ps_hash: u64,
    pub spec: NativeSpec,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct NativeSpec {
    pub vs_wave_size: u8,
    pub ps: Option<PixelSpec>,
    pub instance_location: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PixelSpec {
    pub wave_size: u8,
    pub input_address: u32,
    pub color_exports: [u8; COLOR_SLOTS],
    pub early_tests: EarlyTests,
}

fn stage_hash(stage: Stage, field: &'static str) -> Result<u64, NotOwned> {
    if stage.wrapper == 0 || stage.header == 0 || stage.entry == 0 {
        return Err(NotOwned::at(field, "stage_layout_unproved", 0xb8ee04));
    }
    let hash = title(stage.content_hash, field)?;
    if hash == 0 {
        return Err(NotOwned::at(field, "stage_content_hash_unavailable", 0xb8ee04));
    }
    Ok(hash)
}

fn program_shape(material: &MaterialRun, instance_location: u32) -> Result<ProgramShape, NotOwned> {
    title(material.material, "material.identity")?;
    let vertex = title(material.vertex, "stage.vertex")?;
    let vs_hash = stage_hash(vertex, "stage.vertex.content_hash")?;
    let vs_wave_size = header(material.vs_wave_size, vertex, "spec.vertex.wave_size")?;
    let pixel = title(material.pixel, "stage.pixel")?;
    let (ps_hash, ps) = if let Some(pixel) = pixel {
        let hash = stage_hash(pixel, "stage.pixel.content_hash")?;
        let key = PixelSpec {
            wave_size: header(material.ps_wave_size, pixel, "spec.pixel.wave_size")?,
            input_address: header(material.ps_input_address, pixel, "spec.pixel.input_address")?,
            color_exports: header(material.ps_color_exports, pixel, "spec.pixel.color_export_formats")?,
            early_tests: header(material.ps_early_tests, pixel, "spec.pixel.early_tests")?,
        };
        (hash, Some(key))
    } else {
        (0, None)
    };
    Ok(ProgramShape { vs_hash, ps_hash, spec: NativeSpec { vs_wave_size, ps, instance_location } })
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Index {
    pub base: u64,
    pub count: u32,
    pub width: u8,
}

pub(super) fn index(words: [u32; 4]) -> Index {
    Index {
        base: u64::from(words[0]) | (u64::from(words[1] & 0xffff) << 32),
        width: if words[1] & 0x3fff0000 == 0x40000 { 4 } else { 2 },
        count: words[2],
    }
}

fn check_stream(stream: VertexStream, inline: [u32; 4], ordinary: bool) -> Result<(), NotOwned> {
    let reason = if stream.pointer == 0 {
        "stream_null"
    } else if stream.vsharp[1] != stream.vsharp[9] {
        "stream_alias"
    } else if ordinary && stream.vsharp[0] != inline {
        "stream_inline_index"
    } else {
        return Ok(());
    };
    Err(NotOwned::at("stream.selection", reason, 0xa23318))
}

fn default_word(state: DefaultState, walk: &NativeWalk<'_>, table: &[DefaultRow; 10]) -> Result<u64, NotOwned> {
    let row = table[state as usize];
    let value = resolve_default(row, walk)?;
    if !matches!(state, DefaultState::PolygonMode) || !matches!(row.source, DefaultSource::GameWord { .. }) {
        return Ok(value);
    }
    match value {
        0x40 => Ok(0),
        0x20 => Ok(1),
        _ => Err(NotOwned::at(row.field, "polygon_mode_unsupported", 0x902350)),
    }
}

fn resolve_default(row: DefaultRow, walk: &NativeWalk<'_>) -> Result<u64, NotOwned> {
    match row.source {
        DefaultSource::GameWord { field, .. } => {
            let word = walk.defaults.iter().find(|word| word.field == field)
                .ok_or(NotOwned::at(field, "constructor_word_unavailable", 0))?;
            title(word.value, field)
        }
        DefaultSource::ConsoleReset { value, source } => {
            let reset = super::super::setters::Field::for_state(row.field)
                .filter(|field| field.reset() == (value, source))
                .ok_or(NotOwned::at(row.field, "console_reset_source_mismatch", 0))?;
            walk.setter_census.allow(reset).map_err(|reason| NotOwned::at(row.field, reason, 0))?;
            Ok(value)
        }
        DefaultSource::HostConstant { value, .. } => Ok(value),
        DefaultSource::Unreadable(trace) => Err(NotOwned::at(row.field, trace, 0)),
    }
}

#[derive(Clone, Copy)]
pub(super) struct FixedState {
    pub primitive_restart: bool,
    pub rasterizer_discard: bool,
    pub depth_bounds_test: bool,
    pub depth_clamp: bool,
    pub depth_clip: bool,
    pub sample_mask: [u32; 2],
    pub alpha_to_coverage: bool,
    pub alpha_to_one: bool,
    pub logic_op_enable: bool,
    pub polygon_mode: vk::PolygonMode,
}

fn fixed(walk: &NativeWalk<'_>, table: &[DefaultRow; 10]) -> Result<FixedState, NotOwned> {
    let word = |state| default_word(state, walk, table);
    let flag = |state: DefaultState| match word(state)? {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(NotOwned::at(table[state as usize].field, "invalid_boolean", 0)),
    };
    let primitive_restart = flag(DefaultState::PrimitiveRestart)?;
    let rasterizer_discard = flag(DefaultState::RasterizerDiscard)?;
    let depth_bounds_test = flag(DefaultState::DepthBoundsTest)?;
    let depth_clamp = flag(DefaultState::DepthClamp)?;
    let depth_clip = flag(DefaultState::DepthClip)?;
    let mask = word(DefaultState::SampleMask)?;
    let alpha_to_coverage = flag(DefaultState::AlphaToCoverage)?;
    let alpha_to_one = flag(DefaultState::AlphaToOne)?;
    let logic_op_enable = flag(DefaultState::LogicOpEnable)?;
    let polygon_mode = match word(DefaultState::PolygonMode)? {
        0 => vk::PolygonMode::FILL,
        1 => vk::PolygonMode::LINE,
        2 => vk::PolygonMode::POINT,
        _ => return Err(NotOwned::at(table[DefaultState::PolygonMode as usize].field, "polygon_mode_unsupported", 0)),
    };
    Ok(FixedState {
        primitive_restart, rasterizer_discard, depth_bounds_test, depth_clamp, depth_clip,
        sample_mask: [mask as u32, (mask >> 32) as u32], alpha_to_coverage, alpha_to_one,
        logic_op_enable, polygon_mode,
    })
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct StencilFace {
    pub ops: (vk::StencilOp, vk::StencilOp, vk::StencilOp, vk::CompareOp),
    pub compare_mask: u32,
    pub write_mask: u32,
    pub reference: u32,
}

fn stencil_face(face: Stencil, name: &'static str) -> Result<StencilFace, NotOwned> {
    use tables::ReplaceRef;
    let [fail, pass, depth_fail] = face.ops;
    let fail = mapped(tables::stencil_op(fail), name)?;
    let pass = mapped(tables::stencil_op(pass), name)?;
    let depth_fail = mapped(tables::stencil_op(depth_fail), name)?;
    let compare = mapped(tables::compare_op(face.compare), name)?;
    let test = if matches!(compare, vk::CompareOp::NEVER | vk::CompareOp::ALWAYS) {
        ReplaceRef::None
    } else {
        ReplaceRef::Test
    };
    let refs = [fail.reference, pass.reference, depth_fail.reference, test];
    let reference = mapped(tables::stencil_reference(face.test_ref, face.op_ref, &refs), name)?;
    Ok(StencilFace {
        ops: (fail.op, pass.op, depth_fail.op, compare),
        compare_mask: face.compare_mask.into(), write_mask: face.write_mask.into(), reference: reference.into(),
    })
}

#[derive(Clone, Copy)]
pub(super) struct Blend {
    pub enable: bool,
    pub equation: tables::BlendEquation,
    pub write_mask: vk::ColorComponentFlags,
}

pub(super) struct DerivedState {
    pub fixed: FixedState,
    pub attachments: Attachments,
    pub area: vk::Rect2D,
    pub samples: vk::SampleCountFlags,
    pub load_store: LoadStore,
    pub layers: u32,
    pub resolve: bool,
    pub color_count: u8,
    pub viewport: [u32; 6],
    pub scissor: vk::Rect2D,
    pub topology: vk::PrimitiveTopology,
    pub depth_test: bool,
    pub depth_write: bool,
    pub depth_compare: vk::CompareOp,
    pub stencil_test: bool,
    pub stencil: [StencilFace; 2],
    pub depth_bias_enable: bool,
    pub depth_bias: [u32; 3],
    pub line_width: u32,
    pub depth_bounds: [u32; 2],
    pub colors: [Option<Blend>; COLOR_SLOTS],
    pub blend_constants: Option<[u32; 4]>,
    pub logic_op: Option<vk::LogicOp>,
}

fn derive_state(walk: &NativeWalk<'_>, fixed: FixedState) -> Result<DerivedState, NotOwned> {
    let s = &walk.state;
    title(s.configured, "pass.attachments.configured")?;
    let attachments = title_or_card(s.attachments, "pass.attachments")?;
    let color_count = title_or_card(s.color_count, "pass.attachments.color_count")?;
    if usize::from(color_count) > COLOR_SLOTS
        || attachments.colors[usize::from(color_count)..].iter().any(Option::is_some)
    {
        return Err(NotOwned::reason("pass.attachments.color_count"));
    }
    let mut colors = [None; COLOR_SLOTS];
    for (out, input) in colors.iter_mut().zip(s.colors).take(color_count.into()) {
        let color = title(input, "blend.color")?;
        let equation = mapped(tables::blend_equation(color.control), "blend.equation")?;
        if color.write_mask & !0xf != 0 {
            return Err(NotOwned::reason("blend.write_mask"));
        }
        *out = Some(Blend {
            enable: color.enable, equation, write_mask: vk::ColorComponentFlags::from_raw(color.write_mask.into()),
        });
    }
    let stencil_test = title(s.stencil_test, "dynamic.state.stencil.test")?;
    let mut stencil = [StencilFace::default(); 2];
    if stencil_test {
        for (i, name) in ["dynamic.state.stencil.front", "dynamic.state.stencil.back"].into_iter().enumerate() {
            stencil[i] = stencil_face(title(s.stencil[i], name)?, name)?;
        }
    }
    let depth_bias_enable = title(s.depth_bias_enable, "dynamic.state.raster.depth_bias_enable")?;
    let depth_bias = if depth_bias_enable {
        title(s.depth_bias, "dynamic.state.raster.depth_bias")?
    } else {
        [0; 3]
    };
    let depth_test = title(s.depth_test, "dynamic.state.depth.test")?;
    Ok(DerivedState {
        fixed, attachments, color_count, colors, stencil_test, stencil, depth_bias_enable, depth_bias, depth_test,
        area: title_or_card(s.area, "pass.attachments.area")?,
        samples: title_or_card(s.samples, "pass.attachments.samples")?,
        load_store: title_or_card(s.load_store, "pass.attachments.load_store")?,
        layers: title_or_card(s.layers, "pass.attachments.layers")?,
        resolve: title_or_card(s.resolve, "pass.attachments.resolve")?,
        viewport: title(s.viewport, "dynamic.state.viewport")?,
        scissor: title(s.scissor, "dynamic.state.scissor")?,
        topology: mapped(tables::primitive_topology(title(s.topology, "pipeline.topology")?), "pipeline.topology")?,
        depth_write: title(s.depth_write, "dynamic.state.depth.write")?,
        depth_compare: if depth_test {
            mapped(tables::compare_op(title(s.depth_compare, "dynamic.state.depth.compare")?), "dynamic.state.depth.compare")?
        } else {
            vk::CompareOp::ALWAYS
        },
        depth_bounds: if fixed.depth_bounds_test { title(s.depth_bounds, "raster.depth_bounds")? }
            else { [0, 1f32.to_bits()] },
        line_width: resolve_default(LINE_WIDTH_DEFAULT, walk)? as u32,
        blend_constants: (color_count > 0).then(|| title(s.blend_constants, "blend.constants")).transpose()?,
        logic_op: (color_count > 0 && fixed.logic_op_enable).then(|| title(s.logic_op, "blend.logic_op")).transpose()?,
    })
}

#[derive(Clone, Copy, Default)]
pub(super) struct DerivedRun {
    pub key: ProgramShape,
    pub cull: vk::CullModeFlags,
    pub front: vk::FrontFace,
    pub root: u64,
    pub stream: Option<VertexStream>,
    pub index: Index,
    pub start: u16,
    pub end: u16,
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct DerivedMember {
    pub bit: u16,
    pub words: [u32; 5],
}

/// The member checks short of the run's index bounds, for a walk whose index is not yet read.
pub(super) fn member_input(m: &NativeMember) -> Result<(DerivedMember, u32, (u64, Version)), NotOwned> {
    member(m, None)
}

fn member(m: &NativeMember, index: Option<Index>) -> Result<(DerivedMember, u32, (u64, Version)), NotOwned> {
    let offset = title(m.offset, "argument.offset")?;
    if offset != u32::from(m.bit) * RECORD_BYTES as u32 || usize::from(m.bit) >= MAX_MEMBERS {
        return Err(NotOwned::reason("argument.offset"));
    }
    let proof = |class, version| class == Class::CardData && matches!(version, Version::A10(_));
    let draw = need(m.draw, "argument.words", proof)?;
    let Field::Read { version, .. } = m.draw else { unreachable!("read above") };
    let (count, _, first, _, _) = draw.words.expanded();
    if index.is_some_and(|index| first.checked_add(count).is_none_or(|end| end > index.count)) {
        return Err(NotOwned::reason("bounds"));
    }
    let modifier = title(m.modifier, "argument.modifier")?;
    let location = title(m.instance_location, "argument.instance_location")?;
    let expected = if modifier & 0x14 == 4 { 0x8c + ((modifier >> 19) & 0x1f) as u32 } else { 0 };
    if expected != location {
        return Err(NotOwned::reason("argument.instance_location"));
    }
    Ok((DerivedMember { bit: m.bit, words: draw.words.0 }, location, (draw.base, version)))
}

/// One run's own fields as `derive` checks them: the state record, the root, the stream and its
/// index V#, in that order.
fn run_fields(run: &StateRun<'_>) -> Result<(u64, VertexStream, Index), NotOwned> {
    let address = title(run.state_address, "state.address")?;
    let root = title(run.root, "bindings.root")?;
    if address == 0 || root == 0 {
        return Err(NotOwned::reason(if address == 0 { "state.address" } else { "bindings.root" }));
    }
    let stream = card(run.stream, "stream.selection")?;
    let inline = title_or_card(run.index_descriptor, "index.descriptor")?;
    check_stream(stream, inline, title(run.ordinary, "stream.ordinary")?)?;
    let index = index(inline);
    if index.base == 0 || index.base % u64::from(index.width) != 0 {
        return Err(NotOwned::reason("index.base"));
    }
    Ok((root, stream, index))
}

/// The run checks of `derive` with each member's index bounds, short of the material and the
/// pass state. The members are the run's own, already joined to it.
pub(super) fn run_input(run: &StateRun<'_>, members: &[NativeMember]) -> Result<Index, NotOwned> {
    let (_, _, index) = run_fields(run)?;
    for m in members {
        member(m, Some(index))?;
    }
    Ok(index)
}

pub(super) fn derive(
    walk: &NativeWalk<'_>, table: &[DefaultRow; 10],
    runs: &mut [DerivedRun], members: &mut [DerivedMember],
) -> Result<DerivedState, NotOwned> {
    // The caller already checked the family without touching its recorder slot.
    let fixed = fixed(walk, table)?;
    let identity = title(walk.identity, "walk.identity")?;
    if title(walk.technique, "walk.technique")? != 0 {
        return Err(NotOwned::reason("walk.technique"));
    }
    if walk.members.len() > members.len() || walk.runs.len() > runs.len()
        || walk.members.len() > MAX_MEMBERS || walk.materials.len() > walk.runs.len()
    {
        return Err(NotOwned::reason("record_capacity"));
    }
    if walk.runs.is_empty() || walk.members.is_empty() {
        return Err(NotOwned::reason("walk_empty"));
    }
    let state = derive_state(walk, fixed)?;
    let mut next = 0;
    let mut last_bit = None;
    let mut a10 = None;
    let mut material_shape: Option<(u16, ProgramShape, vk::CullModeFlags, vk::FrontFace)> = None;
    for (i, (run, out)) in walk.runs.iter().zip(runs).enumerate() {
        let (root, stream, index) = run_fields(run)?;
        let start = next;
        let mut location = None;
        while let Some(m) = walk.members.get(next).filter(|m| usize::from(m.run) == i) {
            if m.walk != identity {
                return Err(NotOwned::reason("member.walk_identity"));
            }
            let (derived, loc, proof) = member(m, Some(index))?;
            if last_bit.is_some_and(|bit| bit >= derived.bit) || a10.is_some_and(|old| old != proof) {
                return Err(NotOwned::reason("argument.order_or_version"));
            }
            if location.is_some_and(|prior| prior != loc) {
                return Err(NotOwned::reason("argument.instance_location"));
            }
            location = Some(loc);
            last_bit = Some(derived.bit);
            a10 = Some(proof);
            members[next] = derived;
            next += 1;
        }
        let location = location.ok_or(NotOwned::reason("state_run_order"))?;
        let (key, cull, front) = if let Some((_, key, cull, front)) = material_shape.filter(|k| k.0 == run.material) {
            if key.spec.instance_location != location {
                return Err(NotOwned::reason("argument.instance_location"));
            }
            (key, cull, front)
        } else {
            let expected = material_shape.map_or(0, |prior| usize::from(prior.0) + 1);
            if expected != usize::from(run.material) {
                return Err(NotOwned::reason("material_run_order"));
            }
            let material = walk.materials.get(expected).ok_or(NotOwned::reason("material_run_order"))?;
            let key = program_shape(material, location)?;
            let cull = title(material.cull, "dynamic.state.raster.cull")?;
            let front = title(material.front, "dynamic.state.raster.mode")?;
            material_shape = Some((run.material, key, cull, front));
            (key, cull, front)
        };
        *out = DerivedRun { key, cull, front, root, stream: Some(stream), index, start: start as u16, end: next as u16 };
    }
    if next != walk.members.len() {
        return Err(NotOwned::reason("state_run_order"));
    }
    if material_shape.map_or(0, |last| usize::from(last.0) + 1) != walk.materials.len() {
        return Err(NotOwned::reason("material_run_order"));
    }
    Ok(state)
}
