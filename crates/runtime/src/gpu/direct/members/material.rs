use ash::vk;

use super::*;
use super::super::record::{EarlyTests, Stage};
use super::super::super::readers::{ProgramOrigin, packet_header};

const STAGE_REGISTERED: u32 = 0xb8ee0d;
const HEADER_UNREAD: TraceId = TraceId { reason: "stage_header_unreadable_at_close", next_rva: STAGE_REGISTERED };
const HEADER_ENTRY: TraceId = TraceId { reason: "stage_header_entry_differs", next_rva: STAGE_REGISTERED };
const STORE_ABSENT: TraceId = TraceId { reason: "store_registration_absent", next_rva: STAGE_REGISTERED };
const ORIGIN_DIFFERS: TraceId = TraceId { reason: "stage_registration_origin_differs", next_rva: STAGE_REGISTERED };

/// What the shader reader holds for a bound stage's registration.
struct Registration {
    wrapper: u64,
    origin: ProgramOrigin,
    content: Result<u64, TraceId>,
}

/// The registration of a stage of a kind, header and entry; `None` when the reader holds none.
type Lookup<'a> = &'a dyn Fn(ShaderStage, u64, u64) -> Option<Result<Registration, TraceId>>;

/// The store's registered content of the header the title bound, read whole under the current
/// mapping and entered at the stage's own entry, as the walk's program source checks it.
fn store_content(kind: u8, header: u64, entry: u64) -> Result<u64, TraceId> {
    let generation = crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire);
    let read = |at: u64, out: &mut [u8]| crate::mem::copy_checked_diagnostic(at, out, generation);
    let packet = packet_header(header, kind, &read, &read).map_err(|_| HEADER_UNREAD)?;
    if !packet.complete || packet.entry != entry {
        return Err(HEADER_ENTRY);
    }
    super::super::store_client::registered_content(packet).ok_or(STORE_ABSENT)
}

/// The shader reader's registration of a bound stage, its content stamped once per generation.
fn registered(stage: ShaderStage, header: u64, entry: u64) -> Option<Result<Registration, TraceId>> {
    stage.registration(header, entry, |kind| store_content(kind, header, entry))
        .map(|held| held.map(|(wrapper, origin, content)| Registration { wrapper, origin, content }))
}

/// A stage from the members' agreed reader value, with the wrapper and content identity of the
/// registration the reader bound it from. Every header pair the members hold for the stage must
/// come from that registration. A pixel stage the title left unbound is none.
fn bound_stage(
    pixel: bool, value: Result<Value, TraceId>, pairs: &[Result<Value, TraceId>], receipt: Result<u64, TraceId>,
    lookup: Lookup<'_>,
) -> Result<(Option<Stage>, u64), TraceId> {
    let value = value?;
    let serial = receipt?;
    let (header, entry) = match value {
        Value::Stage(None) if pixel => return Ok((None, serial)),
        Value::ShaderStage { stage, header, entry } if matches!(stage, ShaderStage::Pixel) == pixel => (header, entry),
        _ => return Err(VALUE_UNCONVERTED),
    };
    let kind = if pixel { ShaderStage::Pixel } else { ShaderStage::Vertex };
    // A stage value with no registration behind it has no wrapper or content to give.
    let held = lookup(kind, header, entry).ok_or(VALUE_UNCONVERTED)??;
    if pairs.iter().any(|pair| matches!(pair, Ok(Value::HeaderPair { stage, origin, .. })
        if matches!(stage, ShaderStage::Pixel) == pixel && *origin != held.origin))
    {
        return Err(ORIGIN_DIFFERS);
    }
    let content_hash = match held.content {
        Ok(value) => Field::Read { value, class: Class::Title, version: Version::Receipt(serial) },
        Err(trace) => Field::Unreadable { field: if pixel { "stage.pixel.content_hash" } else { "stage.vertex.content_hash" }, trace },
    };
    Ok((Some(Stage { wrapper: held.wrapper, header, entry, content_hash }), serial))
}

/// A header-pair input of one stage, versioned by the pair's own origin.
fn header<T>(
    field: &'static str, pixel: bool, value: Result<Value, TraceId>, input: impl FnOnce(HeaderInput) -> Option<T>,
) -> Field<T> {
    typed(field, value, |value| match value {
        Value::HeaderPair { stage, origin, input: held } if matches!(stage, ShaderStage::Pixel) == pixel => {
            input(held).map(|value| (value, Class::HeaderPair, Version::HeaderPair(origin)))
        }
        _ => None,
    })
}

/// The raster constructor `+902357` puts `(mode | cull) & 7` in the low bits of the control word
/// `+911900` emits (`packet::raster_output`, checked against the title's preset bytes; the packet
/// comparator holds cull at `word & 3` and the winding at `word & 4`). Bit 0 culls front faces,
/// bit 1 back faces, and bit 2 makes clockwise the front face. The setups build class `k` with cull
/// selector `k`, so a selector above 2 is outside the checked range and stays unconverted.
const CULL_SELECTORS: u32 = 2;

fn raster_faces(mode: Result<Value, TraceId>, cull: Result<Value, TraceId>) -> Result<(vk::CullModeFlags, vk::FrontFace), TraceId> {
    let (Value::U32(mode), Value::U32(cull)) = (mode?, cull?) else { return Err(VALUE_UNCONVERTED) };
    if cull > CULL_SELECTORS {
        return Err(VALUE_UNCONVERTED);
    }
    let low = (mode | cull) & 7;
    let mut faces = vk::CullModeFlags::NONE;
    if low & 1 != 0 {
        faces |= vk::CullModeFlags::FRONT;
    }
    if low & 2 != 0 {
        faces |= vk::CullModeFlags::BACK;
    }
    let front = if low & 4 != 0 { vk::FrontFace::CLOCKWISE } else { vk::FrontFace::COUNTER_CLOCKWISE };
    Ok((faces, front))
}

/// One material index's program inputs, from the readers of the members its runs hold. A bound
/// stage takes the wrapper and content identity of its registration from `lookup`; a pixel stage
/// the title left unbound is read as none.
fn material_run(
    material: Field<u64>, members: &[NativeMember], receipt: Result<u64, TraceId>, readers: &dyn Readers,
    lookup: Lookup<'_>,
) -> MaterialRun {
    let value = |name| agreed(members, name, readers);
    let vs_wave = value("spec.vertex.wave_size");
    let [ps_wave, ps_inputs, ps_colors, ps_early] =
        ["spec.pixel.wave_size", "spec.pixel.input_address", "spec.pixel.color_export_formats", "spec.pixel.early_tests"].map(value);
    let faces = raster_faces(value("dynamic.state.raster.mode"), value("dynamic.state.raster.cull"));
    let vertex = match bound_stage(false, value("stage.vertex"), &[vs_wave], receipt, lookup) {
        Ok((Some(value), serial)) => Field::Read { value, class: Class::Title, version: Version::Receipt(serial) },
        Ok((None, _)) => Field::Unreadable { field: "stage.vertex", trace: VALUE_UNCONVERTED },
        Err(trace) => Field::Unreadable { field: "stage.vertex", trace },
    };
    let pixel = match bound_stage(true, value("stage.pixel"), &[ps_wave, ps_inputs, ps_colors, ps_early], receipt, lookup) {
        Ok((value, serial)) => Field::Read { value, class: Class::Title, version: Version::Receipt(serial) },
        Err(trace) => Field::Unreadable { field: "stage.pixel", trace },
    };
    MaterialRun {
        material,
        vertex,
        pixel,
        vs_wave_size: header("spec.vertex.wave_size", false, vs_wave, |input| match input {
            HeaderInput::WaveSize(size) => Some(size),
            _ => None,
        }),
        ps_wave_size: header("spec.pixel.wave_size", true, ps_wave, |input| match input {
            HeaderInput::WaveSize(size) => Some(size),
            _ => None,
        }),
        ps_input_address: header("spec.pixel.input_address", true, ps_inputs, |input| match input {
            HeaderInput::InputAddress(address) => Some(address),
            _ => None,
        }),
        ps_color_exports: header("spec.pixel.color_export_formats", true, ps_colors, |input| match input {
            HeaderInput::ColorExportFormats(formats) => Some(formats),
            _ => None,
        }),
        ps_early_tests: header("spec.pixel.early_tests", true, ps_early, |input| match input {
            HeaderInput::EarlyTests { enabled, exports } => Some(EarlyTests {
                enabled,
                depth: exports.depth,
                stencil_test: exports.stencil_test,
                stencil_op: exports.stencil_op,
                coverage_to_mask: exports.coverage_to_mask,
                sample_mask: exports.sample_mask,
                z_format: exports.z_format,
            }),
            _ => None,
        }),
        // Both come from the one constructor recipe every member's preset joined to, with the receipt.
        cull: title("dynamic.state.raster.cull", receipt, faces.map(|(cull, _)| cull)),
        front: title("dynamic.state.raster.mode", receipt, faces.map(|(_, front)| front)),
    }
}

/// One material run a material index, in index order. Runs of one index that name different
/// materials leave its identity unread.
pub(super) fn material_runs(prepared: &Prepared<'_>, receipt: Result<u64, TraceId>, readers: &dyn Readers, out: &mut Vec<MaterialRun>) {
    runs_with(prepared, receipt, readers, out, &registered);
}

fn runs_with(
    prepared: &Prepared<'_>, receipt: Result<u64, TraceId>, readers: &dyn Readers, out: &mut Vec<MaterialRun>, lookup: Lookup<'_>,
) {
    out.clear();
    let (mut i, mut end) = (0, 0);
    while let Some(first) = prepared.runs.get(i) {
        let start = end;
        let mut identity = prepared.materials.get(i).map_or(Field::Unreadable { field: "material.identity", trace: SLOT_SNAPSHOT }, |m| m.identity);
        while prepared.runs.get(i).is_some_and(|run| run.material == first.material) {
            if prepared.materials.get(i).is_none_or(|m| m.identity != identity) {
                identity = Field::Unreadable { field: "material.identity", trace: MATERIAL_DIFFERS };
            }
            end += prepared.members[end..].iter().take_while(|m| usize::from(m.run) == i).count();
            i += 1;
        }
        out.push(material_run(identity, &prepared.members[start..end], receipt, readers, lookup));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const VS: u64 = 0x3000;
    const PS: u64 = 0x5000;
    const VS_ORIGIN: ProgramOrigin = ProgramOrigin { header: VS, from: 1, through: 2 };
    const PS_ORIGIN: ProgramOrigin = ProgramOrigin { header: PS, from: 3, through: 4 };
    const SERIAL: u64 = 9;
    const MATERIAL: Field<u64> = Field::Read { value: 0x505, class: Class::Title, version: Version::Receipt(SERIAL) };

    struct Fields(Vec<(&'static str, GameField<Value>)>);

    impl Readers for Fields {
        fn field(&self, name: &'static str) -> Option<usize> { self.0.iter().position(|(held, _)| *held == name) }
        fn value(&self, _: u16, field: usize) -> GameField<Value> { self.0[field].1 }
    }

    impl Fields {
        fn set(mut self, name: &'static str, value: GameField<Value>) -> Self {
            match self.0.iter_mut().find(|(held, _)| *held == name) {
                Some(field) => field.1 = value,
                None => self.0.push((name, value)),
            }
            self
        }
    }

    fn member(bit: u16) -> NativeMember {
        NativeMember {
            walk: WalkTitle { section: 0x10, descriptor: 0x20, context: 0x30, encoder: 0x40, cb: 0x50 },
            bit,
            run: 0,
            offset: Field::unreadable("member.offset", "fixture", 0),
            draw: Field::unreadable("member.draw", "fixture", 0),
            modifier: Field::unreadable("member.modifier", "fixture", 0),
            instance_location: Field::unreadable("member.instance_location", "fixture", 0),
        }
    }

    fn stage(stage: ShaderStage, header: u64) -> GameField<Value> {
        GameField::Read(Value::ShaderStage { stage, header, entry: header - 0x100 })
    }

    fn pair(stage: ShaderStage, origin: ProgramOrigin, input: HeaderInput) -> GameField<Value> {
        GameField::Read(Value::HeaderPair { stage, origin, input })
    }

    fn receipted<T>(value: T) -> Field<T> {
        Field::Read { value, class: Class::Title, version: Version::Receipt(SERIAL) }
    }

    fn fields() -> Fields {
        let early = HeaderInput::early_tests((1 << 12) | 1, 1).unwrap();
        Fields(vec![
            ("stage.vertex", stage(ShaderStage::Vertex, VS)),
            ("stage.pixel", stage(ShaderStage::Pixel, PS)),
            ("spec.vertex.wave_size", pair(ShaderStage::Vertex, VS_ORIGIN, HeaderInput::WaveSize(32))),
            ("spec.pixel.wave_size", pair(ShaderStage::Pixel, PS_ORIGIN, HeaderInput::WaveSize(64))),
            ("spec.pixel.early_tests", pair(ShaderStage::Pixel, PS_ORIGIN, early)),
        ])
    }

    /// The registrations the reader holds: each header's own wrapper, origin and content.
    fn held(_: ShaderStage, header: u64, entry: u64) -> Option<Result<Registration, TraceId>> {
        let (wrapper, origin) = match header {
            VS => (0x8000, VS_ORIGIN),
            PS => (0x8010, PS_ORIGIN),
            _ => return None,
        };
        assert_eq!(entry, header - 0x100);
        Some(Ok(Registration { wrapper, origin, content: Ok(header ^ 0xc0de) }))
    }

    fn run(readers: &Fields, receipt: Result<u64, TraceId>, lookup: Lookup<'_>) -> MaterialRun {
        material_run(MATERIAL, &[member(0), member(1)], receipt, readers, lookup)
    }

    #[test]
    fn bound_stages_take_their_registered_wrapper_and_content_and_early_tests_their_pair() {
        let m = run(&fields(), Ok(SERIAL), &held);
        assert_eq!(m.vertex, receipted(Stage { wrapper: 0x8000, header: VS, entry: VS - 0x100, content_hash: receipted(VS ^ 0xc0de) }));
        assert_eq!(m.pixel, receipted(Some(Stage { wrapper: 0x8010, header: PS, entry: PS - 0x100, content_hash: receipted(PS ^ 0xc0de) })));
        assert_eq!(m.ps_early_tests, Field::Read {
            value: EarlyTests {
                enabled: true, depth: true, stencil_test: false, stencil_op: false, coverage_to_mask: false, sample_mask: false,
                z_format: 1,
            },
            class: Class::HeaderPair,
            version: Version::HeaderPair(PS_ORIGIN),
        });
        // An unbound pixel stage is none and is never looked up.
        let unbound = fields().set("stage.pixel", GameField::Read(Value::Stage(None)));
        let vertex_only = |stage, header, entry| {
            assert_eq!(stage, ShaderStage::Vertex, "an unbound stage has no registration");
            held(stage, header, entry)
        };
        let m = run(&unbound, Ok(SERIAL), &vertex_only);
        assert_eq!(m.pixel, receipted(None));
        assert!(matches!(m.vertex, Field::Read { value: Stage { wrapper: 0x8000, .. }, .. }));
    }

    #[test]
    fn a_stage_without_its_own_registration_or_receipt_stays_unread_by_name() {
        // No registration behind the value: no wrapper or content is made up.
        let m = run(&fields(), Ok(SERIAL), &|_, _, _| None);
        assert!(matches!(m.vertex, Field::Unreadable { field: "stage.vertex", trace } if trace == VALUE_UNCONVERTED));
        assert!(matches!(m.pixel, Field::Unreadable { field: "stage.pixel", trace } if trace == VALUE_UNCONVERTED));
        // A registration the reader refuses keeps the reader's reason.
        let retired = TraceId { reason: "shader_header_retired", next_rva: 0xb8ef00 };
        let m = run(&fields(), Ok(SERIAL), &|_, _, _| Some(Err(retired)));
        assert!(matches!(m.vertex, Field::Unreadable { trace, .. } if trace == retired));
        // A content the store does not hold leaves the stage read and its content unread.
        let miss = |stage, header, entry| held(stage, header, entry).map(|held| held.map(|held| Registration { content: Err(STORE_ABSENT), ..held }));
        let m = run(&fields(), Ok(SERIAL), &miss);
        assert!(matches!(m.pixel, Field::Read { value: Some(Stage {
            wrapper: 0x8010, content_hash: Field::Unreadable { field: "stage.pixel.content_hash", trace }, ..
        }), .. } if trace == STORE_ABSENT));
        // A header pair from another registration of the same header is not this stage's.
        let later = ProgramOrigin { from: 5, through: 6, ..PS_ORIGIN };
        let mixed = fields().set("spec.pixel.wave_size", pair(ShaderStage::Pixel, later, HeaderInput::WaveSize(64)));
        let m = run(&mixed, Ok(SERIAL), &held);
        assert!(matches!(m.pixel, Field::Unreadable { field: "stage.pixel", trace } if trace == ORIGIN_DIFFERS));
        assert!(matches!(m.vertex, Field::Read { .. }));
        // A stage value of the other kind is not this stage.
        let swapped = fields().set("stage.vertex", stage(ShaderStage::Pixel, PS));
        assert!(matches!(run(&swapped, Ok(SERIAL), &held).vertex, Field::Unreadable { trace, .. } if trace == VALUE_UNCONVERTED));
        // Without the walk's receipt nothing is looked up or read.
        let lost = TraceId { reason: "generation_changed", next_rva: 0x910f7e };
        let m = run(&fields(), Err(lost), &|_, _, _| panic!("an unproved walk reads no registration"));
        assert!(matches!(m.vertex, Field::Unreadable { trace, .. } if trace == lost));
        assert!(matches!(m.pixel, Field::Unreadable { trace, .. } if trace == lost));
        // Early tests from a vertex pair are not the pixel stage's.
        let early = HeaderInput::early_tests(1 << 12, 0).unwrap();
        let wrong = fields().set("spec.pixel.early_tests", pair(ShaderStage::Vertex, VS_ORIGIN, early));
        assert!(matches!(run(&wrong, Ok(SERIAL), &held).ps_early_tests, Field::Unreadable { trace, .. } if trace == VALUE_UNCONVERTED));
    }

    fn raster(mode: GameField<Value>, cull: GameField<Value>) -> Fields {
        fields().set("dynamic.state.raster.mode", mode).set("dynamic.state.raster.cull", cull)
    }

    fn u32(value: u32) -> GameField<Value> { GameField::Read(Value::U32(value)) }

    #[test]
    fn the_constructors_mode_and_cull_type_the_materials_cull_and_front_face_with_the_receipt() {
        let (none, front, back) = (vk::CullModeFlags::NONE, vk::CullModeFlags::FRONT, vk::CullModeFlags::BACK);
        let (ccw, cw) = (vk::FrontFace::COUNTER_CLOCKWISE, vk::FrontFace::CLOCKWISE);
        for (mode, cull, faces, winding) in [
            (0, 0, none, ccw), (0, 1, front, ccw), (0, 2, back, ccw), (4, 2, back, cw), (4, 0, none, cw),
            // The polygon recipe (`mode` 0x20) keeps no cull bit; mode's own low bits reach the word too.
            (0x20, 0, none, ccw), (1, 2, vk::CullModeFlags::FRONT_AND_BACK, ccw),
        ] {
            let m = run(&raster(u32(mode), u32(cull)), Ok(SERIAL), &held);
            assert_eq!((m.cull, m.front), (receipted(faces), receipted(winding)), "mode {mode:#x} cull {cull}");
        }
    }

    #[test]
    fn a_cull_or_front_face_without_an_exact_constructor_word_stays_unread_by_name() {
        let unread = |m: &MaterialRun, want: TraceId| {
            assert!(matches!(m.cull, Field::Unreadable { field: "dynamic.state.raster.cull", trace } if trace == want));
            assert!(matches!(m.front, Field::Unreadable { field: "dynamic.state.raster.mode", trace } if trace == want));
        };
        // No raster reader field: nothing is assumed.
        unread(&run(&fields(), Ok(SERIAL), &held), FIELD_ABSENT);
        // A selector outside the constructor's checked range, or a value of another form.
        unread(&run(&raster(u32(0), u32(3)), Ok(SERIAL), &held), VALUE_UNCONVERTED);
        unread(&run(&raster(GameField::Read(Value::I32(0)), u32(2)), Ok(SERIAL), &held), VALUE_UNCONVERTED);
        unread(&run(&raster(u32(0), GameField::Read(Value::Bool(true))), Ok(SERIAL), &held), VALUE_UNCONVERTED);
        // The reader's own refusal is kept: an unjoined preset is never culled or wound by default.
        let fallback = TraceId { reason: "fallback_preset_unjoined", next_rva: 0x911900 };
        unread(&run(&raster(u32(0), GameField::Unreadable(fallback)), Ok(SERIAL), &held), fallback);
        unread(&run(&raster(GameField::Unreadable(fallback), u32(2)), Ok(SERIAL), &held), fallback);
        // Without the walk's receipt nothing is typed.
        let lost = TraceId { reason: "generation_changed", next_rva: 0x910f7e };
        unread(&run(&raster(u32(0), u32(2)), Err(lost), &|_, _, _| None), lost);
        // Members whose presets joined different recipes do not agree on one.
        struct Split(Fields);
        impl Readers for Split {
            fn field(&self, name: &'static str) -> Option<usize> { self.0.field(name) }
            fn value(&self, bit: u16, field: usize) -> GameField<Value> {
                match self.0.0[field] {
                    ("dynamic.state.raster.cull", _) if bit == 1 => u32(1),
                    (_, value) => value,
                }
            }
        }
        let split = material_run(MATERIAL, &[member(0), member(1)], Ok(SERIAL), &Split(raster(u32(0), u32(2))), &held);
        unread(&split, VALUE_DIFFERS);
        // The same members agreeing still type it.
        let agreed = material_run(MATERIAL, &[member(0), member(2)], Ok(SERIAL), &Split(raster(u32(0), u32(2))), &held);
        assert_eq!(agreed.cull, receipted(vk::CullModeFlags::BACK));
    }
}
