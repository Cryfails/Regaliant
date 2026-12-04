use ash::vk;

use super::derive::{derive, DerivedMember, DerivedRun};
use super::record::*;
use super::super::readers::{IndirectRecordCopy, ProgramOrigin, WalkTitle};

pub(super) fn title<T>(value: T) -> Field<T> {
    Field::Read { value, class: Class::Title, version: Version::Receipt(1) }
}

pub(super) fn card<T>(value: T) -> Field<T> {
    Field::Read { value, class: Class::CardData, version: Version::Reaching { mapping: 1, generation: 2 } }
}

fn unreadable<T>(field: &'static str) -> Field<T> {
    Field::unreadable(field, "fixture_missing", 0x123)
}

fn header<T>(h: u64, value: T) -> Field<T> {
    Field::Read {
        value, class: Class::HeaderPair, version: Version::HeaderPair(ProgramOrigin { header: h, from: 1, through: 2 }),
    }
}

pub(super) fn resolved_defaults() -> [DefaultRow; 10] {
    let mut rows = DEFAULTS;
    for (i, row) in rows.iter_mut().enumerate() {
        let value = match i {
            4 => 1,
            5 => u64::MAX,
            _ => 0,
        };
        row.source = DefaultSource::HostConstant { value, why: "synthetic fixed state" };
    }
    rows
}

pub(super) struct Fixture {
    pub family: Family,
    pub identity: Field<WalkTitle>,
    pub technique: Field<u32>,
    pub materials: Vec<MaterialRun>,
    pub runs: Vec<StateRun<'static>>,
    pub members: Vec<NativeMember>,
    pub state: WalkState,
}

impl Fixture {
    pub fn new(count: usize) -> Self {
        let area = vk::Rect2D { extent: vk::Extent2D { width: 64, height: 64 }, ..Default::default() };
        let depth = View { view: 10, backing: 20, format: vk::Format::D32_SFLOAT, aspects: vk::ImageAspectFlags::DEPTH };
        let stage = Stage { wrapper: 1, header: 3, entry: 4, content_hash: title(5) };
        let index = [0x2000, 0, 256, 0];
        let mut vsharp = [[0u32; 4]; 11];
        vsharp[0] = index;
        let publication = IndirectRecordCopy::test_publication();
        let identity = WalkTitle { section: 1, descriptor: 2, context: 3, encoder: 4, cb: 5 };
        Self {
            family: Family { rva: SHADOW_WALK, kind: 0, mask: 99, single_mask: true, draw_index: 0 },
            identity: title(identity),
            technique: title(0),
            members: (0..count).map(|bit| NativeMember {
                walk: identity,
                run: 0,
                bit: bit as u16,
                offset: title(bit as u32 * 20),
                draw: Field::Read {
                    value: MemberDraw { base: 0x2000, words: DrawWords([6, 2, bit as u32, (-5i32) as u32, 0x20011]) },
                    class: Class::CardData,
                    version: Version::A10(publication),
                },
                modifier: title(4 | (2 << 19)),
                instance_location: title(0x8e),
            }).collect(),
            runs: vec![StateRun {
                material: 0, state_address: title(0x1000), root: title(0x3000),
                stream: card(VertexStream { vsharp, pointer: 0x4000 }),
                index_descriptor: card(index), ordinary: title(true),
                slots: [
                    card(RootSlot { address: 0x5000, bytes: &[1, 2, 3, 4, 9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }),
                    unreadable("slot.material"),
                    unreadable("slot.mesh"),
                    unreadable("slot.resources"),
                    unreadable("slot.instances"),
                ],
            }],
            materials: vec![MaterialRun {
                material: title(10), vertex: title(stage), pixel: title(None),
                vs_wave_size: header(3, 64),
                ps_wave_size: unreadable("spec.pixel.wave_size"),
                ps_input_address: unreadable("spec.pixel.input_address"),
                ps_color_exports: unreadable("spec.pixel.color_export_formats"),
                ps_early_tests: unreadable("spec.pixel.early_tests"),
                mrt_class: unreadable("spec.pixel.mrt_number_class"),
                early_ok: unreadable("spec.pixel.early_ok"),
                cull: title(vk::CullModeFlags::BACK), front: title(vk::FrontFace::CLOCKWISE),
            }],
            state: WalkState {
                configured: title(ConfiguredPass {
                    depth_view: Some(10), depth_format: Some(depth.format), samples: vk::SampleCountFlags::TYPE_1,
                    extent: area.extent, color_count: 0,
                }),
                attachments: title(Attachments { depth_stencil: Some(depth), colors: [None; COLOR_SLOTS] }),
                area: title(area), samples: title(vk::SampleCountFlags::TYPE_1), color_count: title(0),
                load_store: title(LoadStore { load: vk::AttachmentLoadOp::LOAD, store: vk::AttachmentStoreOp::STORE }),
                layers: title(1), resolve: title(false),
                viewport: title([0f32, 64., 64., -64., 0., 1.].map(f32::to_bits)), scissor: title(area),
                topology: title(4), depth_test: title(true), depth_write: title(true), depth_compare: title(1),
                stencil_test: title(false), stencil: [unreadable("stencil.front"), unreadable("stencil.back")],
                depth_bias_enable: title(false), depth_bias: unreadable("depth.bias"), line_width: unreadable("line_width"),
                depth_bounds: unreadable("depth.bounds"), colors: [unreadable("blend.color"); COLOR_SLOTS],
                blend_constants: unreadable("blend.constants"), logic_op: unreadable("blend.logic_op"),
            },
        }
    }

    pub fn walk(&self) -> NativeWalk<'_> {
        NativeWalk {
            family: self.family, identity: self.identity, technique: self.technique, state: self.state,
            defaults: &[], setter_census: super::super::setters::Summary::fixture(None),
            materials: &self.materials, runs: &self.runs, members: &self.members,
        }
    }

    fn derive(&self) -> Result<(DerivedRun, DerivedMember), NotOwned> {
        let mut runs = [DerivedRun::default(); 1];
        let mut members = [DerivedMember::default(); 64];
        derive(&self.walk(), &resolved_defaults(), &mut runs, &mut members)?;
        Ok((runs[0], members[0]))
    }
}

fn assert_refused(fixture: &Fixture, field: &'static str) {
    assert_eq!(fixture.derive().err().map(|reason| reason.field), Some(field));
}

#[test]
fn line_width_uses_the_censused_console_reset() {
    use super::super::setters::{Field as SetterField, Summary};
    let mut fixture = Fixture::new(2);
    fixture.state.line_width = title(2f32.to_bits());
    let state = |setter_census| {
        let walk = NativeWalk { setter_census, ..fixture.walk() };
        derive(&walk, &resolved_defaults(), &mut [DerivedRun::default(); 1], &mut [DerivedMember::default(); 64])
    };
    assert_eq!(state(Summary::fixture(None)).unwrap().line_width, 1f32.to_bits());
    for (summary, reason) in [
        (Summary::default(), "console_reset_census_off"),
        (Summary::fixture(Some(SetterField::LineWidth)), "console_reset_setter_seen"),
    ] {
        assert_eq!(state(summary).err(), Some(NotOwned::at(LINE_WIDTH_DEFAULT.field, reason, 0)));
    }
}

#[test]
fn r1_consumed_fields_fail_closed_without_readers_or_census() {
    let fixture = Fixture::new(2);
    let walk = NativeWalk { setter_census: Default::default(), ..fixture.walk() };
    for (i, row) in DEFAULTS.iter().enumerate() {
        let mut table = resolved_defaults();
        table[i] = *row;
        let result = derive(&walk, &table, &mut [], &mut []);
        let expected = match row.source {
            DefaultSource::ConsoleReset { .. } => "console_reset_census_off",
            DefaultSource::GameWord { .. } => "constructor_word_unavailable",
            DefaultSource::Unreadable(reason) => reason,
            DefaultSource::HostConstant { .. } => continue,
        };
        assert_eq!(result.err(), Some(NotOwned::at(row.field, expected, 0)));
    }
    macro_rules! missing {
        ($($($field:ident).+ => $name:literal),+ $(,)?) => {$({
            let mut f = Fixture::new(2);
            f.$($field).+ = unreadable($name);
            assert_refused(&f, $name);
        })+}
    }
    missing!(
        identity => "walk.identity", technique => "walk.technique",
        state.configured => "pass.attachments.configured",
        state.attachments => "pass.attachments", state.area => "pass.attachments.area",
        state.samples => "pass.attachments.samples", state.color_count => "pass.attachments.color_count",
        state.load_store => "pass.attachments.load_store", state.viewport => "dynamic.state.viewport",
        state.layers => "pass.attachments.layers", state.resolve => "pass.attachments.resolve",
        state.scissor => "dynamic.state.scissor", state.topology => "pipeline.topology",
        state.depth_test => "dynamic.state.depth.test", state.depth_write => "dynamic.state.depth.write",
        state.depth_compare => "dynamic.state.depth.compare", state.stencil_test => "dynamic.state.stencil.test",
        state.depth_bias_enable => "dynamic.state.raster.depth_bias_enable",
    );
    macro_rules! missing_run_field {
        ($($group:ident[$i:literal].$field:ident => $name:literal),+ $(,)?) => {$({
            let mut f = Fixture::new(2);
            f.$group[$i].$field = unreadable($name);
            assert_refused(&f, $name);
        })+}
    }
    missing_run_field!(
        runs[0].state_address => "state.address", runs[0].root => "bindings.root",
        runs[0].stream => "stream.selection", runs[0].index_descriptor => "index.descriptor",
        runs[0].ordinary => "stream.ordinary",
        materials[0].material => "material.identity", materials[0].vertex => "stage.vertex",
        materials[0].pixel => "stage.pixel", materials[0].vs_wave_size => "spec.vertex.wave_size",
        materials[0].cull => "dynamic.state.raster.cull", materials[0].front => "dynamic.state.raster.mode",
        members[1].offset => "argument.offset", members[1].draw => "argument.words",
        members[1].modifier => "argument.modifier", members[1].instance_location => "argument.instance_location",
    );
    let mut f = Fixture::new(2);
    f.state.depth_bias_enable = title(true);
    assert_refused(&f, "depth.bias");
    f.state.depth_bias_enable = title(false);
    f.state.stencil_test = title(true);
    assert_refused(&f, "stencil.front");
    f.state.stencil_test = title(false);
    f.members[1].walk.cb += 1;
    assert_refused(&f, "member.walk_identity");
}

#[test]
fn r2_index_width_and_checked_range() {
    let mut f = Fixture::new(2);
    assert_eq!(f.derive().unwrap().0.index.width, 2);
    f.runs[0].ordinary = title(false);
    f.runs[0].index_descriptor = title([0x2000, 0x40003, 7, 0]);
    let derived = f.derive().unwrap().0.index;
    assert_eq!((derived.base, derived.width, derived.count), (0x300002000, 4, 7));
    f.runs[0].index_descriptor = title([0x2000, 0x40003, 6, 0]);
    assert_refused(&f, "bounds");
    if let Field::Read { value, .. } = &mut f.members[1].draw {
        value.words.0[2] = u32::MAX;
    }
    assert_refused(&f, "bounds");
}

#[test]
fn r3_stream_checks_the_pointer_alias_and_inline_index() {
    for (fault, reason) in ["stream_null", "stream_alias", "stream_inline_index"].into_iter().enumerate() {
        let mut f = Fixture::new(2);
        if let Field::Read { value, .. } = &mut f.runs[0].stream {
            match fault {
                0 => value.pointer = 0,
                1 => value.vsharp[9][3] = 1,
                _ => value.vsharp[0][2] = 0,
            }
        }
        assert_eq!(f.derive().err().unwrap().trace, reason);
    }
}

#[test]
fn r4_frozen_words_keep_signed_vertex_offset_and_full_instance() {
    let f = Fixture::new(2);
    assert_eq!(DrawWords(f.derive().unwrap().1.words).expanded(), (6, 2, 0, -5, 0x20011));
}

#[test]
fn r5_color_state_and_pixel_key_are_conditional() {
    let mut f = Fixture::new(2);
    let key = f.derive().unwrap().0.key;
    assert_eq!((key.ps_hash, key.spec.ps), (0, None));
    f.materials[0].mrt_class = title([2; COLOR_SLOTS]);
    f.materials[0].early_ok = title(true);
    assert_eq!(f.derive().unwrap().0.key, key);
    f.state.color_count = title(1);
    assert_refused(&f, "blend.color");
    f.state.colors[0] = title(Color { enable: false, control: 0, write_mask: 15 });
    assert_refused(&f, "blend.constants");
    f.state.blend_constants = title([0; 4]);
    let pixel = Stage { wrapper: 11, header: 12, entry: 13, content_hash: title(14) };
    f.materials[0].pixel = title(Some(pixel));
    assert_refused(&f, "spec.pixel.wave_size");
    f.materials[0].ps_wave_size = header(12, 32);
    f.materials[0].ps_input_address = header(12, 4);
    f.materials[0].ps_color_exports = header(12, [0; COLOR_SLOTS]);
    f.materials[0].ps_early_tests = header(12, EarlyTests {
        enabled: true, depth: true, stencil_test: false, stencil_op: false,
        coverage_to_mask: false, sample_mask: false, z_format: 1,
    });
    f.materials[0].mrt_class = unreadable("spec.pixel.mrt_number_class");
    assert_refused(&f, "spec.pixel.mrt_number_class");
    f.materials[0].mrt_class = title([2; COLOR_SLOTS]);
    f.materials[0].early_ok = unreadable("spec.pixel.early_ok");
    assert_refused(&f, "spec.pixel.early_ok");
    f.materials[0].early_ok = title(true);
    assert_eq!(f.derive().unwrap().0.key.spec.ps.unwrap().mrt_class, Some([2; COLOR_SLOTS]));
}
