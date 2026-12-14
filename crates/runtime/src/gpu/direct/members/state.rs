//! The walk's pass state from its members' reader projections at close.
//!
//! A field is typed only where the readers' value converts to the record's form exactly: the
//! topology (the assembly reader's Vulkan value taken back to the one console selector that maps
//! to it), each colour slot (the blend reader's control word with its target mask nibble), the
//! blend constants and the pass attachment fields the pass reader decodes: the area, the colour
//! count, load/store, resolve and the empty attachment set. Every member's value must agree, and
//! the version is the members' own receipt. A bound attachment set needs native views the reader
//! cannot name, and the samples and layers are refused there, so those keep the reader's trace;
//! the configured pass names the first of its inputs that blocks it.
//! A field with no exact form names the first reader input that blocks it, or stays unconverted
//! when every input reads: the depth and stencil words (the `+90245b` constructor arguments have no
//! decoded meaning), the depth bias (two floats, no clamp), the viewport (the Y sign the helper at
//! `+1d1f480` forms is unobserved) and the scissor (the final intersection is unproved).

use ash::vk;

use super::*;
use super::super::record::{Attachments, Color, LoadStore};
use super::super::super::tables;

/// A pass state field under its own name with no exact form here: a read value stays unconverted
/// and a refusal keeps the reader's own trace.
fn pass<T>(field: &'static str, members: &[NativeMember], readers: &dyn Readers) -> Field<T> {
    typed(field, agreed(members, field, readers), |_| None)
}

/// The receipt of a member's projections: its issue's reaching snapshot, which every title field
/// of the member carries.
fn serial<T>(field: &Field<T>) -> Result<u64, TraceId> {
    match field {
        Field::Read { version: Version::Receipt(serial), .. } => Ok(*serial),
        Field::Read { .. } => Err(VALUE_UNCONVERTED),
        Field::Unreadable { trace, .. } => Err(*trace),
    }
}

/// Every member's receipt must be proved; the version is the last issue's, through which the
/// agreed value held.
fn receipt(members: &[NativeMember]) -> Result<u64, TraceId> {
    let mut last = Err(NO_MEMBERS);
    for m in members {
        last = Ok(serial(&m.offset).or_else(|trace| serial(&m.instance_location).map_err(|_| trace))?);
    }
    last
}

/// The one console primitive selector `tables::primitive_topology` maps to the assembly reader's
/// Vulkan value. The table is one to one on the selectors it admits, so the value goes back
/// exactly; a value no selector or more than one selector gives is not taken.
fn console_topology(raw: u32) -> Option<u32> {
    let topology = vk::PrimitiveTopology::from_raw(i32::try_from(raw).ok()?);
    let mut selectors = (0..64).filter(|&selector| tables::primitive_topology(selector) == Ok(topology));
    let selector = selectors.next()?;
    selectors.next().is_none().then_some(selector)
}

/// The blend reader's whole control word per slot (`CB_BLENDn_CONTROL` fields).
const CONTROLS: [&str; 8] = [
    "blend.control.0", "blend.control.1", "blend.control.2", "blend.control.3",
    "blend.control.4", "blend.control.5", "blend.control.6", "blend.control.7",
];
/// The setter's target mask, a nibble per slot in `CB_TARGET_MASK` order (the reader's lower leaf).
const TARGET_MASK: &str = "write.masks";
const CONSTANTS: [&str; 4] = ["blend.constant.r", "blend.constant.g", "blend.constant.b", "blend.constant.a"];
const DEPTH_CONSTRUCTOR: [&str; 12] = [
    "dynamic.state.depth_stencil.select_edx", "dynamic.state.depth_stencil.select_ecx",
    "dynamic.state.depth_stencil.select_r8d", "dynamic.state.depth_stencil.select_r9d",
    "dynamic.state.depth_stencil.stack0", "dynamic.state.depth_stencil.stack1",
    "dynamic.state.depth_stencil.stack2", "dynamic.state.depth_stencil.stack3",
    "dynamic.state.depth_stencil.stack4", "dynamic.state.depth_stencil.stack5",
    "dynamic.state.depth_stencil.stack6", "dynamic.state.depth_stencil.stack7",
];
const BIAS: [&str; 2] = ["dynamic.state.raster.bias0", "dynamic.state.raster.bias1"];
const VIEWPORT: [&str; 7] = [
    "dynamic.state.viewport.x0", "dynamic.state.viewport.y0", "dynamic.state.viewport.x1",
    "dynamic.state.viewport.y1", "dynamic.state.viewport.z_scale", "dynamic.state.viewport.z_offset",
    "dynamic.state.viewport.orientation",
];
const SCISSOR: [&str; 5] = [
    "dynamic.state.draw_rect", "dynamic.state.scissor.x0", "dynamic.state.scissor.y0",
    "dynamic.state.scissor.x1", "dynamic.state.scissor.y1",
];
/// What a configured pass holds: the depth owner, its format, the samples, the area and the colour
/// count. The depth owner is a title address, not a native view, so even with every input read the
/// configured pass stays unconverted.
const CONFIGURED: [&str; 5] = [
    "pass.attachments.configured", "pass.attachments.depth.configured_format", "pass.attachments.samples",
    "pass.attachments.area", "pass.attachments.color_count",
];

struct Inputs<'a> {
    members: &'a [NativeMember],
    readers: &'a dyn Readers,
    receipt: Result<u64, TraceId>,
}

impl Inputs<'_> {
    fn value(&self, name: &'static str) -> Result<Value, TraceId> {
        self.receipt.and_then(|_| agreed(self.members, name, self.readers))
    }

    fn word(&self, name: &'static str) -> Result<u32, TraceId> {
        match self.value(name)? {
            Value::U32(word) => Ok(word),
            _ => Err(VALUE_UNCONVERTED),
        }
    }

    fn read<T>(&self, field: &'static str, value: Result<T, TraceId>) -> Field<T> {
        title(field, self.receipt, value)
    }

    /// Why a field with no exact form is unread: the first input that does not read, else unconverted.
    fn gate(&self, inputs: &[&'static str]) -> TraceId {
        inputs.iter().find_map(|&name| self.value(name).err()).unwrap_or(VALUE_UNCONVERTED)
    }

    fn blocked<T>(&self, field: &'static str, inputs: &[&'static str]) -> Field<T> {
        Field::Unreadable { field, trace: self.gate(inputs) }
    }

    /// A pass attachment field through the pass reader's own decoder of its value.
    fn attachment<T>(&self, field: &'static str, decode: impl FnOnce(&Value) -> Option<T>) -> Field<T> {
        self.read(field, self.value(field).and_then(|value| decode(&value).ok_or(VALUE_UNCONVERTED)))
    }

    fn color(&self, slot: usize, mask: Result<u32, TraceId>) -> Field<Color> {
        let control = CONTROLS.get(slot).ok_or(FIELD_ABSENT).and_then(|&name| self.word(name));
        self.read("blend.color", control.and_then(|control| Ok(Color {
            enable: (control >> 30) & 1 != 0,
            control,
            write_mask: ((mask? >> (4 * slot)) & 0xf) as u8,
        })))
    }

    fn constants(&self) -> Field<[u32; 4]> {
        let mut bits = [0; 4];
        let read = CONSTANTS.iter().zip(&mut bits).try_for_each(|(&name, out)| match self.value(name)? {
            Value::FloatBits(value) => {
                *out = value;
                Ok(())
            }
            _ => Err(VALUE_UNCONVERTED),
        });
        self.read("blend.constants", read.map(|()| bits))
    }
}

pub(super) fn pass_state(members: &[NativeMember], readers: &dyn Readers) -> WalkState {
    let inputs = Inputs { members, readers, receipt: receipt(members) };
    let topology = inputs.word("pipeline.topology")
        .and_then(|raw| console_topology(raw).ok_or(VALUE_UNCONVERTED));
    // The constructor's arguments are read once; every depth and stencil word waits on them.
    let depth = inputs.gate(&DEPTH_CONSTRUCTOR);
    let mask = inputs.word(TARGET_MASK);
    WalkState {
        configured: inputs.blocked("pass.attachments.configured", &CONFIGURED),
        // No view is named: only the set with no attachment at all is typed.
        attachments: inputs.attachment("pass.attachments", |value| value.pass_attachments_empty()
            .then_some(Attachments { depth_stencil: None, colors: [None; COLOR_SLOTS] })),
        area: inputs.attachment("pass.attachments.area", Value::pass_area),
        samples: pass("pass.attachments.samples", members, readers),
        load_store: inputs.attachment("pass.attachments.load_store", |value| value.pass_load_store()
            .map(|(load, store)| LoadStore { load, store })),
        layers: pass("pass.attachments.layers", members, readers),
        resolve: inputs.attachment("pass.attachments.resolve", Value::pass_resolve),
        color_count: inputs.attachment("pass.attachments.color_count", Value::pass_color_count),
        viewport: inputs.blocked("dynamic.state.viewport", &VIEWPORT),
        scissor: inputs.blocked("dynamic.state.scissor", &SCISSOR),
        topology: inputs.read("pipeline.topology", topology),
        depth_test: Field::Unreadable { field: "dynamic.state.depth.test", trace: depth },
        depth_write: Field::Unreadable { field: "dynamic.state.depth.write", trace: depth },
        depth_compare: Field::Unreadable { field: "dynamic.state.depth.compare", trace: depth },
        stencil_test: Field::Unreadable { field: "dynamic.state.stencil.test", trace: depth },
        stencil: [
            Field::Unreadable { field: "dynamic.state.stencil.front", trace: depth },
            Field::Unreadable { field: "dynamic.state.stencil.back", trace: depth },
        ],
        depth_bias_enable: pass("dynamic.state.raster.depth_bias_enable", members, readers),
        depth_bias: inputs.blocked("dynamic.state.raster.depth_bias", &BIAS),
        line_width: pass("dynamic.state.raster.line_width", members, readers),
        depth_bounds: pass("raster.depth_bounds", members, readers),
        colors: std::array::from_fn(|slot| inputs.color(slot, mask)),
        blend_constants: inputs.constants(),
        logic_op: pass("blend.logic.op", members, readers),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WALK: WalkTitle = WalkTitle { section: 1, descriptor: 2, context: 3, encoder: 4, cb: 5 };
    const LOST: TraceId = TraceId { reason: "generation_changed", next_rva: 0x910f7e };

    fn members(receipts: &[Result<u64, TraceId>]) -> Vec<NativeMember> {
        receipts.iter().enumerate().map(|(bit, &receipt)| {
            let bit = bit as u16;
            let reading = IssueReading { bit, receipt, draw: Err(TraceId { reason: "draw_unused", next_rva: 0 }) };
            member(WALK, 0, reading, Ok(IssueCall { bit, offset: u32::from(bit) * 20, modifier: 0 }), Ok(0))
        }).collect()
    }

    /// The same projection for every member, but for one member's field when `differ` is set.
    struct Fixed {
        fields: Vec<(&'static str, GameField<Value>)>,
        differ: Option<(u16, &'static str, GameField<Value>)>,
    }

    impl Readers for Fixed {
        fn field(&self, name: &'static str) -> Option<usize> { self.fields.iter().position(|(held, _)| *held == name) }

        fn value(&self, bit: u16, field: usize) -> GameField<Value> {
            let (name, value) = self.fields[field];
            match self.differ {
                Some((at, differ, other)) if at == bit && differ == name => other,
                _ => value,
            }
        }
    }

    fn fixed(fields: Vec<(&'static str, GameField<Value>)>) -> Fixed { Fixed { fields, differ: None } }

    fn word(value: u32) -> GameField<Value> { GameField::Read(Value::U32(value)) }

    fn unread(reason: &'static str) -> GameField<Value> { GameField::Unreadable(TraceId { reason, next_rva: 0x10 }) }

    fn raw(topology: vk::PrimitiveTopology) -> u32 { topology.as_raw() as u32 }

    #[test]
    fn a_reader_topology_goes_back_to_its_one_console_selector_with_the_members_receipt() {
        for selector in 1..=6 {
            assert_eq!(console_topology(raw(tables::primitive_topology(selector).unwrap())), Some(selector));
        }
        let readers = fixed(vec![("pipeline.topology", word(raw(vk::PrimitiveTopology::TRIANGLE_LIST)))]);
        let state = pass_state(&members(&[Ok(7), Ok(9)]), &readers);
        assert!(matches!(state.topology, Field::Read { value: 4, class: Class::Title, version: Version::Receipt(9) }));
        // `derive` maps the selector back to the reader's own value.
        assert_eq!(tables::primitive_topology(4), Ok(vk::PrimitiveTopology::TRIANGLE_LIST));
    }

    #[test]
    fn a_topology_no_selector_gives_differs_or_lacks_a_receipt_stays_unread() {
        for value in [raw(vk::PrimitiveTopology::LINE_LIST_WITH_ADJACENCY), raw(vk::PrimitiveTopology::PATCH_LIST), 0x7fff_ffff, u32::MAX] {
            assert_eq!(console_topology(value), None);
        }
        let unread_as = |readers: &Fixed, receipts: &[Result<u64, TraceId>], want: TraceId| {
            let state = pass_state(&members(receipts), readers);
            assert!(matches!(state.topology, Field::Unreadable { field: "pipeline.topology", trace } if trace == want));
        };
        unread_as(&fixed(vec![("pipeline.topology", word(raw(vk::PrimitiveTopology::PATCH_LIST)))]), &[Ok(7)], VALUE_UNCONVERTED);
        unread_as(&fixed(vec![("pipeline.topology", GameField::Read(Value::I32(3)))]), &[Ok(7)], VALUE_UNCONVERTED);
        let mut readers = fixed(vec![("pipeline.topology", word(3))]);
        unread_as(&readers, &[Ok(7), Err(LOST)], LOST);
        unread_as(&readers, &[], NO_MEMBERS);
        readers.differ = Some((1, "pipeline.topology", word(5)));
        unread_as(&readers, &[Ok(7), Ok(8)], VALUE_DIFFERS);
    }

    #[test]
    fn each_colour_slot_takes_its_control_word_and_target_mask_nibble() {
        // Slot 0 blends with a separate alpha equation; slot 1 is ONE, ZERO, ADD and does not blend.
        let mut readers = fixed(vec![
            ("blend.control.0", word(0x6584_0001)),
            ("blend.control.1", word(0x0001_0001)),
            ("blend.control.2", unread("blend_tail_no_reaching_writer")),
            ("write.masks", word(0xf7)),
            ("blend.constant.r", GameField::Read(Value::FloatBits(1f32.to_bits()))),
            ("blend.constant.g", GameField::Read(Value::FloatBits(0))),
            ("blend.constant.b", GameField::Read(Value::FloatBits(0.5f32.to_bits()))),
            ("blend.constant.a", GameField::Read(Value::FloatBits(1f32.to_bits()))),
        ]);
        let state = pass_state(&members(&[Ok(7)]), &readers);
        assert!(matches!(state.colors[0], Field::Read {
            value: Color { enable: true, control: 0x6584_0001, write_mask: 7 }, class: Class::Title, version: Version::Receipt(7),
        }));
        assert!(matches!(state.colors[1], Field::Read { value: Color { enable: false, control: 0x0001_0001, write_mask: 0xf }, .. }));
        let e = tables::blend_equation(0x6584_0001).unwrap();
        assert_eq!((e.color_op, e.alpha_op), (vk::BlendOp::ADD, vk::BlendOp::REVERSE_SUBTRACT));
        assert!(matches!(state.colors[2], Field::Unreadable { field: "blend.color", trace } if trace.reason == "blend_tail_no_reaching_writer"));
        assert!(matches!(state.colors[3], Field::Unreadable { trace, .. } if trace == FIELD_ABSENT));
        assert!(matches!(state.blend_constants, Field::Read { value, class: Class::Title, .. } if value == [1f32.to_bits(), 0, 0.5f32.to_bits(), 1f32.to_bits()]));
        // No mask, no slot; one constant that is not float bits, no constants.
        readers.fields[3].1 = unread("blend_setter_mask_unreadable_or_changed");
        readers.fields[5].1 = word(0);
        let state = pass_state(&members(&[Ok(7)]), &readers);
        assert!(matches!(state.colors[0], Field::Unreadable { trace, .. } if trace.reason == "blend_setter_mask_unreadable_or_changed"));
        assert!(matches!(state.blend_constants, Field::Unreadable { field: "blend.constants", trace } if trace == VALUE_UNCONVERTED));
    }

    #[test]
    fn pass_attachment_fields_take_the_pass_readers_decoded_values_with_the_members_receipt() {
        let readers = fixed(vec![
            ("pass.attachments", word(0)),
            ("pass.attachments.area", GameField::Read(Value::Extent(1920, 1080))),
            ("pass.attachments.color_count", word(3)),
            // CLEAR and DONT_CARE, packed load | store << 16, so the decode is not all zero.
            ("pass.attachments.load_store", word(0x0001_0001)),
            ("pass.attachments.resolve", GameField::Read(Value::Bool(false))),
            ("pass.attachments.samples", unread("owner_aa_sample_encoding")),
            ("pass.attachments.layers", unread("derived_view_slice_word_semantics")),
            ("pass.attachments.configured", GameField::Read(Value::Address(0))),
            ("pass.attachments.depth.configured_format", GameField::Read(Value::Format(None))),
        ]);
        let state = pass_state(&members(&[Ok(7), Ok(9)]), &readers);
        let area = vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: 1920, height: 1080 } };
        assert!(matches!(state.area, Field::Read { value, class: Class::Title, version: Version::Receipt(9) } if value == area));
        assert!(matches!(state.color_count, Field::Read { value: 3, class: Class::Title, version: Version::Receipt(9) }));
        let clear = LoadStore { load: vk::AttachmentLoadOp::CLEAR, store: vk::AttachmentStoreOp::DONT_CARE };
        assert!(matches!(state.load_store, Field::Read { value, version: Version::Receipt(9), .. } if value == clear));
        assert!(matches!(state.resolve, Field::Read { value: false, class: Class::Title, .. }));
        let empty = Attachments { depth_stencil: None, colors: [None; COLOR_SLOTS] };
        assert!(matches!(state.attachments, Field::Read { value, version: Version::Receipt(9), .. } if value == empty));
        // Samples and layers keep the reader's refusal; the configured pass names it as its blocker.
        assert!(matches!(state.samples, Field::Unreadable { field: "pass.attachments.samples", trace } if trace.reason == "owner_aa_sample_encoding"));
        assert!(matches!(state.layers, Field::Unreadable { field: "pass.attachments.layers", trace } if trace.reason == "derived_view_slice_word_semantics"));
        assert!(matches!(state.configured, Field::Unreadable { field: "pass.attachments.configured", trace } if trace.reason == "owner_aa_sample_encoding"));
    }

    #[test]
    fn a_pass_attachment_value_out_of_shape_differing_refused_or_without_a_receipt_stays_unread() {
        let mut readers = fixed(vec![
            ("pass.attachments", word(1)),
            ("pass.attachments.area", GameField::Read(Value::Extent(0, 1080))),
            ("pass.attachments.color_count", word(9)),
            ("pass.attachments.load_store", word(7)),
            ("pass.attachments.resolve", word(0)),
        ]);
        let unconverted = |state: &WalkState| {
            assert!(matches!(state.attachments, Field::Unreadable { field: "pass.attachments", trace } if trace == VALUE_UNCONVERTED));
            assert!(matches!(state.area, Field::Unreadable { field: "pass.attachments.area", trace } if trace == VALUE_UNCONVERTED));
            assert!(matches!(state.color_count, Field::Unreadable { trace, .. } if trace == VALUE_UNCONVERTED));
            assert!(matches!(state.load_store, Field::Unreadable { trace, .. } if trace == VALUE_UNCONVERTED));
            assert!(matches!(state.resolve, Field::Unreadable { trace, .. } if trace == VALUE_UNCONVERTED));
        };
        let state = pass_state(&members(&[Ok(7)]), &readers);
        unconverted(&state);
        // An absent reader field is named, not defaulted.
        assert!(matches!(state.samples, Field::Unreadable { trace, .. } if trace == FIELD_ABSENT));
        assert!(matches!(state.configured, Field::Unreadable { trace, .. } if trace == FIELD_ABSENT));
        // A reader refusal keeps its own trace.
        readers.fields[1].1 = unread("bound_attachment_extents_differ");
        let state = pass_state(&members(&[Ok(7)]), &readers);
        assert!(matches!(state.area, Field::Unreadable { trace, .. } if trace.reason == "bound_attachment_extents_differ"));
        // Members that disagree, or a member without a receipt, type nothing.
        readers.fields[1].1 = GameField::Read(Value::Extent(64, 64));
        readers.fields[2].1 = word(2);
        readers.differ = Some((1, "pass.attachments.area", GameField::Read(Value::Extent(32, 32))));
        let state = pass_state(&members(&[Ok(7), Ok(8)]), &readers);
        assert!(matches!(state.area, Field::Unreadable { trace, .. } if trace == VALUE_DIFFERS));
        assert!(matches!(state.color_count, Field::Read { value: 2, version: Version::Receipt(8), .. }));
        readers.differ = None;
        let state = pass_state(&members(&[Ok(7), Err(LOST)]), &readers);
        assert!(matches!(state.area, Field::Unreadable { trace, .. } if trace == LOST));
        assert!(matches!(state.color_count, Field::Unreadable { trace, .. } if trace == LOST));
        // Every configured input read: the depth owner is a title address, not a view, so no form.
        let readers = fixed(vec![
            ("pass.attachments.configured", GameField::Read(Value::Address(0x500))),
            ("pass.attachments.depth.configured_format", GameField::Read(Value::Format(Some(vk::Format::D32_SFLOAT.as_raw())))),
            ("pass.attachments.samples", word(1)),
            ("pass.attachments.area", GameField::Read(Value::Extent(64, 64))),
            ("pass.attachments.color_count", word(0)),
        ]);
        let state = pass_state(&members(&[Ok(7)]), &readers);
        assert!(matches!(state.configured, Field::Unreadable { field: "pass.attachments.configured", trace } if trace == VALUE_UNCONVERTED));
        assert!(matches!(state.samples, Field::Unreadable { trace, .. } if trace == VALUE_UNCONVERTED));
    }

    #[test]
    fn depth_viewport_and_scissor_name_their_blocking_input_and_never_type_a_read_word() {
        let mut fields: Vec<_> = DEPTH_CONSTRUCTOR.iter().map(|&name| (name, word(0))).collect();
        fields[1].1 = unread("ambiguous_constructor_receipts");
        fields.extend(VIEWPORT[..6].iter().map(|&name| (name, GameField::Read(Value::I32(0)))));
        fields.push((VIEWPORT[6], unread("viewport_helper_output_unobserved")));
        fields.push((SCISSOR[0], unread("final_intersection_unproved")));
        fields.extend(SCISSOR[1..].iter().map(|&name| (name, word(0))));
        fields.extend(BIAS.iter().map(|&name| (name, GameField::Read(Value::FloatBits(0)))));
        let mut readers = fixed(fields);
        let state = pass_state(&members(&[Ok(7)]), &readers);
        let reason = |field: &Field<bool>| match field { Field::Unreadable { trace, .. } => trace.reason, Field::Read { .. } => "read" };
        assert_eq!((reason(&state.depth_test), reason(&state.stencil_test)), ("ambiguous_constructor_receipts", "ambiguous_constructor_receipts"));
        assert!(matches!(state.stencil[1], Field::Unreadable { field: "dynamic.state.stencil.back", trace } if trace.reason == "ambiguous_constructor_receipts"));
        assert!(matches!(state.viewport, Field::Unreadable { trace, .. } if trace.reason == "viewport_helper_output_unobserved"));
        assert!(matches!(state.scissor, Field::Unreadable { trace, .. } if trace.reason == "final_intersection_unproved"));
        assert!(matches!(state.depth_bias, Field::Unreadable { trace, .. } if trace == VALUE_UNCONVERTED));
        // Every constructor word read: still no decoded meaning, so nothing is typed.
        readers.fields[1].1 = word(0);
        let state = pass_state(&members(&[Ok(7)]), &readers);
        assert!(matches!(state.depth_test, Field::Unreadable { field: "dynamic.state.depth.test", trace } if trace == VALUE_UNCONVERTED));
        assert!(matches!(state.depth_compare, Field::Unreadable { trace, .. } if trace == VALUE_UNCONVERTED));
    }
}
