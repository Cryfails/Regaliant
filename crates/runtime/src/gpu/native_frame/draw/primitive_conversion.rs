//! Conversions before graphics recording. Generated streams use the same
//! vertex offsets and instance range as their source operation.

use super::vgt_gs;
use ash::vk;
use std::ops::Range;

pub(crate) struct IndexDraw {
    pub index_type: vk::IndexType,
    pub restart: bool,
    pub data: Vec<u8>,
    /// Ranges are in indices, in source order. G retains the original vertex
    /// offset, first instance and instance count at record time.
    pub draws: Vec<Range<u32>>,
}

pub(crate) enum IndexPath {
    Direct,
    Converted(IndexDraw),
}

/// Use only bytes with an ordered, complete source version. A GPU-produced
/// stream needs the GPU equivalent of this conversion under the same proof.
/// For a split, K must prove that changing draw boundaries preserves all
/// built-ins, and that vertex and primitive work can be issued separately.
/// Require one instance for splits so primitive ordering cannot change across
/// overlapping instances. Widening without a split does not have these limits.
pub(crate) fn indices(
    source: &[u8],
    width: u64,
    reset_enable: u32,
    reset_index: u32,
    index8: bool,
    native_restart: bool,
    instances: u32,
    split_proven: bool,
) -> Result<IndexPath, &'static str> {
    let plan = vgt_gs::index_plan(width, reset_enable, reset_index, index8, native_restart)?;
    let stride = width as usize;
    if source.len() % stride != 0 {
        return Err("primitive_conversion_index_bytes_incomplete");
    }
    let count = u32::try_from(source.len() / stride).map_err(|_| "primitive_conversion_index_count")?;
    if plan.width == width && !plan.split_restart {
        return Ok(IndexPath::Direct);
    }
    // The widened sentinel cannot collide with any source index. Keep one
    // native restart draw when the resulting index type supports restart.
    let remap_restart = plan.split_restart && plan.width > width && native_restart;
    let split_restart = plan.split_restart && !remap_restart;
    if split_restart && (instances != 1 || !split_proven) {
        return Err("primitive_conversion_restart_split_unproven");
    }
    let mut data = Vec::new();
    let bytes = (count as usize).checked_mul(plan.width as usize).ok_or("primitive_conversion_index_count")?;
    data.try_reserve_exact(bytes).map_err(|_| "primitive_conversion_index_capacity")?;
    let mut draws = Vec::new();
    let mut first = 0;
    let mut written = 0;
    let mask = super::super::drawstate::index_ones(width);
    for bytes in source.chunks_exact(stride) {
        let mut word = [0; 4];
        word[..stride].copy_from_slice(bytes);
        if plan.split_restart && u32::from_le_bytes(word) == (reset_index & mask) {
            if split_restart {
                push_run(&mut draws, first..written)?;
                first = written;
                continue;
            }
            word.fill(0xff);
        }
        data.extend_from_slice(&word[..plan.width as usize]);
        written += 1;
    }
    push_run(&mut draws, first..written)?;
    let index_type = match plan.width {
        1 => vk::IndexType::UINT8_EXT,
        2 => vk::IndexType::UINT16,
        4 => vk::IndexType::UINT32,
        _ => return Err("primitive_conversion_index_format"),
    };
    Ok(IndexPath::Converted(IndexDraw { index_type, restart: remap_restart, data, draws }))
}

fn push_run(draws: &mut Vec<Range<u32>>, run: Range<u32>) -> Result<(), &'static str> {
    if !run.is_empty() {
        draws.try_reserve(1).map_err(|_| "primitive_conversion_index_capacity")?;
        draws.push(run);
    }
    Ok(())
}

/// Position first, followed by all exported locations in ascending order.
/// Each value occupies one vec4 in a StorageBuffer record. K establishes the
/// interpolation qualifiers and writes three post-vertex records per rectangle.
/// The two prepared near/far clip distances optionally occupy the next vec4.
/// A layer export appends one vec4, with the numeric layer in its first
/// component. K and G prove that layer is within the bound attachment range.
/// Other built-in exports require a different prepared interface.
pub(crate) struct RectangleRows {
    pub smooth: u32,
    pub flat: u32,
    pub last: bool,
    pub clip_planes: bool,
    pub layer: bool,
}

impl RectangleRows {
    fn fields_per_vertex(&self) -> u32 {
        1 + (self.smooth | self.flat).count_ones() + u32::from(self.clip_planes) + u32::from(self.layer)
    }

    pub(crate) fn byte_count(&self, rectangles: u32) -> Result<u64, &'static str> {
        if self.smooth & self.flat != 0 {
            return Err("rect_list_vs_output_unpassed");
        }
        let records = u64::from(rectangles) * 3 * u64::from(self.fields_per_vertex());
        if records > u64::from(u32::MAX) || rectangles > i32::MAX as u32 / 4 {
            return Err("primitive_conversion_rectangle_range");
        }
        Ok(records * 16)
    }

    /// Prepare a conventional vertex stage that consumes the saved primitive
    /// outputs through K/T's reserved storage-buffer binding. G draws four
    /// vertices as a strip for each rectangle, with firstVertex = 4 * rectangle
    /// number, or emits that index stream with a strip restart between
    /// rectangles. Primitive/instance-dependent inputs stay in the records.
    pub(crate) fn vertex_stage(&self, set: u32, binding: u32, offer: &rdna::translate::posexport::Offer) -> Result<Vec<u32>, &'static str> {
        use rdna::translate::posexport::refusal;
        use rspirv::{
            binary::Assemble,
            dr::{Builder, Operand},
            spirv::{self, BuiltIn, Decoration as D, StorageClass as S},
        };
        self.byte_count(0)?;
        if self.layer && !offer.output_layer {
            return Err(refusal::DEVICE_LAYER);
        }
        if self.clip_planes {
            if !offer.clip_distance {
                return Err(refusal::DEVICE_CLIP);
            }
            if offer.max_clip < 2 {
                return Err(refusal::DEVICE_MAX_CLIP);
            }
            if offer.max_combined < 2 {
                return Err(refusal::DEVICE_MAX_COMBINED);
            }
        }
        let mut b = Builder::new();
        b.set_version(1, if self.layer { 5 } else { 3 });
        b.capability(spirv::Capability::Shader);
        if self.layer {
            b.capability(spirv::Capability::ShaderLayer);
        }
        if self.clip_planes {
            b.capability(spirv::Capability::ClipDistance);
        }
        b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
        let uint = b.type_int(32, 0);
        let int = b.type_int(32, 1);
        let float = b.type_float(32, None);
        let vec4 = b.type_vector(float, 4);
        let index_ptr = b.type_pointer(None, S::Input, int);
        let index = b.variable(index_ptr, None, S::Input, None);
        b.decorate(index, D::BuiltIn, [Operand::BuiltIn(BuiltIn::VertexIndex)]);

        let records = b.type_runtime_array(vec4);
        b.decorate(records, D::ArrayStride, [Operand::LiteralBit32(16)]);
        let block = b.type_struct([records]);
        b.decorate(block, D::Block, []);
        b.member_decorate(block, 0, D::Offset, [Operand::LiteralBit32(0)]);
        b.member_decorate(block, 0, D::NonWritable, []);
        let source_ptr = b.type_pointer(None, S::StorageBuffer, block);
        let source = b.variable(source_ptr, None, S::StorageBuffer, None);
        b.decorate(source, D::DescriptorSet, [Operand::LiteralBit32(set)]);
        b.decorate(source, D::Binding, [Operand::LiteralBit32(binding)]);
        let row_ptr = b.type_pointer(None, S::StorageBuffer, vec4);

        let out_ptr = b.type_pointer(None, S::Output, vec4);
        let position = b.variable(out_ptr, None, S::Output, None);
        b.decorate(position, D::BuiltIn, [Operand::BuiltIn(BuiltIn::Position)]);
        let layer = self.layer.then(|| {
            let layer_ptr = b.type_pointer(None, S::Output, uint);
            let output = b.variable(layer_ptr, None, S::Output, None);
            b.decorate(output, D::BuiltIn, [Operand::BuiltIn(BuiltIn::Layer)]);
            output
        });
        let mut fields = vec![(position, false)];
        for location in 0..32 {
            if (self.flat | self.smooth) & (1 << location) != 0 {
                let var = b.variable(out_ptr, None, S::Output, None);
                b.decorate(var, D::Location, [Operand::LiteralBit32(location)]);
                let flat = self.flat & (1 << location) != 0;
                fields.push((var, flat));
            }
        }
        let zero = b.constant_bit32(uint, 0);
        let one = b.constant_bit32(uint, 1);
        let two = b.constant_bit32(uint, 2);
        let three = b.constant_bit32(uint, 3);
        let clip = self.clip_planes.then(|| {
            let array = b.type_array(float, two);
            let ptr = b.type_pointer(None, S::Output, array);
            let output = b.variable(ptr, None, S::Output, None);
            b.decorate(output, D::BuiltIn, [Operand::BuiltIn(BuiltIn::ClipDistance)]);
            fields.push((output, false));
            (output, array)
        });
        let stride = b.constant_bit32(uint, self.fields_per_vertex());
        let first_stride = b.constant_bit32(uint, 3 * self.fields_per_vertex());
        let flat_corner = if self.last { two } else { zero };
        let void = b.type_void();
        let bool_type = b.type_bool();
        let fn_type = b.type_function(void, []);
        let main = b.begin_function(void, None, spirv::FunctionControl::NONE, fn_type).unwrap();
        b.begin_block(None).unwrap();
        let id = b.load(int, None, index, None, []).unwrap();
        let id = b.bitcast(uint, None, id).unwrap();
        let rectangle = b.shift_right_logical(uint, None, id, two).unwrap();
        let base = b.i_mul(uint, None, rectangle, first_stride).unwrap();
        let corner = b.bitwise_and(uint, None, id, three).unwrap();

        let load = |b: &mut Builder, corner, field| {
            let offset = b.i_mul(uint, None, corner, stride).unwrap();
            let row = b.i_add(uint, None, base, offset).unwrap();
            let element = b.i_add(uint, None, row, field).unwrap();
            let ptr = b.access_chain(row_ptr, None, source, [zero, element]).unwrap();
            b.load(vec4, None, ptr, None, []).unwrap()
        };
        let store = |b: &mut Builder, output, packed| {
            let value = if let Some((clip_output, array)) = clip
                && output == clip_output
            {
                let near = b.composite_extract(float, None, packed, [0]).unwrap();
                let far = b.composite_extract(float, None, packed, [1]).unwrap();
                b.composite_construct(array, None, [near, far]).unwrap()
            } else {
                packed
            };
            b.store(output, value, None, []).unwrap();
        };
        for (field, &(output, _)) in fields.iter().enumerate().filter(|&(_, &(_, flat))| flat) {
            let field = b.constant_bit32(uint, field as u32);
            let value = load(&mut b, flat_corner, field);
            store(&mut b, output, value);
        }
        if let Some(output) = layer {
            let field = b.constant_bit32(uint, fields.len() as u32);
            let packed = load(&mut b, flat_corner, field);
            let value = b.composite_extract(float, None, packed, [0]).unwrap();
            let value = b.convert_f_to_u(uint, None, value).unwrap();
            b.store(output, value, None, []).unwrap();
        }
        let fourth = b.i_equal(bool_type, None, corner, three).unwrap();
        let expand = b.id();
        let copy = b.id();
        let end = b.id();
        b.selection_merge(end, spirv::SelectionControl::NONE).unwrap();
        b.branch_conditional(fourth, expand, copy, []).unwrap();
        b.begin_block(Some(expand)).unwrap();
        for (field, &(output, _)) in fields.iter().enumerate().filter(|&(_, &(_, flat))| !flat) {
            let field = b.constant_bit32(uint, field as u32);
            let origin = load(&mut b, zero, field);
            let side_a = load(&mut b, one, field);
            let side_b = load(&mut b, two, field);
            let sum = b.f_add(vec4, None, side_a, side_b).unwrap();
            let value = b.f_sub(vec4, None, sum, origin).unwrap();
            store(&mut b, output, value);
        }
        b.branch(end).unwrap();
        b.begin_block(Some(copy)).unwrap();
        for (field, &(output, _)) in fields.iter().enumerate().filter(|&(_, &(_, flat))| !flat) {
            let field = b.constant_bit32(uint, field as u32);
            let value = load(&mut b, corner, field);
            store(&mut b, output, value);
        }
        b.branch(end).unwrap();
        b.begin_block(Some(end)).unwrap();
        b.ret().unwrap();
        b.end_function().unwrap();
        let interface: Vec<_> =
            std::iter::once(index).chain(fields.iter().map(|&(id, _)| id)).chain(layer).chain(self.layer.then_some(source)).collect();
        b.entry_point(spirv::ExecutionModel::Vertex, main, "main", interface);
        Ok(b.module().assemble())
    }
}

#[cfg(test)]
#[test]
fn n13r_index_conversion_preserves_non_sentinel_vertices_and_draw_boundaries() {
    let original = [0, 255, 7, 0, 9, 7, 7, 2, 255];
    let IndexPath::Converted(converted) = indices(&original, 1, 1, 7, false, false, 1, true).unwrap() else {
        panic!("expected widened, split stream");
    };
    assert_eq!(converted.index_type, vk::IndexType::UINT16);
    assert!(!converted.restart);
    assert_eq!(converted.draws, [0..2, 2..4, 4..6]);
    assert_eq!(converted.data, [0, 0, 255, 0, 0, 0, 9, 0, 2, 0, 255, 0]);
    assert!(indices(&original, 1, 1, 7, false, false, 2, true).is_err());
    assert!(indices(&original, 1, 1, 7, false, false, 1, false).is_err());
    let IndexPath::Converted(remapped) = indices(&original, 1, 1, 7, false, true, 2, false).unwrap() else {
        panic!("expected widened stream with native restart");
    };
    assert!(remapped.restart);
    assert_eq!(remapped.draws, [0..9]);
    assert_eq!(&remapped.data[..6], &[0, 0, 255, 0, 255, 255]);
    assert!(matches!(indices(&converted.data, 2, 0, 0, false, true, 4, false), Ok(IndexPath::Direct)));
}
