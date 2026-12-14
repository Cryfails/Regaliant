use super::*;
use crate::gpu::native_frame::{
    bindless::{self, Key, Slot, Value, VersionedTables},
    compute::{At, GuestRange},
    issue::{
        arena::{DevRun, Written},
        barrier::VkRecorder,
        seam::Recorder,
    },
    resolve::{Chain, Op, Src, guard_bindings},
    resource::{
        Access, Batch, Dependency, DescriptorTables, Phase, TableChange, Timeline, VersionId,
    },
    submit::{Stop, pending::ReadRefusal},
};
use std::sync::Arc;

struct Completed(Option<Batch>);

impl QueueOrder for Completed {
    fn phase(&self, batch: Batch) -> Result<Phase, Stop> {
        Ok(if self.0 == Some(batch) {
            Phase::Completed
        } else {
            Phase::Submitted
        })
    }

    fn dependency(&self, writer: Operation, reader: Access) -> Result<Dependency, Stop> {
        let Access::Gpu { op, .. } = reader else {
            unreachable!()
        };
        assert!(
            writer.batch.value < op.batch.value
                || (writer.batch == op.batch && writer.ordinal < op.ordinal)
        );
        Ok(Dependency::Ready)
    }

    fn advance(&self, _: Batch, _: Access) -> Result<Dependency, Stop> {
        panic!("lookup validation must not wait")
    }

    fn pending_word(&self, _: Access, _: GuestRange, _: ReadRefusal) -> Result<Dependency, Stop> {
        panic!("lookup validation must not submit")
    }
}

fn operation(batch: u64, recording: u64, ordinal: u32) -> Operation {
    Operation {
        at: At {
            queue: 0,
            submit: batch,
            packet: 0,
            seq: batch,
        },
        batch: Batch {
            timeline: Timeline::Queue(0),
            value: batch,
        },
        recording,
        ordinal,
    }
}

// The consumer reads exactly the binding word produced by the resolver. A
// refused launch leaves its destination unchanged, even if the resolver ran.
fn consumer_shader() -> Result<Vec<u32>, dr::Error> {
    use spirv::{Decoration, MemoryAccess, StorageClass};
    let literal = Operand::LiteralBit32;
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(spirv::Capability::Shader);
    b.capability(spirv::Capability::Int64);
    b.capability(spirv::Capability::PhysicalStorageBufferAddresses);
    b.extension("SPV_KHR_physical_storage_buffer");
    b.memory_model(
        spirv::AddressingModel::PhysicalStorageBuffer64,
        spirv::MemoryModel::GLSL450,
    );
    let void = b.type_void();
    let uint = b.type_int(32, 0);
    let ulong = b.type_int(64, 0);
    let push = b.type_struct([ulong, ulong]);
    b.decorate(push, Decoration::Block, []);
    b.member_decorate(push, 0, Decoration::Offset, [literal(0)]);
    b.member_decorate(push, 1, Decoration::Offset, [literal(8)]);
    let push_ptr = b.type_pointer(None, StorageClass::PushConstant, push);
    let address = b.type_pointer(None, StorageClass::PushConstant, ulong);
    let word = b.type_pointer(None, StorageClass::PhysicalStorageBuffer, uint);
    let pc = b.variable(push_ptr, None, StorageClass::PushConstant, None);
    let zero = b.constant_bit32(uint, 0);
    let one = b.constant_bit32(uint, 1);
    let ty = b.type_function(void, []);
    let function = b.begin_function(void, None, spirv::FunctionControl::NONE, ty)?;
    b.begin_block(None)?;
    let src = b.access_chain(address, None, pc, [zero])?;
    let src = b.load(ulong, None, src, None, [])?;
    let src = b.convert_u_to_ptr(word, None, src)?;
    let dst = b.access_chain(address, None, pc, [one])?;
    let dst = b.load(ulong, None, dst, None, [])?;
    let dst = b.convert_u_to_ptr(word, None, dst)?;
    let value = b.load(uint, None, src, Some(MemoryAccess::ALIGNED), [literal(4)])?;
    b.store(dst, value, Some(MemoryAccess::ALIGNED), [literal(4)])?;
    b.ret()?;
    b.end_function()?;
    b.entry_point(spirv::ExecutionModel::GLCompute, function, "main", []);
    b.execution_mode(function, spirv::ExecutionMode::LocalSize, [1, 1, 1]);
    Ok(b.module().assemble())
}

#[test]
fn w10_guarded_lookup_device_consumer() {
    let _device = crate::mem::test_state::DEVICE.lock();
    crate::gpu::vk::init().unwrap();
    let c = ctx();
    let d = &c.device;
    let mut rec = VkRecorder::new(vec![], Arc::new(Written::default())).unwrap();
    let mut resolver = Resolver::new();
    // init() enables shaderInt64 on devices with native buffer addresses.
    let features = vk::PhysicalDeviceFeatures::default().shader_int64(true);
    let mut lookup = unsafe { LookupBuffer::create(SLOT_WORDS + 1, &features) }.unwrap();
    let (pipe, layout) = create_pipeline(&consumer_shader().unwrap(), 16).unwrap();
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST;
    let (buffer, memory, mapped) = c.host_buffer(128, usage).unwrap();
    let readback = unsafe { mapped.add(68).cast::<u32>() };
    let address = c.buffer_address(buffer);
    let guest = 0x1_0000_0000;
    let runs = DeviceRuns {
        version: 1,
        runs: Arc::new(vec![DevRun {
            start: guest,
            end: guest + 32,
            dev: address,
        }]),
    };
    let sharp: [u32; 8] = [1, 2, 3, 9 << 28, 5, 6, 7, 8];
    let key = Key::tsharp(&sharp, Purpose::Sampled);
    let binding =
        bindless::binding_of_view(vk::ImageViewType::TYPE_2D, vk::Format::R8_UNORM, false).unwrap();
    let (dim, class) = bindless::array_dim_class(binding).unwrap();
    let change = |index| TableChange::View {
        key,
        value: Value {
            index,
            dim,
            class,
            binding,
            layout_ok: 1,
        },
        source: VersionId(index.into()),
    };
    let mut job = Job::image(
        (0..8)
            .map(|word| {
                Src::Chain(Chain {
                    base: guest,
                    ops: vec![Op::Deref32(word * 4)],
                })
            })
            .collect(),
        0,
        binding,
    );
    job.block = (buffer, 64);
    let mut tables = VersionedTables::new().unwrap();
    let original = tables
        .publish_changes(operation(1, 0, 0), &[change(7)])
        .unwrap();
    let mut completed = Completed(None);
    let mut first_proof: Option<BindingProof> = None;
    for batch in 1..=5 {
        let cb = rec.cmd();
        let writer = operation(batch, rec.recording(), 1);
        let resolve = Operation {
            ordinal: 2,
            ..writer
        };
        let consumer = Operation {
            ordinal: 3,
            ..writer
        };
        let current = tables.current(key).unwrap();
        let bindings = [(key, current)];
        let table = tables
            .prepare_guarded_lookup(&bindings, resolve, consumer)
            .unwrap();
        if batch == 1 {
            tables
                .publish_changes(operation(2, 1, 0), &[change(11)])
                .unwrap();
            assert!(tables.retains(Slot { binding, index: 7 }, Some(VersionId(7))));
        } else {
            assert_eq!(
                tables
                    .prepare_guarded_lookup(&[(key, original)], resolve, consumer)
                    .err(),
                Some("descriptor_table_version_unavailable"),
            );
        }
        let mut selected = sharp;
        if batch == 2 {
            selected[7] ^= 1;
        }
        let selector: Vec<u8> = selected.into_iter().flat_map(u32::to_le_bytes).collect();
        unsafe {
            readback.write(u32::MAX);
            d.cmd_update_buffer(cb, buffer, 0, &selector);
        }
        let input = Input {
            producer: writer.at,
            bytes: GuestRange {
                base: guest,
                len: 32,
            },
            op: Some(writer),
            version: Some(VersionId(batch)),
        };
        let ring = rec.ring().address();
        let mut validation = ResolverValidation::new(
            &mut lookup,
            cb,
            resolve,
            GuardArgs::Dispatch([1; 3]),
            |guard: &mut GuardWrites| {
                unsafe {
                    guard.record_jobs(
                        &mut resolver,
                        std::slice::from_ref(&job),
                        &runs,
                        Some(&table),
                        ring,
                    )?
                };
                if batch == 3 {
                    Err("fixture_recording_failed")
                } else {
                    Ok(())
                }
            },
        );
        let proof = guard_bindings(
            consumer,
            &[input],
            &bindings,
            &completed,
            &mut tables,
            &mut validation,
        );
        let ticket = if batch == 3 {
            assert_eq!(proof, Err("fixture_recording_failed"));
            validation.failed_recording().unwrap()
        } else {
            let BindingProof::Dynamic(ticket) = proof.unwrap() else {
                unreachable!()
            };
            let indirect = validation.into_indirect().unwrap();
            let push: Vec<u8> = [address + 64, address + 68]
                .into_iter()
                .flat_map(u64::to_le_bytes)
                .collect();
            unsafe {
                d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
                d.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
                let actual = if batch == 4 { writer } else { consumer };
                let issued = indirect.record(&mut lookup, cb, actual);
                assert_eq!(
                    issued,
                    if batch == 4 {
                        Err("lookup_wrong_consumer")
                    } else {
                        Ok(())
                    }
                );
                let barrier = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                    .dst_access_mask(vk::AccessFlags2::HOST_READ)];
                d.cmd_pipeline_barrier2(
                    cb,
                    &vk::DependencyInfo::default().memory_barriers(&barrier),
                );
            }
            ticket
        };
        assert_eq!(
            lookup.completed_result(&ticket, &completed).err(),
            Some("lookup_pending")
        );
        rec.submit_wait().unwrap();
        completed.0 = Some(consumer.batch);
        let result = lookup.completed_result(&ticket, &completed);
        let observed = unsafe { readback.read() };
        match batch {
            1 => {
                assert!(result.is_ok());
                assert_eq!(observed, 7);
                first_proof = Some(BindingProof::Dynamic(ticket.clone()));
            }
            2 => {
                assert_eq!(result.err(), Some("desc_gpu_image_unregistered"));
                assert_eq!(observed, u32::MAX);
            }
            5 => {
                let result = result.unwrap();
                assert_eq!(observed, 11);
                assert_eq!(
                    first_proof.as_ref().unwrap().permit(Some(result)),
                    Err("lookup_stale_or_invalid")
                );
            }
            _ => {
                assert_eq!(result.err(), Some("lookup_consumer_not_recorded"));
                assert_eq!(observed, u32::MAX);
            }
        }
        lookup.retire(&ticket, &completed).unwrap();
        tables.completed(consumer.batch).unwrap();
        assert!(!tables.retains(Slot { binding, index: 7 }, Some(VersionId(7))));
    }
    unsafe {
        destroy_buffer(buffer, memory);
        d.destroy_pipeline(pipe, None);
        d.destroy_pipeline_layout(layout, None);
    }
}
