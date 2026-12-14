//! Device test of covdbz7 (row COVDBZ-0034): the word-map kernel's two HTILE rate modes (`rdna::kernels::word_map`, mode 0 and mode 7, the 2 bit VRS
//! encoding of covdbz6) run on the real device, under the validation layer, and give what the CPU models (`htile_rate_texel`, `htile_rate_texel_2bit`)
//! give for every value of the two rate fields (bits 6..9 and 10..11 are the fields the modes read; every other bit is a pattern word).
//! Needs a device and is `#[ignore]`d like the other device tests:
//! `DS_VK_VALIDATION=1 VK_ADD_LAYER_PATH=<layer folder> cargo test ... covdbz7_htile_rate_modes_on_the_device -- --include-ignored --test-threads=1`.
//! A machine with no device, no buffer addresses or no word-map pipeline prints why and returns (it is not a pass of the claim).

use super::super::super::gpuword::{self, Job, Mode};
use crate::gpu::vk::{ctx, init, VALIDATION_ERRORS};
use ash::vk;
use std::sync::atomic::Ordering;

fn submit(body: impl FnOnce(vk::CommandBuffer)) {
    let c = ctx();
    unsafe {
        let pool = c.device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family), None).expect("pool");
        let cb = c.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).expect("cb")[0];
        c.device.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).expect("begin");
        body(cb);
        c.device.end_command_buffer(cb).expect("end");
        let cbs = [cb];
        {
            let queue = c.queue.lock();
            c.device.queue_submit(*queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], vk::Fence::null()).expect("submit");
            c.device.queue_wait_idle(*queue).expect("wait");
        }
        c.device.destroy_command_pool(pool, None);
    }
}

#[test]
#[ignore = "needs the device"]
fn covdbz7_htile_rate_modes_on_the_device() {
    if let Err(e) = init() {
        eprintln!("covdbz7_dev skipped: no Vulkan device ({e})");
        return;
    }
    let c = ctx();
    if !c.device_addresses || !gpuword::available() {
        eprintln!("covdbz7_dev skipped: no buffer device addresses or no word-map pipeline");
        return;
    }
    let errors_before = VALIDATION_ERRORS.load(Ordering::Relaxed);
    // 4096 HTILE dwords: bits 6..11 take all 64 values four times over, the other bits a pattern (a mode that read them would differ).
    let n = 4096usize;
    let src: Vec<u32> = (0..n as u32).map(|i| ((i & 63) << 6) | (i.wrapping_mul(0x9e37_79b1) & !0xFC0)).collect();
    let bytes = n * 4;
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
    let (dev_src, _m1, addr_src) = c.device_buffer_addressed(bytes as u64, usage).expect("device buffer");
    let (dev_dst, _m2, addr_dst) = c.device_buffer_addressed(bytes as u64, usage).expect("device buffer");
    let (host, _hm, ptr) = c.host_buffer(bytes as u64, vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST).expect("host buffer");
    let copy = |cb: vk::CommandBuffer, from: vk::Buffer, to: vk::Buffer| unsafe {
        c.device.cmd_copy_buffer(cb, from, to, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: bytes as u64 }]);
    };
    unsafe { std::ptr::copy_nonoverlapping(src.as_ptr() as *const u8, ptr, bytes) };
    submit(|cb| copy(cb, host, dev_src));
    for (mode, model) in [(Mode::HtileRate, rdna::kernels::word_map::htile_rate_texel as fn(u32) -> u8), (Mode::HtileRate2Bit, rdna::kernels::word_map::htile_rate_texel_2bit)] {
        unsafe { std::ptr::write_bytes(ptr, 0xEE, bytes) };
        submit(|cb| copy(cb, host, dev_dst));
        // `count` output dwords hold four texels each: four source dwords to one output dword (`aux` the tile count).
        let tiles = n as u32;
        let job = Job { src: addr_src, dst: addr_dst, count: tiles.div_ceil(4), mode, aux: tiles };
        submit(|cb| gpuword::record(cb, &[job]).expect("recorded"));
        submit(|cb| copy(cb, dev_dst, host));
        let got: Vec<u8> = unsafe { std::slice::from_raw_parts(ptr, bytes) }.to_vec();
        for (i, w) in src.iter().enumerate() {
            let want = model(*w);
            // One texel is a byte, four to a dword, in the order of the source dwords.
            assert_eq!(got[i], want, "{mode:?}: texel {i} of word {w:#010x}");
        }
    }
    c.wait_idle();
    assert_eq!(VALIDATION_ERRORS.load(Ordering::Relaxed), errors_before, "the validation layer reported an error (run with DS_VK_VALIDATION=1)");
}
