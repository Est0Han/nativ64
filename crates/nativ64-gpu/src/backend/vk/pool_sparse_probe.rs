//! Probe of a sparse mirror of the pool: one sparse buffer bound page by page (64 KiB) to
//! chunks imported from a shadow view of a memfd, read and written by a compute shader through
//! its device address, and checked by the CPU through guest-style views. Runs on a device of
//! its own (the backend's does not enable sparse binding). A probe: it prints its verdict (or
//! why the driver cannot do it) and asserts nothing about the driver. A control run binds
//! ordinary mapped device memory instead, which tells a failing import from a failing probe.

use super::tests::{gpu_changes_lock, gpu_or_skip};
use super::Gpu;
use ash::{ext::external_memory_host, vk};
use std::ffi::c_void;
use std::time::Instant;

const PAGE: usize = 64 << 10;
const CHUNK: usize = 256 << 20;
const PER_CHUNK: usize = CHUNK / PAGE;
/// Pages bound at shuffled offsets.
const N: usize = 1000;
const WORDS: usize = PAGE / 4;
const HALF: u64 = (PAGE / 2) as u64;

/// `dst[i] = src[i] * mul + add` for the invocation `i`, both buffers by device address:
///
/// ```glsl
/// #version 450
/// #extension GL_EXT_buffer_reference : require
/// layout(local_size_x = 64) in;
/// layout(buffer_reference, std430, buffer_reference_align = 4) buffer Words { uint w[]; };
/// layout(push_constant) uniform Push { Words src; Words dst; uint mul; uint add; };
/// void main() {
///     uint i = gl_GlobalInvocationID.x;
///     dst.w[i] = src.w[i] * mul + add;
/// }
/// ```
#[rustfmt::skip]
const SHADER: &[u32] = &[
    0x07230203, 0x00010600, 0x000d000b, 0x0000002d, 0x00000000, 0x00020011, 0x00000001,
    0x00020011, 0x000014e3, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e,
    0x00000000, 0x0003000e, 0x000014e4, 0x00000001, 0x0007000f, 0x00000005, 0x00000004,
    0x6e69616d, 0x00000000, 0x0000000b, 0x00000015, 0x00060010, 0x00000004, 0x00000011,
    0x00000040, 0x00000001, 0x00000001, 0x00040047, 0x0000000b, 0x0000000b, 0x0000001c,
    0x00030047, 0x00000011, 0x00000002, 0x00050048, 0x00000011, 0x00000000, 0x00000023,
    0x00000000, 0x00050048, 0x00000011, 0x00000001, 0x00000023, 0x00000008, 0x00050048,
    0x00000011, 0x00000002, 0x00000023, 0x00000010, 0x00050048, 0x00000011, 0x00000003,
    0x00000023, 0x00000014, 0x00040047, 0x00000012, 0x00000006, 0x00000004, 0x00030047,
    0x00000013, 0x00000002, 0x00050048, 0x00000013, 0x00000000, 0x00000023, 0x00000000,
    0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00040015, 0x00000006,
    0x00000020, 0x00000000, 0x00040017, 0x00000009, 0x00000006, 0x00000003, 0x00040020,
    0x0000000a, 0x00000001, 0x00000009, 0x0004003b, 0x0000000a, 0x0000000b, 0x00000001,
    0x0004002b, 0x00000006, 0x0000000c, 0x00000000, 0x00040020, 0x0000000d, 0x00000001,
    0x00000006, 0x00030027, 0x00000010, 0x000014e5, 0x0006001e, 0x00000011, 0x00000010,
    0x00000010, 0x00000006, 0x00000006, 0x0003001d, 0x00000012, 0x00000006, 0x0003001e,
    0x00000013, 0x00000012, 0x00040020, 0x00000010, 0x000014e5, 0x00000013, 0x00040020,
    0x00000014, 0x00000009, 0x00000011, 0x0004003b, 0x00000014, 0x00000015, 0x00000009,
    0x00040015, 0x00000016, 0x00000020, 0x00000001, 0x0004002b, 0x00000016, 0x00000017,
    0x00000001, 0x00040020, 0x00000018, 0x00000009, 0x00000010, 0x0004002b, 0x00000016,
    0x0000001b, 0x00000000, 0x00040020, 0x00000020, 0x000014e5, 0x00000006, 0x0004002b,
    0x00000016, 0x00000023, 0x00000002, 0x00040020, 0x00000024, 0x00000009, 0x00000006,
    0x0004002b, 0x00000016, 0x00000028, 0x00000003, 0x00050036, 0x00000002, 0x00000004,
    0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x00050041, 0x0000000d, 0x0000000e,
    0x0000000b, 0x0000000c, 0x0004003d, 0x00000006, 0x0000000f, 0x0000000e, 0x00050041,
    0x00000018, 0x00000019, 0x00000015, 0x00000017, 0x0004003d, 0x00000010, 0x0000001a,
    0x00000019, 0x00050041, 0x00000018, 0x0000001d, 0x00000015, 0x0000001b, 0x0004003d,
    0x00000010, 0x0000001e, 0x0000001d, 0x00060041, 0x00000020, 0x00000021, 0x0000001e,
    0x0000001b, 0x0000000f, 0x0006003d, 0x00000006, 0x00000022, 0x00000021, 0x00000002,
    0x00000004, 0x00050041, 0x00000024, 0x00000025, 0x00000015, 0x00000023, 0x0004003d,
    0x00000006, 0x00000026, 0x00000025, 0x00050084, 0x00000006, 0x00000027, 0x00000022,
    0x00000026, 0x00050041, 0x00000024, 0x00000029, 0x00000015, 0x00000028, 0x0004003d,
    0x00000006, 0x0000002a, 0x00000029, 0x00050080, 0x00000006, 0x0000002b, 0x00000027,
    0x0000002a, 0x00060041, 0x00000020, 0x0000002c, 0x0000001a, 0x0000001b, 0x0000000f,
    0x0005003e, 0x0000002c, 0x0000002b, 0x00000002, 0x00000004, 0x000100fd, 0x00010038,
];

/// One dispatch: `words` words from buffer address `src` to `dst`.
#[derive(Clone, Copy)]
struct Job {
    src: u64,
    dst: u64,
    words: u32,
    mul: u32,
    add: u32,
}

struct Probe {
    d: ash::Device,
    queue: vk::Queue,
    fence: vk::Fence,
    pool: vk::CommandPool,
    cb: vk::CommandBuffer,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

impl Probe {
    unsafe fn new(d: ash::Device, family: u32) -> Probe {
        let queue = d.get_device_queue(family, 0);
        let fence = d.create_fence(&Default::default(), None).unwrap();
        let pool = d
            .create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
            .unwrap();
        let cb = d
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .command_buffer_count(1),
            )
            .unwrap()[0];
        let range = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(24)];
        let layout = d
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&range),
                None,
            )
            .unwrap();
        let module = d
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(SHADER), None)
            .unwrap();
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        let pipeline = d
            .create_compute_pipelines(
                vk::PipelineCache::null(),
                &[vk::ComputePipelineCreateInfo::default()
                    .stage(stage)
                    .layout(layout)],
                None,
            )
            .unwrap()[0];
        d.destroy_shader_module(module, None);
        Probe {
            d,
            queue,
            fence,
            pool,
            cb,
            layout,
            pipeline,
        }
    }

    /// Runs the jobs one after the other (a barrier between two), then waits.
    unsafe fn run(&self, jobs: &[Job]) {
        let d = &self.d;
        d.begin_command_buffer(self.cb, &Default::default())
            .unwrap();
        d.cmd_bind_pipeline(self.cb, vk::PipelineBindPoint::COMPUTE, self.pipeline);
        for j in jobs {
            let mut push = [0u8; 24];
            push[..8].copy_from_slice(&j.src.to_le_bytes());
            push[8..16].copy_from_slice(&j.dst.to_le_bytes());
            push[16..20].copy_from_slice(&j.mul.to_le_bytes());
            push[20..].copy_from_slice(&j.add.to_le_bytes());
            d.cmd_push_constants(
                self.cb,
                self.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                &push,
            );
            d.cmd_dispatch(self.cb, j.words / 64, 1, 1);
            let barrier = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(
                    vk::AccessFlags::SHADER_READ
                        | vk::AccessFlags::SHADER_WRITE
                        | vk::AccessFlags::HOST_READ,
                )];
            d.cmd_pipeline_barrier(
                self.cb,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &barrier,
                &[],
                &[],
            );
        }
        d.end_command_buffer(self.cb).unwrap();
        let cbs = [self.cb];
        let submit = [vk::SubmitInfo::default().command_buffers(&cbs)];
        d.queue_submit(self.queue, &submit, self.fence).unwrap();
        self.wait();
    }

    unsafe fn wait(&self) {
        self.d
            .wait_for_fences(&[self.fence], true, 20_000_000_000)
            .unwrap();
        self.d.reset_fences(&[self.fence]).unwrap();
    }

    /// One `vkQueueBindSparse` of `binds`, waited for: (ms in the call, ms until signalled).
    unsafe fn bind(&self, buffer: vk::Buffer, binds: &[vk::SparseMemoryBind]) -> (f64, f64) {
        let buffers = [vk::SparseBufferMemoryBindInfo::default()
            .buffer(buffer)
            .binds(binds)];
        let info = [vk::BindSparseInfo::default().buffer_binds(&buffers)];
        let t = Instant::now();
        self.d
            .queue_bind_sparse(self.queue, &info, self.fence)
            .unwrap();
        let call = t.elapsed().as_secs_f64() * 1e3;
        self.wait();
        (call, t.elapsed().as_secs_f64() * 1e3)
    }

    unsafe fn destroy(self) {
        self.d.destroy_pipeline(self.pipeline, None);
        self.d.destroy_pipeline_layout(self.layout, None);
        self.d.destroy_command_pool(self.pool, None);
        self.d.destroy_fence(self.fence, None);
        self.d.destroy_device(None);
    }
}

/// The slot of the `i`th page: spread over both chunks, scattered.
fn slot(i: usize) -> usize {
    (i % 2) * PER_CHUNK + (i * 37 + 11) % PER_CHUNK
}

#[test]
fn sparse_mirror_over_imported_chunks() {
    // fills shared memory, which a test holding this lock measures
    let _shared = gpu_changes_lock();
    let Some(g) = gpu_or_skip() else { return };
    mirror_run(&g, true);
    mirror_run(&g, false);
}

/// One run of the probe over imported chunks of a memfd, or (the control) over chunks of
/// ordinary device memory the CPU maps.
fn mirror_run(g: &Gpu, imported: bool) {
    let tag = if imported { "E3" } else { "E3 control" };
    let (instance, phys) = (&g.instance, g.phys);
    let handle = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
    let flags = vk::BufferCreateFlags::SPARSE_BINDING
        | vk::BufferCreateFlags::SPARSE_RESIDENCY
        | vk::BufferCreateFlags::SPARSE_ALIASED;
    let usage = vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
        | vk::BufferUsageFlags::VERTEX_BUFFER
        | vk::BufferUsageFlags::INDEX_BUFFER
        | vk::BufferUsageFlags::TRANSFER_SRC
        | vk::BufferUsageFlags::TRANSFER_DST;
    println!("{tag} device {}", g.name());
    // SAFETY: Vulkan objects of this test, destroyed at its end; memory it owns, every
    // access inside the file and inside the pages bound.
    unsafe {
        let have = instance.get_physical_device_features(phys);
        let props = instance.get_physical_device_properties(phys);
        let strict = props.sparse_properties.residency_non_resident_strict != 0;
        println!(
            "{tag} sparseBinding {} residencyBuffer {} residencyAliased {} nonResidentStrict \
             {strict} sparseAddressSpace {:#x}",
            have.sparse_binding,
            have.sparse_residency_buffer,
            have.sparse_residency_aliased,
            props.limits.sparse_address_space_size
        );
        if have.sparse_binding == 0
            || have.sparse_residency_buffer == 0
            || have.sparse_residency_aliased == 0
        {
            println!("{tag} skipped: sparse features missing");
            return;
        }
        let info = vk::PhysicalDeviceExternalBufferInfo::default()
            .flags(flags)
            .usage(usage)
            .handle_type(handle);
        let mut external = vk::ExternalBufferProperties::default();
        instance.get_physical_device_external_buffer_properties(phys, &info, &mut external);
        let features = external.external_memory_properties.external_memory_features;
        println!("E3 external buffer features with sparse flags: {features:?}");
        if !features.contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE) {
            println!("{tag} skipped: a sparse buffer is not importable for host allocations");
            return;
        }
        let Some(family) = instance
            .get_physical_device_queue_family_properties(phys)
            .iter()
            .position(|q| {
                q.queue_flags
                    .contains(vk::QueueFlags::COMPUTE | vk::QueueFlags::SPARSE_BINDING)
            })
        else {
            println!("{tag} skipped: no compute queue with sparse binding");
            return;
        };
        let family = family as u32;
        let prio = [1.0f32];
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&prio)];
        let core = vk::PhysicalDeviceFeatures::default()
            .sparse_binding(true)
            .sparse_residency_buffer(true)
            .sparse_residency_aliased(true);
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default().buffer_device_address(true);
        let exts = [external_memory_host::NAME.as_ptr()];
        let d = instance
            .create_device(
                phys,
                &vk::DeviceCreateInfo::default()
                    .queue_create_infos(&queues)
                    .enabled_features(&core)
                    .enabled_extension_names(&exts)
                    .push_next(&mut f12),
                None,
            )
            .expect("sparse device");
        let host = external_memory_host::Device::new(instance, &d);
        let p = Probe::new(d, family);
        let d = &p.d;

        if imported {
            // for the record: which memory types each kind of buffer takes
            for (name, f) in [
                ("plain", vk::BufferCreateFlags::empty()),
                ("sparse binding", vk::BufferCreateFlags::SPARSE_BINDING),
                (
                    "sparse binding + aliased",
                    vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_ALIASED,
                ),
                ("sparse residency + aliased", flags),
            ] {
                for external in [true, false] {
                    let mut ext =
                        vk::ExternalMemoryBufferCreateInfo::default().handle_types(handle);
                    let mut info = vk::BufferCreateInfo::default()
                        .flags(f)
                        .size(CHUNK as u64)
                        .usage(usage);
                    if external {
                        info = info.push_next(&mut ext);
                    }
                    if let Ok(b) = d.create_buffer(&info, None) {
                        let types = d.get_buffer_memory_requirements(b).memory_type_bits;
                        println!(
                            "E3 memory types of a {name} buffer (external {external}): {types:#x}"
                        );
                        d.destroy_buffer(b, None);
                    }
                }
            }
        }

        let make = |size: u64| {
            let mut ext = vk::ExternalMemoryBufferCreateInfo::default().handle_types(handle);
            let mut info = vk::BufferCreateInfo::default()
                .flags(flags)
                .size(size)
                .usage(usage);
            if imported {
                info = info.push_next(&mut ext);
            }
            d.create_buffer(&info, None).map(|b| (b, size))
        };
        let (mirror, size) = match make(4 << 30).or_else(|e| {
            println!("{tag} 4 GiB sparse buffer refused ({e}), trying 1 GiB");
            make(1 << 30)
        }) {
            Ok(m) => m,
            Err(e) => {
                println!("{tag} FAIL: no sparse buffer ({e})");
                p.destroy();
                return;
            }
        };
        let req = d.get_buffer_memory_requirements(mirror);
        println!(
            "{tag} mirror {} MiB: alignment {:#x}, memory types {:#x}",
            size >> 20,
            req.alignment,
            req.memory_type_bits
        );

        // the memfd, its shadow and two chunk imports
        let fd = libc::memfd_create(c"sparse-probe".as_ptr(), 0);
        assert!(fd >= 0);
        assert_eq!(libc::ftruncate(fd, 2 * CHUNK as libc::off_t), 0);
        let shadow = libc::mmap(
            std::ptr::null_mut(),
            2 * CHUNK,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED,
            fd,
            0,
        );
        assert_ne!(shadow, libc::MAP_FAILED);
        let mut chunks = Vec::new();
        // where the CPU sees each chunk in the control run
        let mut mapped = Vec::new();
        for c in 0..2 {
            let at = (shadow as usize + c * CHUNK) as *mut c_void;
            let mut types = req.memory_type_bits;
            if imported {
                let mut hp = vk::MemoryHostPointerPropertiesEXT::default();
                let r = (host.fp().get_memory_host_pointer_properties_ext)(
                    host.device(),
                    handle,
                    at,
                    &mut hp,
                );
                types &= hp.memory_type_bits;
                println!(
                    "E3 chunk {c}: host pointer {r:?}, types {:#x}, shared with the mirror \
                     {types:#x}",
                    hp.memory_type_bits
                );
                if r != vk::Result::SUCCESS {
                    break;
                }
            } else {
                let want =
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
                for (i, t) in g.mem_props.memory_types.iter().enumerate() {
                    if !t.property_flags.contains(want) {
                        types &= !(1 << i);
                    }
                }
            }
            if types == 0 {
                break;
            }
            let mut import = vk::ImportMemoryHostPointerInfoEXT::default()
                .handle_type(handle)
                .host_pointer(at);
            let mut address = vk::MemoryAllocateFlagsInfo::default()
                .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let mut info = vk::MemoryAllocateInfo::default()
                .allocation_size(CHUNK as u64)
                .memory_type_index(types.trailing_zeros())
                .push_next(&mut address);
            if imported {
                info = info.push_next(&mut import);
            }
            match d.allocate_memory(&info, None) {
                Ok(m) => chunks.push(m),
                Err(e) => {
                    println!("{tag} chunk {c}: allocation refused ({e})");
                    break;
                }
            }
            if !imported {
                match d.map_memory(chunks[c], 0, CHUNK as u64, vk::MemoryMapFlags::empty()) {
                    Ok(m) => mapped.push(m as usize),
                    Err(e) => {
                        println!("{tag} chunk {c}: cannot map ({e})");
                        break;
                    }
                }
            }
        }
        let count = g.mem_props.memory_type_count as usize;
        for (i, t) in g.mem_props.memory_types[..count]
            .iter()
            .enumerate()
            .filter(|_| imported)
        {
            println!(
                "E3 memory type {i}: {:?}, heap {}",
                t.property_flags, t.heap_index
            );
        }
        let usable = chunks.len() == 2 && (imported || mapped.len() == 2);
        if !usable || req.alignment > PAGE as u64 {
            println!("{tag} unsupported: no usable memory type, chunk or alignment");
            for m in chunks {
                d.free_memory(m, None);
            }
            d.destroy_buffer(mirror, None);
            p.destroy();
            libc::close(fd);
            return;
        }

        // where the pages sit in the mirror (distinct: the factor is odd)
        let pages = size as usize / PAGE;
        let page = |i: usize| (i * 977 + 5) % pages;
        let bind = |i: usize, s: Option<usize>| {
            let b = vk::SparseMemoryBind::default()
                .resource_offset((page(i) * PAGE) as u64)
                .size(PAGE as u64);
            match s {
                Some(s) => b
                    .memory(chunks[s / PER_CHUNK])
                    .memory_offset((s % PER_CHUNK * PAGE) as u64),
                None => b,
            }
        };
        // pages 0..N, then page N: a second binding of page 0's slot; page N+1 stays unbound
        let mut binds: Vec<_> = (0..N).map(|i| bind(i, Some(slot(i)))).collect();
        binds.push(bind(N, Some(slot(0))));
        let (call, done) = p.bind(mirror, &binds);
        println!(
            "{tag} first bind of {} pages: call {call:.3} ms, signalled {done:.3} ms",
            binds.len()
        );
        let mut times: Vec<(f64, f64)> = (0..9).map(|_| p.bind(mirror, &binds[..N])).collect();
        times.sort_by(|a, b| a.1.total_cmp(&b.1));
        println!(
            "{tag} rebind of {N} pages (9 times): signalled min {:.3} median {:.3} max {:.3} ms \
             (call at the median {:.3} ms)",
            times[0].1, times[4].1, times[8].1, times[4].0
        );
        let mut few: Vec<(f64, f64)> = (0..9).map(|_| p.bind(mirror, &binds[..320])).collect();
        few.sort_by(|a, b| a.1.total_cmp(&b.1));
        println!(
            "{tag} rebind of 320 pages: signalled median {:.3} ms",
            few[4].1
        );

        let base =
            d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(mirror));
        let at = |i: usize| base + (page(i) * PAGE) as u64;
        let views: Vec<*mut u32> = (0..N + 1)
            .map(|i| {
                let s = slot(i);
                if !imported {
                    return (mapped[s / PER_CHUNK] + s % PER_CHUNK * PAGE) as *mut u32;
                }
                let v = libc::mmap(
                    std::ptr::null_mut(),
                    PAGE,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED,
                    fd,
                    (s * PAGE) as libc::off_t,
                );
                assert_ne!(v, libc::MAP_FAILED);
                v as *mut u32
            })
            .collect();
        let word = |i: usize, w: usize| views[i].add(w).read_volatile();
        let pattern = |i: usize, w: usize| (i as u32).wrapping_mul(0x10001) ^ w as u32;
        for (i, v) in views.iter().enumerate() {
            for w in 0..WORDS {
                v.add(w).write(pattern(i, w));
            }
        }
        let half = WORDS / 2;
        let halves = |src: u64, dst: u64, mul: u32, add: u32| Job {
            src,
            dst,
            words: half as u32,
            mul,
            add,
        };
        // 1. every page: first half read, second half written
        let jobs: Vec<Job> = (0..N)
            .map(|i| halves(at(i), at(i) + HALF, 3, i as u32))
            .collect();
        let t = Instant::now();
        p.run(&jobs);
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let bad: usize = (0..N)
            .map(|i| {
                (0..half)
                    .filter(|&w| {
                        word(i, half + w) != pattern(i, w).wrapping_mul(3).wrapping_add(i as u32)
                    })
                    .count()
            })
            .sum();
        println!("{tag} {N} pages through the mirror: {bad} wrong words ({ms:.1} ms)");

        // 2. write through the second binding of slot 0, read through the first
        p.run(&[
            halves(at(N), at(N) + HALF, 5, 9),
            halves(at(0) + HALF, at(1) + HALF, 1, 0),
        ]);
        let alias = (0..half)
            .filter(|&w| {
                let want = pattern(0, w).wrapping_mul(5).wrapping_add(9);
                word(0, half + w) != want || word(1, half + w) != want
            })
            .count();
        println!("{tag} aliased page: {alias} wrong words");

        // 3. an unbound page reads zero, also after a write to it
        let hole = at(N + 1);
        p.run(&[
            halves(hole, at(2), 1, 0),
            halves(at(3), hole, 1, 0),
            halves(hole, at(4), 1, 0),
        ]);
        let unbound = (0..half).filter(|&w| word(2, w) != 0).count();
        let after_write = (0..half).filter(|&w| word(4, w) != 0).count();
        println!("{tag} unbound page: {unbound} non-zero words, {after_write} after a write to it");

        // 4. a remap (page 5 to the unused slot of page N), then an unmap
        p.bind(mirror, &[bind(5, Some(slot(N)))]);
        p.run(&[halves(at(5), at(6), 1, 0)]);
        let remap = (0..half).filter(|&w| word(6, w) != pattern(N, w)).count();
        p.bind(mirror, &[bind(5, None)]);
        p.run(&[halves(at(5), at(7), 1, 0)]);
        let unmap = (0..half).filter(|&w| word(7, w) != 0).count();
        println!("{tag} remapped page: {remap} wrong words; unmapped: {unmap} non-zero words");

        let data = (bad, alias, remap);
        let zeros = (unbound, after_write, unmap);
        let ok = data == (0, 0, 0) && (!strict || zeros == (0, 0, 0));
        println!(
            "{tag} {}: data {data:?}, unbound {zeros:?}, 1000-page bind under 1 ms: {}",
            if ok { "data PASS" } else { "FAIL" },
            times[4].1 < 1.0
        );

        d.destroy_buffer(mirror, None);
        for m in chunks {
            d.free_memory(m, None);
        }
        p.destroy();
        for v in views.into_iter().filter(|_| imported) {
            libc::munmap(v as *mut _, PAGE);
        }
        libc::munmap(shadow, 2 * CHUNK);
        libc::close(fd);
    }
}
