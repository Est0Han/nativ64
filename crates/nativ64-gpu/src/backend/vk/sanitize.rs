//! GPU-only copy and sanitization before an indirect call. Scratch is an arena of device
//! local buffers, never mapped, retained across idle submissions and bounded to 16 MiB.

use super::indirect::{Indirect, Kind};
use super::{Gpu, VkError};
use crate::shader::spirv::indirect::{indirect_sanitize_cs, Shape, GROUP, PUSH_BYTES};
use ash::vk;

const SCRATCH_CAP: u64 = 16 << 20;
const SCRATCH_BLOCK: u64 = 1 << 20;

struct Block {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    address: u64,
    size: u64,
    allocated: u64,
    used: u64,
}

pub(super) struct Sanitizer<'g> {
    gpu: &'g Gpu,
    layout: vk::PipelineLayout,
    pipelines: [vk::Pipeline; 3],
    limits: vk::PhysicalDeviceLimits,
    blocks: Vec<Block>,
}

impl<'g> Sanitizer<'g> {
    pub fn new(gpu: &'g Gpu) -> Result<Self, String> {
        let d = &gpu.device;
        let ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(PUSH_BYTES)];
        // SAFETY: device-owned objects; the partially constructed owner cleans up errors.
        unsafe {
            let layout = d
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&ranges),
                    None,
                )
                .map_err(|e| e.to_string())?;
            let mut s = Self {
                gpu,
                layout,
                pipelines: [vk::Pipeline::null(); 3],
                limits: gpu.instance.get_physical_device_properties(gpu.phys).limits,
                blocks: Vec::new(),
            };
            for (i, shape) in [Shape::Draw, Shape::Indexed, Shape::Groups]
                .into_iter()
                .enumerate()
            {
                let words = indirect_sanitize_cs(shape);
                let module = d
                    .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
                    .map_err(|e| e.to_string())?;
                let stage = vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(module)
                    .name(c"main");
                let result = d.create_compute_pipelines(
                    vk::PipelineCache::null(),
                    &[vk::ComputePipelineCreateInfo::default()
                        .stage(stage)
                        .layout(layout)],
                    None,
                );
                d.destroy_shader_module(module, None);
                s.pipelines[i] = match result {
                    Ok(p) => p[0],
                    Err((partial, e)) => {
                        for p in partial {
                            d.destroy_pipeline(p, None);
                        }
                        return Err(e.to_string());
                    }
                };
            }
            Ok(s)
        }
    }

    pub fn bytes(&self) -> u64 {
        self.blocks.iter().map(|b| b.allocated).sum()
    }

    /// Called only after the submission wait: no two outstanding executions share bytes.
    pub fn reset(&mut self) {
        for b in &mut self.blocks {
            b.used = 0;
        }
    }

    fn reserve(&mut self, size: u64) -> Result<(vk::Buffer, u64, u64), String> {
        let available = self.blocks.iter().position(|b| size <= b.size - b.used);
        let index = match available {
            Some(i) => i,
            None => {
                let size = size.max(SCRATCH_BLOCK);
                let room = SCRATCH_CAP.saturating_sub(self.bytes());
                if size > room {
                    return Err("indirect scratch exceeds 16 MiB".into());
                }
                let block = Block::new(self.gpu, size, room).map_err(|e| e.to_string())?;
                self.blocks.push(block);
                self.blocks.len() - 1
            }
        };
        let b = &mut self.blocks[index];
        let offset = b.used;
        b.used += size;
        Ok((b.buffer, offset, b.address + offset))
    }

    /// Records exactly two barriers, outside rendering. The caller must rebind the title
    /// pipeline and push constants afterwards (the ordinary draw/dispatch paths do so).
    pub fn record(
        &mut self,
        cb: vk::CommandBuffer,
        i: Indirect,
        elements: u32,
        task: bool,
    ) -> Result<Indirect, String> {
        if i.kind != Kind::Dispatch && i.max > self.limits.max_draw_indirect_count {
            return Err("indirect max count exceeds maxDrawIndirectCount".into());
        }
        let groups = i.max.div_ceil(GROUP);
        if groups > self.limits.max_compute_work_group_count[0] {
            return Err("indirect sanitizer dispatch exceeds device limit".into());
        }
        let width = i.kind.bytes();
        let (limits, total) = if i.kind == Kind::Mesh {
            let Some((_, mesh)) = &self.gpu.mesh else {
                return Err("no mesh support".into());
            };
            if task {
                (mesh.task_count, mesh.task_total)
            } else {
                (mesh.mesh_count, mesh.mesh_total)
            }
        } else {
            // Vulkan exposes no total compute group limit. A 32-bit product ceiling also
            // guards garbage that would otherwise be legal per axis but launch huge work.
            (self.limits.max_compute_work_group_count, u32::MAX)
        };
        let size = 4 + u64::from(i.max) * u64::from(width);
        let (buffer, offset, dst) = self.reserve(size)?;
        let mut push = Vec::with_capacity(PUSH_BYTES as usize);
        for v in [i.device_address, dst, i.count_address] {
            push.extend(v.to_le_bytes());
        }
        for v in [
            i.max,
            i.stride,
            elements,
            limits[0],
            limits[1],
            limits[2],
            total,
            u32::from(i.count.is_some()),
        ] {
            push.extend(v.to_le_bytes());
        }
        let pipeline = self.pipelines[match i.kind {
            Kind::Draw => 0,
            Kind::DrawIndexed => 1,
            Kind::Dispatch | Kind::Mesh => 2,
        }];
        let d = &self.gpu.device;
        // SAFETY: all source ranges were translated, the destination is a unique arena
        // slice kept through the submission wait, and the shader guards the active count.
        unsafe {
            let before = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)];
            d.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &before,
                &[],
                &[],
            );
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
            d.cmd_push_constants(cb, self.layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
            d.cmd_dispatch(cb, groups, 1, 1);
            let after = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::INDIRECT_COMMAND_READ)];
            d.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::DRAW_INDIRECT,
                vk::DependencyFlags::empty(),
                &after,
                &[],
                &[],
            );
        }
        Ok(Indirect {
            buffer,
            offset: offset + 4,
            stride: width,
            count: i.count.map(|_| (buffer, offset)),
            device_address: dst + 4,
            count_address: dst,
            ..i
        })
    }
}

impl Block {
    fn new(gpu: &Gpu, size: u64, room: u64) -> Result<Self, VkError> {
        let d = &gpu.device;
        // SAFETY: objects of this device, cleaned up on every error and in the owner's Drop.
        unsafe {
            let buffer = d
                .create_buffer(
                    &vk::BufferCreateInfo::default().size(size).usage(
                        vk::BufferUsageFlags::STORAGE_BUFFER
                            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                            | vk::BufferUsageFlags::INDIRECT_BUFFER
                            | if cfg!(test) {
                                vk::BufferUsageFlags::TRANSFER_SRC
                            } else {
                                vk::BufferUsageFlags::empty()
                            },
                    ),
                    None,
                )
                .map_err(|e| VkError::Vk("vkCreateBuffer", e))?;
            let req = d.get_buffer_memory_requirements(buffer);
            let ty = gpu.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL);
            let Some(ty) = ty.filter(|_| req.size <= room) else {
                d.destroy_buffer(buffer, None);
                return Err(VkError::NoMemoryType);
            };
            let mut flags = vk::MemoryAllocateFlagsInfo::default()
                .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let memory = match d.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(ty)
                    .push_next(&mut flags),
                None,
            ) {
                Ok(m) => m,
                Err(e) => {
                    d.destroy_buffer(buffer, None);
                    return Err(VkError::Vk("vkAllocateMemory", e));
                }
            };
            if let Err(e) = d.bind_buffer_memory(buffer, memory, 0) {
                d.destroy_buffer(buffer, None);
                d.free_memory(memory, None);
                return Err(VkError::Vk("vkBindBufferMemory", e));
            }
            let address =
                d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer));
            super::va_log(true, "indirect-scratch", address, req.size as usize, "");
            Ok(Self {
                buffer,
                memory,
                address,
                size,
                allocated: req.size,
                used: 0,
            })
        }
    }
}

impl Drop for Sanitizer<'_> {
    fn drop(&mut self) {
        // SAFETY: the owner drops only after the backend's submission/device wait.
        unsafe {
            let d = &self.gpu.device;
            for b in &self.blocks {
                super::va_log(
                    false,
                    "indirect-scratch",
                    b.address,
                    b.allocated as usize,
                    "",
                );
                d.destroy_buffer(b.buffer, None);
                d.free_memory(b.memory, None);
            }
            for p in self.pipelines {
                d.destroy_pipeline(p, None);
            }
            d.destroy_pipeline_layout(self.layout, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::memory::AlignedBuf;
    use super::super::tests::gpu_or_skip;
    use super::*;
    use crate::shader::spirv::indirect::tests::reference;

    /// Only this device test reads scratch back. Replay never maps it or reads records.
    /// GPU transfer writes model a producer earlier in the very same command buffer.
    #[test]
    #[ignore = "requires a Vulkan device"]
    fn gpu_written_records_and_counts_match_the_arithmetic() {
        let Some(g) = gpu_or_skip() else { return };
        let mut s = Sanitizer::new(&g).unwrap();
        s.limits.max_compute_work_group_count = [8, 4, 2];
        let src_mem = AlignedBuf::new(65536, g.import_alignment());
        let out_mem = AlignedBuf::new(65536, g.import_alignment());
        let src = g.import_host(src_mem.as_ptr(), src_mem.len()).unwrap();
        let out = g.import_host(out_mem.as_ptr(), out_mem.len()).unwrap();
        let kinds = [
            Kind::Dispatch,
            Kind::Draw,
            Kind::DrawIndexed,
            Kind::Draw,
            Kind::Draw,
        ];
        let records = [
            vec![
                [9, 3, 2, 0, 0],
                [u32::MAX, 2, 1, 0, 0],
                [65536, 65536, 1, 0, 0],
            ],
            vec![
                [3, 2, 7, 4, 0],
                [u32::MAX, 1, 0, 0, 0],
                [1, 1, u32::MAX, 0, 0],
            ],
            vec![
                [3, 1, 7, u32::MAX, 0],
                [4, 1, 7, 0, 0],
                [2, 1, u32::MAX, 0, 0],
            ],
            vec![[6, 1, 0, 0, 0]],
            vec![[6, 1, 0, 0, 0]],
        ];
        let counts = [None, Some(u32::MAX), Some(u32::MAX), Some(2), Some(0)];
        // 66 records exercises workgroup tails, nonzero offsets and padded source strides.
        let max = 66;
        let mut expected = Vec::new();
        g.submit_once(|d, cb| {
            for (job, &kind) in kinds.iter().enumerate() {
                let base = job as u64 * 8192;
                let offset = base + 32;
                let stride = kind.bytes() + 12;
                let mut words = Vec::new();
                let mut want = vec![counts[job].unwrap_or(max).min(max)];
                for k in 0..max as usize {
                    let r = records[job][k % records[job].len()];
                    words.extend_from_slice(&r[..kind.bytes() as usize / 4]);
                    words.extend([0xfeed_baad; 3]);
                    let shape = match kind {
                        Kind::Draw => Shape::Draw,
                        Kind::DrawIndexed => Shape::Indexed,
                        _ => Shape::Groups,
                    };
                    if k < want[0] as usize {
                        let r = reference(shape, r, [8, 4, 2], u32::MAX, 10);
                        want.extend_from_slice(&r[..kind.bytes() as usize / 4]);
                    }
                }
                let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                // SAFETY: all transfers and translated ranges lie inside these imports;
                // both imports and scratch live until submit_once's fence wait completes.
                unsafe {
                    d.cmd_update_buffer(cb, src.buffer, offset, &bytes);
                    if let Some(n) = counts[job] {
                        d.cmd_update_buffer(cb, src.buffer, base + 4, &n.to_le_bytes());
                    }
                    let i = Indirect {
                        kind,
                        address: 0,
                        device_address: src.address + offset,
                        count_address: counts[job].map_or(0, |_| src.address + base + 4),
                        buffer: src.buffer,
                        offset,
                        stride,
                        max,
                        count: counts[job].map(|_| (src.buffer, base + 4)),
                    };
                    let clean = s.record(cb, i, 10, false).unwrap();
                    // Copy solely for this test; the replay consumer is DRAW_INDIRECT.
                    super::super::replay::global_barrier(d, cb);
                    let copy = [vk::BufferCopy::default()
                        .src_offset(clean.offset - 4)
                        .dst_offset(base)
                        .size(want.len() as u64 * 4)];
                    d.cmd_copy_buffer(cb, clean.buffer, out.buffer, &copy);
                }
                expected.push(want);
            }
            super::super::replay::host_barrier(d, cb);
        })
        .unwrap();
        let bytes = out_mem.read(65536);
        for (job, want) in expected.iter().enumerate() {
            let actual: Vec<u32> = bytes[job * 8192..job * 8192 + want.len() * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|w| u32::from_le_bytes(*w))
                .collect();
            assert_eq!(&actual, want, "job {job}");
        }
        let allocated = s.bytes();
        assert!(allocated <= SCRATCH_CAP);
        s.reset();
        assert_eq!(s.reserve(64).unwrap().1, 0);
        assert_eq!(s.bytes(), allocated);
        assert!(s.reserve(SCRATCH_CAP + 4).is_err());
    }
}
