//! `CopyTextureRegion` from a texture to a placed footprint in a buffer. The copy is recorded
//! on the GPU into the imported title memory, in stream order. R9G9B9E5 images held in half
//! floats (`rgb9e5`) and ranges that cannot be imported (or not at the alignment Vulkan asks
//! for) go through a staging buffer, which the CPU writes to the title's memory when the
//! submission is done: later commands of the same submission still read the old bytes there.

use super::replay::{global_barrier, mip_size, stage_bytes, Staging};
use super::{format, log_once, rgb9e5, VkBackend};
use crate::d3d12::command::{Command, CopyLocation};
use crate::d3d12::resource::info_of;
use ash::{vk, Device};

/// `D3D12_RESOURCE_DIMENSION_BUFFER`.
const BUFFER: u32 = 1;

/// Title bytes a command of the submission wrote: `rows` runs of `len` bytes, `pitch` apart
/// (a buffer range is one run). A texture copy to a footprint leaves the pitch gaps alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Written {
    pub address: usize,
    pub len: usize,
    pub pitch: usize,
    pub rows: usize,
}

impl Written {
    /// The range `[address, address + len)`.
    pub(super) fn range(address: usize, len: usize) -> Self {
        Self {
            address,
            len,
            pitch: len,
            rows: 1,
        }
    }

    /// The pieces of `[from, to)` this write covers, in address order.
    pub(super) fn pieces(&self, from: usize, to: usize) -> impl Iterator<Item = (usize, usize)> {
        let (a, len, pitch) = (self.address, self.len, self.pitch.max(1));
        // runs `k` with a + k * pitch < to and a + k * pitch + len > from
        let first = match from.checked_sub(a + len) {
            Some(d) => d / pitch + 1,
            None => 0,
        };
        let last = to.saturating_sub(a).div_ceil(pitch).min(self.rows);
        (first..last).filter_map(move |k| {
            let start = a + k * pitch;
            let piece = (start.max(from), (start + len).min(to));
            (piece.0 < piece.1).then_some(piece)
        })
    }
}

/// A copy the CPU finishes after the submission.
pub(super) struct Pending {
    /// The staging memory holding the tightly packed rows read from the image.
    memory: vk::DeviceMemory,
    /// The title address of the first destination byte.
    address: u64,
    row_pitch: u64,
    slice_pitch: u64,
    /// Rows in each slice, and slices.
    rows: u64,
    slices: u64,
    /// Bytes of a row as read from the image.
    row: u64,
    /// Rows of half float texels to pack into R9G9B9E5.
    pack: bool,
    /// How many `gpu_written` ranges came before this copy: the later ones are stream-later
    /// GPU writes, which win over the rows this copy finishes.
    later: usize,
}

impl Pending {
    /// Bytes of a row as written to the title (R9G9B9E5 packs 8 bytes of half floats into 4).
    fn out(&self) -> u64 {
        if self.pack {
            self.row / 2
        } else {
            self.row
        }
    }

    /// Whether the title bytes `[from, from + len)` lie in the span this copy will write.
    pub(super) fn overlaps(&self, from: u64, len: u64) -> bool {
        let last =
            (self.slices - 1) * self.slice_pitch + (self.rows - 1) * self.row_pitch + self.out();
        from < self.address + last && self.address < from + len
    }
}

impl VkBackend<'_> {
    /// Copies the box `source_box` of subresource `src` (resource and index) to position
    /// `(x, y, z)` of the footprint `dst` in a buffer.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn copy_to_buffer(
        &mut self,
        d: &Device,
        cb: vk::CommandBuffer,
        staging: &mut Vec<Staging>,
        c: &Command,
        dst: CopyLocation,
        (x, y, z): (u32, u32, u32),
        (src, index): (usize, u32),
        source_box: Option<[u32; 6]>,
    ) {
        let CopyLocation::Footprint {
            resource,
            offset,
            format: placed,
            width,
            height,
            depth,
            row_pitch,
        } = dst
        else {
            return self.skip(c, "unknown destination location");
        };
        // SAFETY: a resource recorded from a live object of ours.
        let Some((bd, base)) = (unsafe { info_of(resource as *mut _) }) else {
            return self.skip(c, "the destination is not ours");
        };
        let Some(img) = self.image(d, cb, src) else {
            return self.skip(c, "the source has no image");
        };
        self.host_to_image(d, cb, src);
        let subresources = img.mips * img.layers;
        let (plane, mip, layer) = (
            index / subresources,
            index % img.mips,
            index % subresources / img.mips,
        );
        let colour = img.info.aspect == vk::ImageAspectFlags::COLOR;
        let aspect = match plane {
            0 if colour => vk::ImageAspectFlags::COLOR,
            0 => vk::ImageAspectFlags::DEPTH,
            1 if img.info.aspect.contains(vk::ImageAspectFlags::STENCIL) => {
                vk::ImageAspectFlags::STENCIL
            }
            _ => return self.skip(c, "subresource out of range"),
        };
        let emulated = self
            .image_desc(src)
            .is_some_and(|r| format::emulates_rgb9e5(r.format, r.flags));
        // bytes of an element (texel or block) in the buffer and as Vulkan reads it
        let element = match aspect {
            vk::ImageAspectFlags::STENCIL => 1,
            vk::ImageAspectFlags::DEPTH if img.info.format == vk::Format::D16_UNORM => 2,
            vk::ImageAspectFlags::DEPTH => 4,
            _ if emulated => 4,
            _ => img.info.bytes,
        };
        let read = if emulated { img.info.bytes } else { element };
        let block = if img.info.compressed { 4 } else { 1 };
        if crate::texture::format_info(placed)
            .is_none_or(|f| f.element_bytes != element || f.block.0 != block)
        {
            return self.skip(c, "a copy to a buffer in another texel size");
        }
        let (mw, mh) = (mip_size(img.width, mip), mip_size(img.height, mip));
        let md = mip_size(img.depth, mip);
        let b = source_box.unwrap_or([0, 0, 0, mw, mh, md]);
        let inside = b[0] < b[3] && b[1] < b[4] && b[2] < b[5];
        if !inside || b[3] > mw || b[4] > mh || b[5] > md {
            return self.skip(c, "an empty or outside source box");
        }
        let (w, h, deep) = (b[3] - b[0], b[4] - b[1], b[5] - b[2]);
        let aligned = [x, y, b[0], b[1]].iter().all(|v| v % block == 0);
        let fits = |at: u32, n: u32, size: u32| at.checked_add(n).is_some_and(|e| e <= size);
        // the footprint of a small mip of a block format is a whole block
        let fits = fits(x, w, width.next_multiple_of(block))
            && fits(y, h, height.next_multiple_of(block))
            && fits(z, deep, depth);
        let pitch = u64::from(row_pitch);
        if bd.dimension != BUFFER
            || !aligned
            || !fits
            || row_pitch % element != 0
            || u64::from(width.div_ceil(block)) * u64::from(element) > pitch
        {
            return self.skip(c, "unsupported footprint");
        }
        let slice_pitch = pitch * u64::from(height.div_ceil(block));
        let (rows, wide) = (u64::from(h.div_ceil(block)), u64::from(w.div_ceil(block)));
        let start = offset
            + u64::from(z) * slice_pitch
            + u64::from(y / block) * pitch
            + u64::from(x / block) * u64::from(element);
        let len =
            u64::from(deep - 1) * slice_pitch + (rows - 1) * pitch + wide * u64::from(element);
        if start.checked_add(len).is_none_or(|e| e > bd.width) {
            return self.skip(c, "footprint outside the buffer");
        }
        let address = base + start;
        // Vulkan asks for a multiple of the element, and of 4 for depth and stencil
        let step = u64::from(if colour { element } else { 4 });
        let direct = (!emulated)
            .then(|| self.draw.mem.translate(address, len))
            .flatten()
            .filter(|m| m.offset % step == 0);
        let (buffer, buffer_offset, row_length, image_height) = match &direct {
            Some(m) => (
                m.buffer,
                m.offset,
                row_pitch / element * block,
                height.next_multiple_of(block),
            ),
            None => {
                let size = wide * u64::from(read) * rows * u64::from(deep);
                let made = stage_bytes(self.gpu, &vec![0; size as usize], staging);
                let (buffer, memory) = match (made, staging.last()) {
                    (Ok(b), Some(s)) => (b, s.memory),
                    (Err(e), _) => return log_once(format!("staging failed: {e}")),
                    (Ok(_), None) => return,
                };
                log_once("a texture to buffer copy is finished by the CPU".into());
                self.readbacks.push(Pending {
                    memory,
                    address,
                    row_pitch: pitch,
                    slice_pitch,
                    rows,
                    slices: u64::from(deep),
                    row: wide * u64::from(read),
                    pack: emulated,
                    later: self.gpu_written.len(),
                });
                (buffer, 0, 0, 0)
            }
        };
        if direct.is_some() {
            // the GPU writes the title's memory: the textures over it must be looked at again.
            // Row by row: a CPU-finished copy beside this one in the footprint keeps its rows.
            for s in 0..u64::from(deep) {
                self.gpu_written.push(Written {
                    address: (address + s * slice_pitch) as usize,
                    len: (wide * u64::from(element)) as usize,
                    pitch: pitch as usize,
                    rows: rows as usize,
                });
            }
        }
        let region = [vk::BufferImageCopy {
            buffer_offset,
            buffer_row_length: row_length,
            buffer_image_height: image_height,
            image_subresource: vk::ImageSubresourceLayers {
                aspect_mask: aspect,
                mip_level: mip,
                base_array_layer: layer,
                layer_count: 1,
            },
            image_offset: vk::Offset3D {
                x: b[0] as i32,
                y: b[1] as i32,
                z: b[2] as i32,
            },
            image_extent: vk::Extent3D {
                width: w,
                height: h,
                depth: deep,
            },
        }];
        let host = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ)];
        global_barrier(d, cb);
        // SAFETY: `cb` is recording outside a rendering instance; the image is in GENERAL; the
        // range lies in the import `translate` returned, or in the staging buffer made for it.
        unsafe {
            d.cmd_copy_image_to_buffer(cb, img.image, vk::ImageLayout::GENERAL, buffer, &region);
            d.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &host,
                &[],
                &[],
            );
        }
        self.stats.copies += 1;
    }

    /// Writes to title memory what the submission, now done, read into staging buffers.
    /// `done` false: the submission failed, and nothing is written.
    pub(super) fn finish_readbacks(&mut self, done: bool) {
        let readbacks = std::mem::take(&mut self.readbacks);
        if !done {
            return;
        }
        let (written, d) = (&self.gpu_written, &self.gpu.device);
        for p in readbacks {
            let n = (p.row * p.rows * p.slices) as usize;
            // SAFETY: host-visible, coherent memory of at least `n` bytes, freed after this.
            let mapped =
                unsafe { d.map_memory(p.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) };
            let Ok(at) = mapped else {
                log_once("a texture readback could not be mapped".into());
                continue;
            };
            // SAFETY: as above.
            let read = unsafe { std::slice::from_raw_parts(at.cast::<u8>(), n) }.to_vec();
            // SAFETY: mapped above.
            unsafe { d.unmap_memory(p.memory) };
            let out = p.out() as usize;
            let later = &written[p.later.min(written.len())..];
            let mut packed = vec![0; if p.pack { out } else { 0 }];
            for (i, row) in read.chunks_exact(p.row as usize).enumerate() {
                let (slice, line) = (i as u64 / p.rows, i as u64 % p.rows);
                let to = (p.address + slice * p.slice_pitch + line * p.row_pitch) as usize;
                let bytes = if p.pack {
                    rgb9e5::compress(row, &mut packed);
                    &packed[..]
                } else {
                    row
                };
                // a write after this copy in the stream wins: keep its bytes, write the rest
                for (a, b) in uncovered(to, to + out, later) {
                    // SAFETY: `copy_to_buffer` checked that every destination row lies in the
                    // buffer, which is title memory.
                    let at = unsafe { std::slice::from_raw_parts_mut(a as *mut u8, b - a) };
                    at.copy_from_slice(&bytes[a - to..b - to]);
                }
            }
        }
    }
}

/// The pieces of `[from, to)` none of `writes` covers, in address order.
fn uncovered(from: usize, to: usize, writes: &[Written]) -> Vec<(usize, usize)> {
    let mut covered: Vec<_> = writes.iter().flat_map(|w| w.pieces(from, to)).collect();
    covered.sort_unstable();
    let (mut pieces, mut at) = (Vec::new(), from);
    for (a, b) in covered {
        if at < a {
            pieces.push((at, a));
        }
        at = at.max(b);
    }
    if at < to {
        pieces.push((at, to));
    }
    pieces
}

#[cfg(test)]
mod tests {
    use super::{uncovered, Pending, Written};
    use ash::vk;

    fn pending(pack: bool) -> Pending {
        Pending {
            memory: vk::DeviceMemory::null(),
            address: 0x1000,
            row_pitch: 256,
            slice_pitch: 1024,
            rows: 2,
            slices: 1,
            row: 64,
            pack,
            later: 0,
        }
    }

    #[test]
    fn a_packed_readback_spans_the_bytes_it_writes() {
        // rows at 0x1000 and 0x1100, 64 bytes read, 32 written once packed
        assert!(pending(false).overlaps(0x1100 + 40, 4));
        assert!(!pending(true).overlaps(0x1100 + 40, 4));
        assert!(pending(true).overlaps(0x1100 + 28, 4));
        assert!(!pending(true).overlaps(0x1000 - 4, 4));
    }

    #[test]
    fn a_footprint_write_covers_its_rows_not_the_pitch_gaps() {
        // 3 rows of 32 bytes, 256 apart, from 0x1000
        let w = Written {
            address: 0x1000,
            len: 32,
            pitch: 256,
            rows: 3,
        };
        let all: Vec<_> = w.pieces(0, 0x2000).collect();
        assert_eq!(all, [(0x1000, 0x1020), (0x1100, 0x1120), (0x1200, 0x1220)]);
        // the column beside it in the footprint
        assert_eq!(w.pieces(0x1120, 0x1140).next(), None);
        assert_eq!(w.pieces(0x1020, 0x1100).next(), None);
        assert_eq!(
            w.pieces(0x1110, 0x1130).collect::<Vec<_>>(),
            [(0x1110, 0x1120)]
        );
        assert_eq!(w.pieces(0x1300, 0x1400).next(), None);
        let r = Written::range(0x1000, 16);
        assert_eq!(
            r.pieces(0x1008, 0x1100).collect::<Vec<_>>(),
            [(0x1008, 0x1010)]
        );
    }

    #[test]
    fn a_partly_covered_row_keeps_its_uncovered_pieces() {
        let range = Written::range;
        assert_eq!(uncovered(0x100, 0x120, &[]), [(0x100, 0x120)]);
        assert_eq!(
            uncovered(0x100, 0x120, &[range(0x108, 16)]),
            [(0x100, 0x108), (0x118, 0x120)]
        );
        // overlapping and out of order writes, one past the row
        let writes = [range(0x110, 0x20), range(0x0f0, 0x14), range(0x10c, 2)];
        assert_eq!(
            uncovered(0x100, 0x120, &writes),
            [(0x104, 0x10c), (0x10e, 0x110)]
        );
        assert_eq!(uncovered(0x100, 0x120, &[range(0x0f0, 0x40)]), []);
        // a footprint write crossing the row in a gap between its runs leaves it whole
        let footprint = Written {
            address: 0x020,
            len: 0x20,
            pitch: 0x100,
            rows: 4,
        };
        assert_eq!(uncovered(0x100, 0x120, &[footprint]), [(0x100, 0x120)]);
    }
}
