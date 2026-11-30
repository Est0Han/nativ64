//! Probe of "option B" for a Vulkan-visible pool: one memfd mapped once at a private shadow
//! address and imported in big chunks, while guest-style views of the same file at other
//! addresses are read and written by the CPU. Checks that the GPU and the views see the same
//! bytes and logs what each chunk import costs. Skips when there is no Vulkan device or when
//! the driver refuses to import a shared mapping (`--nocapture` shows the numbers).

use super::tests::gpu_or_skip;
use ash::vk;
use std::time::Instant;

const MIB: usize = 1 << 20;
const FILE: usize = 1024 * MIB;
const CHUNK: usize = 256 * MIB;
const SLOT: usize = 64 << 10;

struct Fd(i32);
impl Drop for Fd {
    fn drop(&mut self) {
        // SAFETY: the descriptor is ours.
        unsafe { libc::close(self.0) };
    }
}

/// A view of `SLOT` bytes of file slot `slot` at `at` (MAP_FIXED over our reservation).
fn view(fd: i32, at: usize, slot: usize) -> *mut u32 {
    // SAFETY: `at` lies in a reservation made by the caller.
    let m = unsafe {
        libc::mmap(
            at as *mut _,
            SLOT,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED | libc::MAP_FIXED,
            fd,
            (slot * SLOT) as libc::off_t,
        )
    };
    assert_ne!(m, libc::MAP_FAILED, "view mmap");
    m as *mut u32
}

#[test]
fn memfd_chunk_imports_are_coherent_with_guest_views() {
    let Some(g) = gpu_or_skip() else { return };
    let align = g.import_alignment();
    println!("device {}, import alignment {align:#x}", g.name());
    // SAFETY: plain system calls on memory this test owns.
    unsafe {
        let fd = libc::memfd_create(c"pool-probe".as_ptr(), 0);
        assert!(fd >= 0);
        let fd = Fd(fd);
        assert_eq!(libc::ftruncate(fd.0, FILE as libc::off_t), 0);
        let shadow = libc::mmap(
            std::ptr::null_mut(),
            FILE,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED,
            fd.0,
            0,
        );
        assert_ne!(shadow, libc::MAP_FAILED);
        let shadow = shadow as usize;

        // Guest-style views, in a reservation elsewhere: slots in a shuffled order, and a
        // second alias of every slot.
        const N: usize = 48;
        let reserve = libc::mmap(
            std::ptr::null_mut(),
            2 * N * SLOT,
            libc::PROT_NONE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        );
        assert_ne!(reserve, libc::MAP_FAILED);
        let reserve = reserve as usize;
        // slot numbers spread over the four chunks, in a scattered order
        let per_chunk = CHUNK / SLOT;
        let slots: Vec<usize> = (0..N)
            .map(|i| (i % 4) * per_chunk + (i * 37 + 11) % per_chunk)
            .collect();
        let primary: Vec<*mut u32> = slots
            .iter()
            .enumerate()
            .map(|(i, &s)| view(fd.0, reserve + i * SLOT, s))
            .collect();
        let alias: Vec<*mut u32> = slots
            .iter()
            .enumerate()
            .map(|(i, &s)| view(fd.0, reserve + (N + i) * SLOT, s))
            .collect();

        // Four imports of the shadow, one per chunk.
        let mut imports = Vec::new();
        for c in 0..FILE / CHUNK {
            let t = Instant::now();
            let r = g.import_host((shadow + c * CHUNK) as *mut u8, CHUNK);
            let ms = t.elapsed().as_secs_f64() * 1e3;
            match r {
                Ok(b) => {
                    println!("import chunk {c}: {ms:.1} ms (unpopulated), device address {:#x}", b.address);
                    imports.push(b);
                }
                Err(e) => {
                    println!("skipped: the driver refuses a shared import ({e}) after {ms:.1} ms");
                    return;
                }
            }
        }
        // Importing again once populated (a re-import after a grow of the pool).
        let t = Instant::now();
        let again = g.import_host(shadow as *mut u8, CHUNK).expect("re-import");
        println!("re-import chunk 0 (populated): {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
        drop(again);

        let at = |slot: usize| (slot / per_chunk, (slot % per_chunk) * SLOT);
        let words = SLOT / 4;
        // 1. CPU write through the primary view, GPU copy of each slot's first half onto its
        // second half, CPU read through the alias.
        for i in 0..N {
            for w in 0..words {
                *primary[i].add(w) = (i * 0x10001 + w) as u32 ^ 0xA5A5_0000;
            }
        }
        let half = (SLOT / 2) as u64;
        let t = Instant::now();
        g.submit_once(|d, cmd| {
            for &s in &slots {
                let (c, o) = at(s);
                let r = vk::BufferCopy::default()
                    .src_offset(o as u64)
                    .dst_offset(o as u64 + half)
                    .size(half);
                d.cmd_copy_buffer(cmd, imports[c].buffer, imports[c].buffer, &[r]);
            }
        })
        .unwrap();
        println!("GPU copy of {N} slots: {:.2} ms", t.elapsed().as_secs_f64() * 1e3);
        let mut bad = 0;
        for i in 0..N {
            for w in 0..words / 2 {
                let want = (i * 0x10001 + w) as u32 ^ 0xA5A5_0000;
                // read through the alias, a different VMA than the one written
                if *alias[i].add(words / 2 + w) != want {
                    bad += 1;
                }
            }
        }
        println!("GPU copy -> CPU alias read: {bad} wrong words");
        assert_eq!(bad, 0);

        // 2. GPU fill -> CPU read through primary views and through the shadow.
        g.submit_once(|d, cmd| {
            for (k, &s) in slots.iter().enumerate() {
                let (c, o) = at(s);
                d.cmd_fill_buffer(cmd, imports[c].buffer, o as u64, SLOT as u64, 0xC0DE_0000 + k as u32);
            }
        })
        .unwrap();
        let mut bad = 0;
        for k in 0..N {
            let want = 0xC0DE_0000 + k as u32;
            for w in (0..words).step_by(97) {
                if *primary[k].add(w) != want || *alias[k].add(w) != want {
                    bad += 1;
                }
                let (c, o) = at(slots[k]);
                if *((shadow + c * CHUNK + o) as *const u32).add(w) != want {
                    bad += 1;
                }
            }
        }
        println!("GPU fill -> CPU read (primary, alias, shadow): {bad} wrong words");
        assert_eq!(bad, 0);

        // 3. CPU write through a view after the GPU wrote, then a GPU copy reads it back
        // (the copy goes slot k -> the first half of slot k+... of the same chunk).
        for k in 0..N {
            *alias[k].add(0) = 0x7E57_0000 + k as u32;
        }
        g.submit_once(|d, cmd| {
            for &s in &slots {
                let (c, o) = at(s);
                let r = vk::BufferCopy::default()
                    .src_offset(o as u64)
                    .dst_offset(o as u64 + 4096)
                    .size(4);
                d.cmd_copy_buffer(cmd, imports[c].buffer, imports[c].buffer, &[r]);
            }
        })
        .unwrap();
        let mut bad = 0;
        for k in 0..N {
            if *primary[k].add(1024) != 0x7E57_0000 + k as u32 {
                bad += 1;
            }
        }
        println!("CPU write -> GPU copy -> CPU read: {bad} wrong words");
        assert_eq!(bad, 0);

        // 4. CPU read bandwidth of a guest view vs the shadow (same pages): both are plain
        // write-back mappings of one memfd, so equal by construction; logged for the record.
        let t = Instant::now();
        let mut sum = 0u64;
        for _ in 0..200 {
            for k in 0..N {
                for w in (0..words).step_by(16) {
                    sum = sum.wrapping_add(*primary[k].add(w) as u64);
                }
            }
        }
        println!(
            "CPU sequential read through views: {:.1} MB/s (sum {sum})",
            (200 * N * SLOT) as f64 / 1e6 / t.elapsed().as_secs_f64()
        );
        drop(imports);
    }
}
