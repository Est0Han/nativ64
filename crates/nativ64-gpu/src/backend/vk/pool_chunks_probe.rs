//! Probe of "option B" for a Vulkan-visible pool: one memfd mapped once at a private shadow
//! address and imported in big chunks, while guest-style views of the same file at other
//! addresses are read and written by the CPU. Checks that the GPU and the views see the same
//! bytes and logs what each chunk import costs. Skips when there is no Vulkan device or when
//! the driver refuses to import a shared mapping (`--nocapture` shows the numbers).

// the loops index several views of the same slots
#![allow(clippy::needless_range_loop)]

use super::tests::{gpu_changes_lock, gpu_or_skip};
use super::Gpu;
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
    // these tests fill shared memory, which a test holding this lock measures
    let _shared = gpu_changes_lock();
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
                    println!(
                        "import chunk {c}: {ms:.1} ms (unpopulated), device address {:#x}",
                        b.address
                    );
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
        println!(
            "re-import chunk 0 (populated): {:.1} ms",
            t.elapsed().as_secs_f64() * 1e3
        );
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
        println!(
            "GPU copy of {N} slots: {:.2} ms",
            t.elapsed().as_secs_f64() * 1e3
        );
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
                d.cmd_fill_buffer(
                    cmd,
                    imports[c].buffer,
                    o as u64,
                    SLOT as u64,
                    0xC0DE_0000 + k as u32,
                );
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

/// A memfd of `len` bytes and a shadow mapping of `span` bytes of it (past its end: address
/// space only).
///
/// # Safety
/// The mapping lives until the process ends; nothing past the file's end may be touched.
unsafe fn shadowed(len: usize, span: usize) -> (Fd, usize) {
    let fd = libc::memfd_create(c"pool-probe".as_ptr(), 0);
    assert!(fd >= 0);
    let fd = Fd(fd);
    assert_eq!(libc::ftruncate(fd.0, len as libc::off_t), 0);
    let shadow = libc::mmap(
        std::ptr::null_mut(),
        span,
        libc::PROT_READ | libc::PROT_WRITE,
        libc::MAP_SHARED | libc::MAP_NORESERVE,
        fd.0,
        0,
    );
    assert_ne!(shadow, libc::MAP_FAILED);
    (fd, shadow as usize)
}

/// A view of file slot `slot` at an address the kernel picks.
unsafe fn new_view(fd: i32, slot: usize) -> *mut u32 {
    let m = libc::mmap(
        std::ptr::null_mut(),
        SLOT,
        libc::PROT_READ | libc::PROT_WRITE,
        libc::MAP_SHARED,
        fd,
        (slot * SLOT) as libc::off_t,
    );
    assert_ne!(m, libc::MAP_FAILED, "view mmap");
    m as *mut u32
}

/// A GPU copy of one slot between two places of imported chunks.
fn copy_slot(g: &Gpu, src: (vk::Buffer, usize), dst: (vk::Buffer, usize)) {
    g.submit_once(|d, cmd| {
        let r = vk::BufferCopy::default()
            .src_offset((src.1 * SLOT) as u64)
            .dst_offset((dst.1 * SLOT) as u64)
            .size(SLOT as u64);
        // SAFETY: both slots lie in their buffers.
        unsafe { d.cmd_copy_buffer(cmd, src.0, dst.0, &[r]) };
    })
    .unwrap();
}

unsafe fn fill(view: *mut u32, tag: u32) {
    for w in 0..SLOT / 4 {
        *view.add(w) = tag ^ w as u32;
    }
}

/// Words of `view` that are not `tag ^ index` (`tag` None: not zero).
unsafe fn wrong(view: *const u32, tag: Option<u32>) -> usize {
    (0..SLOT / 4)
        .filter(|&w| view.add(w).read_volatile() != tag.map_or(0, |t| t ^ w as u32))
        .count()
}

/// A slot freed and reused after its chunk was imported: zeroed through the shadow, the GPU
/// must read zeros, then the new owner's writes. Also logs what a hole punch does instead.
#[test]
fn reused_and_punched_slots_of_an_imported_chunk() {
    // these tests fill shared memory, which a test holding this lock measures
    let _shared = gpu_changes_lock();
    let Some(g) = gpu_or_skip() else { return };
    const LEN: usize = 16 * MIB;
    // SAFETY: plain system calls on memory this test owns; all accesses lie in the file.
    unsafe {
        let (fd, shadow) = shadowed(LEN, LEN);
        let chunk = match g.import_host(shadow as *mut u8, LEN) {
            Ok(b) => b,
            Err(e) => {
                println!("E6 skipped: the driver refuses a shared import ({e})");
                return;
            }
        };
        let b = chunk.buffer;
        // slot 1 is the one reused, slot 2 punched, slot 9 receives the GPU's copies
        let out = new_view(fd.0, 9);
        let old = new_view(fd.0, 1);
        fill(old, 0xAAAA_0000);
        copy_slot(&g, (b, 1), (b, 9));
        assert_eq!(wrong(out, Some(0xAAAA_0000)), 0);
        // free: the guest view goes, the slot is zeroed through the shadow
        libc::munmap(old as *mut _, SLOT);
        std::ptr::write_bytes((shadow + SLOT) as *mut u8, 0, SLOT);
        copy_slot(&g, (b, 1), (b, 9));
        let after_zero = wrong(out, None);
        // reuse: a new view elsewhere
        let new = new_view(fd.0, 1);
        let seen = wrong(new, None);
        fill(new, 0xBBBB_0000);
        copy_slot(&g, (b, 1), (b, 9));
        let after_write = wrong(out, Some(0xBBBB_0000));
        println!(
            "E6 zero-on-reuse: wrong words: GPU after zeroing {after_zero}, new view {seen}, \
             GPU after the new owner's write {after_write}"
        );
        assert_eq!((after_zero, seen, after_write), (0, 0, 0));

        let first = new_view(fd.0, 2);
        fill(first, 0xCCCC_0000);
        copy_slot(&g, (b, 2), (b, 9));
        assert_eq!(wrong(out, Some(0xCCCC_0000)), 0);
        libc::munmap(first as *mut _, SLOT);
        let punched = libc::fallocate(
            fd.0,
            libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE,
            (2 * SLOT) as libc::off_t,
            SLOT as libc::off_t,
        );
        let second = new_view(fd.0, 2);
        let cpu_zero = wrong(second, None);
        fill(second, 0xDDDD_0000);
        copy_slot(&g, (b, 2), (b, 9));
        println!(
            "E6 punch (fallocate {punched}): CPU non-zero words {cpu_zero}; after a CPU write the \
             GPU copy differs from the new data in {} words, from the old data in {}, from zero \
             in {}",
            wrong(out, Some(0xDDDD_0000)),
            wrong(out, Some(0xCCCC_0000)),
            wrong(out, None),
        );
        // the other direction: a GPU write after the punch
        copy_slot(&g, (b, 1), (b, 2));
        println!(
            "E6 punch: GPU write into the punched slot, CPU view differs in {} words",
            wrong(second, Some(0xBBBB_0000))
        );
        drop(chunk);
    }
}

/// How the part of the file grown after the first import is offered to the driver.
#[derive(Clone, Copy, Debug)]
enum Grown {
    /// Through the shadow made before the growth, pages never touched.
    Shadow,
    /// The same, the part allocated (`fallocate`) first.
    Allocated,
    /// Through a mapping of that part made after the growth.
    Remapped,
}

/// One round of E7: import chunk 0 of a one-chunk file, optionally try imports past its end,
/// grow it, import the second chunk as `how` says; when accepted, check that GPU copies
/// between the chunks and guest-style views agree. False when the second import is refused.
unsafe fn grow_round(g: &Gpu, how: Grown, past_end_first: bool) -> bool {
    const LEN: usize = 64 * MIB;
    let per = LEN / SLOT;
    let (fd, shadow) = shadowed(LEN, 4 * LEN);
    let zero = g
        .import_host(shadow as *mut u8, LEN)
        .expect("import of chunk 0");
    let a = new_view(fd.0, 3);
    fill(a, 0x1111_0000);
    if past_end_first {
        for (what, at) in [("wholly", LEN), ("half", LEN / 2)] {
            match g.import_host((shadow + at) as *mut u8, LEN) {
                Ok(_) => println!("E7 import {what} past the end of the file: accepted"),
                Err(e) => println!("E7 import {what} past the end of the file: refused ({e})"),
            }
        }
    }
    assert_eq!(libc::ftruncate(fd.0, 2 * LEN as libc::off_t), 0);
    let at = match how {
        Grown::Shadow => shadow + LEN,
        Grown::Allocated => {
            let r = libc::fallocate(fd.0, 0, LEN as libc::off_t, LEN as libc::off_t);
            assert_eq!(r, 0);
            shadow + LEN
        }
        Grown::Remapped => {
            let m = libc::mmap(
                std::ptr::null_mut(),
                LEN,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd.0,
                LEN as libc::off_t,
            );
            assert_ne!(m, libc::MAP_FAILED);
            m as usize
        }
    };
    let case = format!("{how:?}, past-end attempts first: {past_end_first}");
    let one = match g.import_host(at as *mut u8, LEN) {
        Ok(b) => b,
        Err(e) => {
            println!("E7 after growth ({case}): refused ({e})");
            return false;
        }
    };
    let c = new_view(fd.0, per + 5);
    let from_zero = new_view(fd.0, per + 6);
    let from_one = new_view(fd.0, 4);
    fill(c, 0x2222_0000);
    copy_slot(g, (zero.buffer, 3), (one.buffer, 6));
    copy_slot(g, (one.buffer, 5), (zero.buffer, 4));
    let bad = (
        wrong(from_zero, Some(0x1111_0000)),
        wrong(from_one, Some(0x2222_0000)),
        wrong(a, Some(0x1111_0000)),
    );
    println!(
        "E7 after growth ({case}): accepted; wrong words chunk0->1, chunk1->0, chunk0 source: \
         {bad:?}"
    );
    assert_eq!(bad, (0, 0, 0));
    drop(one);
    drop(zero);
    true
}

/// The pool file grows after a chunk was imported: which imports of the new part the driver
/// accepts (logged), the accepted ones checked for coherence.
#[test]
fn growth_of_the_file_after_a_chunk_import() {
    // these tests fill shared memory, which a test holding this lock measures
    let _shared = gpu_changes_lock();
    let Some(g) = gpu_or_skip() else { return };
    // SAFETY: plain system calls on memory this test owns; nothing past the end of a file is
    // accessed (an import made there is dropped unused).
    unsafe {
        let (_fd, shadow) = shadowed(SLOT, SLOT);
        if let Err(e) = g.import_host(shadow as *mut u8, SLOT) {
            println!("E7 skipped: the driver refuses a shared import ({e})");
            return;
        }
        let cases = [Grown::Shadow, Grown::Allocated, Grown::Remapped];
        for past_end_first in [false, true] {
            for how in cases {
                grow_round(&g, how, past_end_first);
            }
        }
    }
}
