//! Graphics and compute pipelines from the title's pipeline objects (chunk 10a, `docs/shaders.md`,
//! Chunk 10 design): the VS and PS translated as a linked pair (`io::translate_pair`; a missing
//! PS is a depth-only pipeline; the pair's static samplers are the immutable samplers of set 1
//! and pick the pipeline layout, chunk 10b), the fixed state read by `pipeline_state`, the formats from the
//! description, and dynamic rendering (no render pass).
//!
//! A pipeline is built for the first submission that uses it (all of a submission's missing
//! ones together, on several threads, before it is recorded; a variant for another target
//! format at its draw) and cached by its serial with its outcome:
//! `Built`, or `Failed(reason)` logged once, after which its draws are skipped. A pipeline is
//! refused (with the reason) when it has an unsupported stage, reads
//! an address the backend cannot translate, uses a logic op, dual-source blending without
//! `dualSrcBlend` or with multiple targets, conservative
//! rasterization without `VK_EXT_conservative_rasterization` (with it: overestimation),
//! multisampling, a patch or adjacency topology, an instance step rate above 1,
//! or a format with no Vulkan mapping. A rectangle list (list topology 17) uses a second variant
//! of the pipeline with a geometry stage made from the vertex outputs (`spirv::rect`).
//! Set `NATIV64_SHADER_VALIDATE` to have every module run through `spirv-val` (a failure is logged; the pipeline is still built).
//!
//! Dynamic state: viewport, scissor, blend constants, stencil reference, primitive topology,
//! vertex binding strides and primitive restart; everything else (cull, front face, depth
//! test, blend) is the pipeline's own. A vertex input is a VS input matched with the input
//! element of the same semantic name and index (the VS's own location), binding = input slot.
//!
//! A compute pipeline (chunk 10c) is its one CS translated by `io::translate_stage` (pipeline
//! layout as the graphics ones: set 0, the static samplers' set 1, the root block address as
//! push constant); a translator refusal is its `Failed` reason.
//!
//! Mesh pipelines use the same linked translation and fixed state with MESH_EXT and optional
//! TASK_EXT stages, without vertex input, input assembly or their dynamic states. Mesh support
//! is optional on the device; missing features, translator coverage and excessive declared
//! workgroup/output sizes are pipeline refusals. The current translator has no amplification
//! I/O, so an amplification blob is refused before driver pipeline creation.
//!
//! shortcuts: the depth bias clamp and the depth bounds test are ignored; one viewport and one
//! scissor; `FrontCounterClockwise` false is `CLOCKWISE` **[unverified]** (the viewport is
//! flipped, which keeps the D3D screen orientation); an element whose format has no vertex
//! mapping fails the pipeline.

use super::bindless::{Bindless, Layouts};
use super::format::{self, FormatInfo, FLAG_DEPTH_STENCIL, FLAG_RENDER_TARGET};
use super::sampler::SamplerCache;
use super::{log_once, parallel, profile, Gpu};
use crate::d3d12::pipeline::{GraphicsState, PipelineData};
use crate::d3d12::pipeline_state::{fixed_state, Blend, FixedState, StencilFace};
use crate::fx::{HashMap, HashSet};
use crate::shader::io::{self, StageIo};
use crate::shader::native::RootLayout;
use crate::shader::resource::SamplerDesc;
use crate::shader::spirv::rect::rectangle_gs;
use crate::shader::{parse, ParsedShader};
use ash::vk;
use std::sync::Mutex;
use std::time::Instant;

/// A built pipeline and what a draw needs to know about it.
#[derive(Clone)]
pub struct Built {
    pub pipeline: vk::Pipeline,
    pub mesh: bool,
    pub task: bool,
    /// The pipeline layout and the set of static samplers to bind at set 1, if any.
    pub layouts: Layouts,
    /// The layout rows of both stages, to fill the root block.
    pub rows: Vec<RootLayout>,
    /// Per render target slot: its DXGI format (0: no target) and Vulkan format.
    pub color: Vec<(u32, vk::Format)>,
    /// The depth-stencil format, if the pipeline has one.
    pub depth: Option<(u32, FormatInfo)>,
    /// Input slots the vertex input reads, in order.
    pub vertex_slots: Vec<u32>,
    /// The index buffer's strip cut is on.
    pub strip_cut: bool,
    /// The raw topology type the pipeline's description or stream held.
    pub topology_type: u32,
    /// The list topology of the pipeline's class (dynamic topologies must stay in it).
    pub topology: vk::PrimitiveTopology,
}

pub enum Outcome {
    Built(Built),
    Failed(String),
}

pub struct Pipelines<'g> {
    gpu: &'g Gpu,
    /// By serial, whether the pipeline is the rectangle-list variant (it has a geometry stage),
    /// the replaced target formats and the subgroup size the stages are translated for.
    map: HashMap<(u64, bool, Vec<u32>, u32), Outcome>,
}

impl<'g> Pipelines<'g> {
    /// Pipelines built or refused so far.
    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn new(gpu: &'g Gpu) -> Self {
        Pipelines {
            gpu,
            map: HashMap::default(),
        }
    }

    /// The outcome for `pd`, building it the first time. `rect` asks for the variant that
    /// completes rectangle lists with a geometry stage (`spirv::rect`). `formats` replaces the
    /// description's render target formats (DXGI, per slot, 0: keep) for a pipeline that is
    /// bound to a target of another format of the same family (sRGB against UNORM); empty keeps
    /// the description's.
    pub fn get(
        &mut self,
        bindless: &mut Bindless<'_>,
        samplers: &mut SamplerCache<'_>,
        pd: &PipelineData,
        rect: bool,
        formats: &[u32],
    ) -> &Outcome {
        let gpu = self.gpu;
        let key = (pd.serial, rect, formats.to_vec(), gpu.subgroups.size);
        self.map.entry(key).or_insert_with(|| {
            // the title waits for this compile (`nativ64::stall`)
            let _busy = nativ64::stall::busy();
            let _step = profile::step(profile::Step::Pipeline);
            let t0 = Instant::now();
            let shared = Mutex::new((bindless, samplers));
            let job = Job {
                pd,
                rect,
                injected: injected(pd.serial),
            };
            let built = compile(gpu, &layouts_of(&shared), &job, formats);
            profile::exec_add(profile::Exec::Pipelines, 1);
            profile::exec_since(profile::Exec::PipelineNs, t0);
            outcome(pd, rect, built)
        })
    }

    /// Builds together, on several threads, those of `wanted` (pipeline, rectangle variant;
    /// the description's formats) that have no outcome yet, and returns when all have one.
    /// Translation and the driver's compile run side by side; the pipeline layouts, which
    /// the batch shares, are made one at a time.
    pub fn prefetch(
        &mut self,
        bindless: &mut Bindless<'_>,
        samplers: &mut SamplerCache<'_>,
        wanted: &[(&PipelineData, bool)],
    ) {
        let gpu = self.gpu;
        let key = |pd: &PipelineData, rect| (pd.serial, rect, Vec::new(), gpu.subgroups.size);
        let mut seen = HashSet::default();
        let jobs: Vec<Job> = wanted
            .iter()
            .filter(|&&(pd, rect)| {
                !self.map.contains_key(&key(pd, rect)) && seen.insert((pd.serial, rect))
            })
            .map(|&(pd, rect)| Job {
                pd,
                rect,
                injected: injected(pd.serial),
            })
            .collect();
        if jobs.is_empty() {
            return;
        }
        // a cold cache holds the title up for tens of seconds here (`nativ64::stall`)
        let _busy = nativ64::stall::busy();
        let _step = profile::step(profile::Step::Pipeline);
        let t0 = Instant::now();
        // the trace names the one pipeline being built
        let workers = if trace::enabled() {
            1
        } else {
            parallel::workers()
        };
        let shared = Mutex::new((bindless, samplers));
        let layouts = layouts_of(&shared);
        let built = parallel::map(&jobs, workers, |job| compile(gpu, &layouts, job, &[]));
        profile::exec_add(profile::Exec::Pipelines, jobs.len() as u64);
        profile::exec_since(profile::Exec::PipelineNs, t0);
        if t0.elapsed() >= profile::SLOW_EXECUTE {
            eprintln!(
                "nativ64-gpu: compiled {} pipelines on up to {workers} threads in {} ms",
                jobs.len(),
                t0.elapsed().as_millis()
            );
        }
        for (job, built) in jobs.iter().zip(built) {
            self.map
                .insert(key(job.pd, job.rect), outcome(job.pd, job.rect, built));
        }
    }

    /// How many pipelines were built (tests).
    #[cfg(test)]
    pub fn built(&self) -> usize {
        self.map
            .values()
            .filter(|o| matches!(o, Outcome::Built(_)))
            .count()
    }
}

impl Drop for Pipelines<'_> {
    fn drop(&mut self) {
        for o in self.map.values() {
            if let Outcome::Built(b) = o {
                // SAFETY: built by us; the queue is idle when the backend drops.
                unsafe { self.gpu.device.destroy_pipeline(b.pipeline, None) };
            }
        }
    }
}

/// One pipeline to build.
struct Job<'a> {
    pd: &'a PipelineData,
    rect: bool,
    /// Taken on the replay thread: the tests' injected modules are its own.
    injected: Option<Injected>,
}

/// Makes the pipeline layout of a list of static samplers, from any thread of a batch.
type LayoutsOf<'a> = dyn Fn(&[SamplerDesc]) -> Result<Layouts, String> + Sync + 'a;

fn layouts_of<'a, 'b, 'c, 'g, 'h>(
    shared: &'a Mutex<(&'b mut Bindless<'g>, &'c mut SamplerCache<'h>)>,
) -> impl Fn(&[SamplerDesc]) -> Result<Layouts, String> + Sync + use<'a, 'b, 'c, 'g, 'h> {
    move |statics| {
        let mut both = shared.lock().unwrap_or_else(|e| e.into_inner());
        let (bindless, samplers) = &mut *both;
        bindless.layouts(statics, samplers)
    }
}

/// Builds one job, traced and timed (any thread).
fn compile(
    gpu: &Gpu,
    layouts: &LayoutsOf<'_>,
    job: &Job<'_>,
    formats: &[u32],
) -> Result<Built, String> {
    let t0 = Instant::now();
    trace::begin(job.pd, job.rect, formats);
    let built = build(
        gpu,
        layouts,
        job.pd,
        job.rect,
        formats,
        job.injected.as_ref(),
    );
    trace::end(job.pd, t0.elapsed());
    built
}

/// What is kept of a build; a refusal is logged.
fn outcome(pd: &PipelineData, rect: bool, built: Result<Built, String>) -> Outcome {
    match built {
        Ok(b) => Outcome::Built(b),
        Err(why) => {
            let kind = if rect { " as a rectangle list" } else { "" };
            let tag = if pd.stages.iter().any(|s| s.name == "amplification") {
                " [amplification+mesh]"
            } else if pd.stages.iter().any(|s| s.name == "mesh") {
                " [mesh]"
            } else {
                ""
            };
            log_once(format!(
                "pipeline {}{tag} is not replayed{kind}: {why}",
                pd.serial
            ));
            Outcome::Failed(why)
        }
    }
}

/// What a pipeline creation is doing, for one that never returns: `NATIV64_PIPELINE_TRACE=<dir>`
/// keeps `<dir>/pending.txt` naming the pipeline being built (serial, stage blob hashes as
/// `NATIV64_DUMP_SHADERS` names them, phase) and writes each module handed to the driver as
/// `<dir>/<serial>-<stage>.spv`. A creation over a second is logged whatever the switch.
mod trace {
    use super::PipelineData;
    use crate::shader::fnv1a64;
    use std::fmt::Write as _;
    use std::path::PathBuf;
    use std::time::Duration;

    pub fn enabled() -> bool {
        dir().is_some()
    }

    fn dir() -> Option<PathBuf> {
        std::env::var_os("NATIV64_PIPELINE_TRACE").map(PathBuf::from)
    }

    fn note(line: &str, append: bool) {
        let Some(dir) = dir() else { return };
        let _ = std::fs::create_dir_all(&dir);
        let file = dir.join("pending.txt");
        let _ = if append {
            use std::io::Write as _;
            std::fs::OpenOptions::new()
                .append(true)
                .open(&file)
                .and_then(|mut f| f.write_all(line.as_bytes()))
        } else {
            std::fs::write(&file, line)
        };
    }

    pub fn begin(pd: &PipelineData, rect: bool, formats: &[u32]) {
        if dir().is_none() {
            return;
        }
        let mut line = format!("pipeline {} rect {rect} formats {formats:?}", pd.serial);
        for s in &pd.stages {
            let _ = write!(line, " {} {:016x}", s.name, fnv1a64(&s.bytes));
        }
        line.push_str("\nphase translate\n");
        note(&line, false);
    }

    /// Writes the modules about to be handed to the driver.
    pub fn driver(pd: &PipelineData, modules: &[(&str, &[u32])]) {
        let Some(dir) = dir() else { return };
        for (what, words) in modules {
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let _ = std::fs::write(dir.join(format!("{}-{what}.spv", pd.serial)), bytes);
        }
        note("phase driver\n", true);
    }

    pub fn end(pd: &PipelineData, took: Duration) {
        note(&format!("phase done in {} ms\n", took.as_millis()), true);
        if took >= Duration::from_secs(1) {
            eprintln!(
                "nativ64-gpu: slow pipeline {}: {} ms",
                pd.serial,
                took.as_millis()
            );
        }
    }
}

/// The largest SPIR-V module handed to the driver, in words (8 MiB). The NVIDIA compiler
/// did not finish a 22 MB module (a compute program of 333 KB of native code) in ten
/// minutes, holding its execute (and the title) the whole time; the upscaler's three wave64
/// passes that write and read its flags are 4.9 to 7.6 MiB and take 40 to 70 seconds
/// on their first compilation (subsequent runs use the pipeline cache).
const MAX_MODULE_WORDS: usize = 2 << 20;

/// Refuses a pipeline whose modules the driver would take too long to compile.
fn fits_the_driver(modules: &[(&str, &[u32])]) -> Result<(), String> {
    match modules.iter().find(|(_, w)| w.len() > MAX_MODULE_WORDS) {
        Some((what, w)) => Err(format!(
            "the {what} module is {:.1} MiB of SPIR-V, above the {} MiB the driver is given",
            (w.len() * 4) as f64 / f64::from(1 << 20),
            (MAX_MODULE_WORDS * 4) >> 20
        )),
        None => {
            let total = modules
                .iter()
                .fold(0usize, |n, (_, w)| n.saturating_add(w.len()));
            if total > MAX_MODULE_WORDS {
                return Err(format!(
                    "the pipeline modules total {:.1} MiB of SPIR-V, above the 8 MiB the driver is given",
                    total as f64 * 4.0 / f64::from(1 << 20)
                ));
            }
            Ok(())
        }
    }
}

fn stage<'a>(pd: &'a PipelineData, name: &str) -> Option<&'a [u8]> {
    pd.stages
        .iter()
        .find(|s| s.name == name)
        .map(|s| &s.bytes[..])
}

/// What the shaders of a pipeline read through the descriptors of the resource heap.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HeapReads {
    /// A stage reads the resource heap directly (a layout row of type 5): any descriptor of the
    /// heap can be read, by an index the shader computes.
    pub whole: bool,
    /// The shader resource and unordered access views read through a root table: root
    /// parameter, slot in the table (the used row's table dword / 8: slots are 32 bytes) and
    /// whether it is an array (a stride), whose length is not known.
    pub views: Vec<(u32, u32, bool)>,
}

/// The `HeapReads` of the stages of `pd`; what a stage that does not parse reads is not listed
/// (the pipeline is not replayed).
pub fn heap_reads(pd: &PipelineData) -> HeapReads {
    let mut out = HeapReads::default();
    for name in ["vertex", "pixel", "compute", "mesh", "amplification"] {
        let Some(r) = stage(pd, name)
            .and_then(|b| parse_stage(b, name).ok())
            .and_then(|s| s.record().cloned())
        else {
            continue;
        };
        out.whole |= r.layout.iter().any(|l| l.root_type == 5);
        // shader resource views (kind 0) and unordered access views (kind 3, compute)
        for u in r
            .used
            .iter()
            .filter(|u| matches!(u.kind, 0 | 3) && u.root_type == 3)
        {
            let v = (u32::from(u.root_slot), u.table_offset / 8, u.stride != 0);
            if !out.views.contains(&v) {
                out.views.push(v);
            }
        }
    }
    out
}

fn blend_factor(f: u32) -> Result<vk::BlendFactor, String> {
    use vk::BlendFactor as B;
    Ok(match f {
        1 => B::ZERO,
        2 => B::ONE,
        3 => B::SRC_COLOR,
        4 => B::ONE_MINUS_SRC_COLOR,
        5 => B::SRC_ALPHA,
        6 => B::ONE_MINUS_SRC_ALPHA,
        7 => B::DST_ALPHA,
        8 => B::ONE_MINUS_DST_ALPHA,
        9 => B::DST_COLOR,
        10 => B::ONE_MINUS_DST_COLOR,
        11 => B::SRC_ALPHA_SATURATE,
        14 => B::CONSTANT_COLOR,
        15 => B::ONE_MINUS_CONSTANT_COLOR,
        // D3D12_BLEND values, not the CB_BLEND hardware encoding (whose SRC1 starts at 15).
        16 => B::SRC1_COLOR,
        17 => B::ONE_MINUS_SRC1_COLOR,
        18 => B::SRC1_ALPHA,
        19 => B::ONE_MINUS_SRC1_ALPHA,
        20 => B::CONSTANT_ALPHA,
        21 => B::ONE_MINUS_CONSTANT_ALPHA,
        _ => return Err(format!("blend factor {f}")),
    })
}

/// Dual-source mode changes the meaning of the PS's MRT1 export. Only effective, enabled
/// blend state counts; D3D12 supports this mode on target 0 alone.
fn dual_source(f: &FixedState, formats: &[u32], supported: bool) -> Result<bool, String> {
    let dual = formats.iter().enumerate().any(|(i, &format)| {
        let b = target_blend(f, i, format);
        b.enable
            && [b.src, b.dst, b.src_alpha, b.dst_alpha]
                .iter()
                .any(|v| (16..=19).contains(v))
    });
    if dual && !supported {
        return Err("dual-source blending needs dualSrcBlend, which this device lacks".into());
    }
    if dual && formats.len() != 1 {
        return Err("dual-source blending needs a single color target at slot 0".into());
    }
    Ok(dual)
}

fn blend_op(o: u32) -> Result<vk::BlendOp, String> {
    Ok(match o {
        1 => vk::BlendOp::ADD,
        2 => vk::BlendOp::SUBTRACT,
        3 => vk::BlendOp::REVERSE_SUBTRACT,
        4 => vk::BlendOp::MIN,
        5 => vk::BlendOp::MAX,
        _ => return Err(format!("blend operation {o}")),
    })
}

/// The blend state of an A8_UNORM target (stored as R8): the alpha factors and operation act on
/// the one stored channel, and only the alpha write bit counts (red in the image).
fn a8_blend(b: &Blend) -> Blend {
    let mut a = *b;
    a.src = b.src_alpha;
    a.dst = b.dst_alpha;
    a.op = b.op_alpha;
    a.write_mask = (b.write_mask >> 3) & 1;
    a
}

/// The blend state of a target without alpha held in a format with one (B8G8R8X8, DXGI 88 and
/// 93, and R9G9B9E5): destination alpha is the constant one the title reads
/// back, so its factors become ONE / ZERO.
fn x8_blend(b: &Blend) -> Blend {
    let one = |f: u32| match f {
        7 => 2,
        8 => 1,
        f => f,
    };
    let mut x = *b;
    x.src = one(b.src);
    x.dst = one(b.dst);
    x.src_alpha = one(b.src_alpha);
    x.dst_alpha = one(b.dst_alpha);
    x
}

/// The effective blend state, including formats which cannot blend. Apply this before
/// detecting dual-source mode too: ignored SRC1 factors must not change the PS interface.
fn target_blend(f: &FixedState, slot: usize, format: u32) -> Blend {
    let b = f.targets[if f.independent_blend { slot } else { 0 }];
    if io::dxgi_class(format) != io::Class::Float {
        Blend { enable: false, ..b }
    } else if io::a8_target(format) {
        a8_blend(&b)
    } else if matches!(format, 67 | 88 | 92 | 93) {
        // no alpha in the title's format (67 is held with one, `rgb9e5`)
        x8_blend(&b)
    } else {
        b
    }
}

fn attachment(b: &Blend) -> Result<vk::PipelineColorBlendAttachmentState, String> {
    if b.logic_enable {
        return Err("a blend logic operation".into());
    }
    let mut a = vk::PipelineColorBlendAttachmentState::default().color_write_mask(
        vk::ColorComponentFlags::from_raw(u32::from(b.write_mask & 0xf)),
    );
    if b.enable {
        a = a
            .blend_enable(true)
            .src_color_blend_factor(blend_factor(b.src)?)
            .dst_color_blend_factor(blend_factor(b.dst)?)
            .color_blend_op(blend_op(b.op)?)
            .src_alpha_blend_factor(blend_factor(b.src_alpha)?)
            .dst_alpha_blend_factor(blend_factor(b.dst_alpha)?)
            .alpha_blend_op(blend_op(b.op_alpha)?);
    }
    Ok(a)
}

fn compare(f: u32) -> vk::CompareOp {
    vk::CompareOp::from_raw((f.clamp(1, 8) - 1) as i32)
}

fn stencil_op(f: &StencilFace, read: u8, write: u8) -> vk::StencilOpState {
    let op = |o: u32| vk::StencilOp::from_raw((o.clamp(1, 8) - 1) as i32);
    vk::StencilOpState::default()
        .fail_op(op(f.fail))
        .depth_fail_op(op(f.depth_fail))
        .pass_op(op(f.pass))
        .compare_op(compare(f.func))
        .compare_mask(u32::from(read))
        .write_mask(u32::from(write))
}

/// The Vulkan topology class of `PrimitiveTopologyType`: the list topology of its class.
fn topology(kind: u32) -> Result<vk::PrimitiveTopology, String> {
    match kind {
        1 => Ok(vk::PrimitiveTopology::POINT_LIST),
        2 => Ok(vk::PrimitiveTopology::LINE_LIST),
        3 | 0 => Ok(vk::PrimitiveTopology::TRIANGLE_LIST),
        // The console's rectangle, line loop, quad and quad strip values reach this field in
        // some streams (19 seen): triangle class, the draw decides what its list topology means.
        17..=20 => Ok(vk::PrimitiveTopology::TRIANGLE_LIST),
        _ => Err(format!("topology type {kind} (patches)")),
    }
}

/// The Vulkan topology of a `D3D_PRIMITIVE_TOPOLOGY`, if it has one without a geometry stage.
pub fn dynamic_topology(t: u32) -> Option<vk::PrimitiveTopology> {
    use vk::PrimitiveTopology as T;
    Some(match t {
        1 => T::POINT_LIST,
        2 => T::LINE_LIST,
        3 => T::LINE_STRIP,
        4 => T::TRIANGLE_LIST,
        5 => T::TRIANGLE_STRIP,
        6 => T::TRIANGLE_FAN,
        _ => return None,
    })
}

/// Whether `t` restarts on the index buffer's cut value.
pub fn is_strip(t: vk::PrimitiveTopology) -> bool {
    matches!(
        t,
        vk::PrimitiveTopology::LINE_STRIP
            | vk::PrimitiveTopology::TRIANGLE_STRIP
            | vk::PrimitiveTopology::TRIANGLE_FAN
    )
}

fn parse_stage(bytes: &[u8], what: &str) -> Result<ParsedShader, String> {
    parse(bytes).map_err(|e| format!("the {what} blob: {e}"))
}

/// `NATIV64_SHADER_VALIDATE`: runs the module through `spirv-val` and logs a failure.
fn validate(words: &[u32], what: &str) {
    if std::env::var_os("NATIV64_SHADER_VALIDATE").is_none() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("nativ64-spv-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    // several compiles validate at once: a file of its own each
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let file = dir.join(format!("{what}-{:08x}-{n}.spv", words.len()));
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    if std::fs::write(&file, bytes).is_err() {
        return;
    }
    match std::process::Command::new("spirv-val")
        .arg("--target-env")
        .arg("vulkan1.3")
        .arg(&file)
        .output()
    {
        Ok(o) if !o.status.success() => log_once(format!(
            "spirv-val rejects the {what} module {}: {}",
            file.display(),
            String::from_utf8_lossy(&o.stderr)
                .lines()
                .next()
                .unwrap_or("")
        )),
        Ok(_) => {}
        Err(e) => log_once(format!(
            "NATIV64_SHADER_VALIDATE: cannot run spirv-val: {e}"
        )),
    }
}

/// The vertex input state: bindings, attributes and the slots used.
struct Input {
    bindings: Vec<vk::VertexInputBindingDescription>,
    attributes: Vec<vk::VertexInputAttributeDescription>,
}

fn vertex_input(g: &GraphicsState, io: &StageIo) -> Result<Input, String> {
    let StageIo::Vertex(v) = io else {
        return Err("the vertex stage has no vertex I/O".into());
    };
    // append offsets (D3D12_APPEND_ALIGNED_ELEMENT) follow the previous element of the slot
    let mut next: HashMap<u32, u32> = HashMap::default();
    let mut offsets = Vec::new();
    for e in &g.input_layout {
        let size = format::vertex(e.format).map_or(0, |f| f.1);
        let at = if e.offset == u32::MAX {
            next.get(&e.slot).copied().unwrap_or(0).next_multiple_of(4)
        } else {
            e.offset
        };
        next.insert(e.slot, at + size);
        offsets.push(at);
    }
    let mut input = Input {
        bindings: Vec::new(),
        attributes: Vec::new(),
    };
    for a in &v.attrs {
        let Some((name, index)) = &a.semantic else {
            log_once(format!(
                "vertex input {} has no semantic: left unfed",
                a.location
            ));
            continue;
        };
        let hit = g
            .input_layout
            .iter()
            .position(|e| e.name.to_ascii_uppercase() == *name && e.index == *index);
        let Some(i) = hit else {
            log_once(format!("no input element for {name}{index}: left unfed"));
            continue;
        };
        let e = &g.input_layout[i];
        let rate = match (e.class, e.step_rate) {
            (0, _) => vk::VertexInputRate::VERTEX,
            (1, 0 | 1) => vk::VertexInputRate::INSTANCE,
            (1, n) => return Err(format!("an instance step rate of {n}")),
            (c, _) => return Err(format!("input classification {c}")),
        };
        let Some((vf, _)) = format::vertex(e.format) else {
            return Err(format!("vertex format {} of {name}{index}", e.format));
        };
        match input.bindings.iter().find(|b| b.binding == e.slot) {
            Some(b) if b.input_rate != rate => {
                return Err(format!(
                    "slot {} mixes per-vertex and per-instance data",
                    e.slot
                ))
            }
            Some(_) => {}
            None => input.bindings.push(vk::VertexInputBindingDescription {
                binding: e.slot,
                stride: 0, // dynamic
                input_rate: rate,
            }),
        }
        input.attributes.push(vk::VertexInputAttributeDescription {
            location: a.location,
            binding: e.slot,
            format: vf,
            offset: offsets[i],
        });
    }
    Ok(input)
}

fn color_formats(g: &GraphicsState) -> Result<Vec<(u32, vk::Format)>, String> {
    g.target_formats
        .iter()
        .map(|&f| {
            if f == 0 {
                Ok((0, vk::Format::UNDEFINED))
            } else {
                format::lookup(f, FLAG_RENDER_TARGET)
                    .map(|i| (f, i.format))
                    .ok_or_else(|| format!("render target format {f}"))
            }
        })
        .collect()
}

/// The Vulkan constant depth bias factor of the D3D12 `bias` on a `depth_format` target. The
/// console's D16S8 (118) is held in D32 float: its unit is 1/65535, the float image's is
/// 2^-24 for depths in [0.5, 1) (closer to 0 the float unit, and so the bias, shrinks).
fn constant_bias(depth_format: u32, bias: i32) -> f32 {
    let scale = if depth_format == 118 {
        (1 << 24) as f32 / 65535.0
    } else {
        1.0
    };
    bias as f32 * scale
}

fn build(
    gpu: &Gpu,
    layouts_of: &LayoutsOf<'_>,
    pd: &PipelineData,
    rect: bool,
    formats: &[u32],
    injected: Option<&Injected>,
) -> Result<Built, String> {
    let Some(g) = pd.graphics.as_ref() else {
        return build_compute(gpu, layouts_of, pd, injected);
    };
    let varied;
    let g = if formats.is_empty() {
        g
    } else {
        let mut v = g.clone();
        for (t, &f) in v.target_formats.iter_mut().zip(formats) {
            if f != 0 {
                *t = f;
            }
        }
        varied = v;
        &varied
    };
    let mesh = stage(pd, "mesh").is_some();
    let producer = if mesh { "mesh" } else { "vertex" };
    let support = if mesh {
        Some(
            &gpu.mesh
                .as_ref()
                .ok_or("VK_EXT_mesh_shader meshShader is unavailable")?
                .1,
        )
    } else {
        None
    };
    if mesh && rect {
        return Err("a mesh pipeline cannot use rectangle expansion".into());
    }
    if let Some(s) = pd
        .stages
        .iter()
        .find(|s| s.name != producer && s.name != "pixel" && !(mesh && s.name == "amplification"))
    {
        return Err(format!("a {} stage (chunk 10c)", s.name));
    }
    let vs_bytes = stage(pd, producer).ok_or("no vertex or mesh stage")?;
    let fixed = fixed_state(g)?;
    check_fixed(&fixed, g, gpu.caps.conservative)?;
    let dual_source = dual_source(&fixed, &g.target_formats, gpu.caps.dual_src_blend)?;
    let vs = parse_stage(vs_bytes, producer)?;
    let vio = io::stage_io(&vs, &[], None).ok_or("the producer stage has no I/O")?;
    match (&vio, support) {
        (StageIo::Mesh(m), Some(s)) => s.check_io(m)?,
        (StageIo::Vertex(_), None) => (),
        _ => return Err("the producer blob does not match its pipeline stage".into()),
    }
    let mut task = match stage(pd, "amplification") {
        Some(bytes) => {
            if !support.is_some_and(|s| s.task) {
                return Err("VK_EXT_mesh_shader taskShader is unavailable".into());
            }
            let shader = parse_stage(bytes, "amplification")?;
            if shader.kind != crate::shader::container::ProgramKind::Amplification {
                return Err(
                    "the amplification blob does not contain an amplification stage".into(),
                );
            }
            // The current translator has no amplification record/I/O. Keep its refusal
            // explicit; never substitute a compute shader for a TaskEXT entry point.
            let translated =
                io::translate_stage_on(&shader, &[], None, gpu.subgroups.size, gpu.host())
                    .map_err(|e| format!("amplification translation: {e}"))?;
            Some((shader, translated))
        }
        None => None,
    };
    let ps = stage(pd, "pixel")
        .map(|b| parse_stage(b, "pixel"))
        .transpose()?;
    if rect && !gpu.caps.geometry {
        return Err("a rectangle list needs geometryShader, which this device lacks".into());
    }
    let (mut tv, mut tp) = match &ps {
        Some(ps) => {
            io::link(&vs, ps)
                .check_locations(support.map_or(gpu.caps.varying_locations, |s| {
                    s.varying_locations.min(gpu.caps.varying_locations)
                }))
                .map_err(|e| e.to_string())?;
            let (a, b) = io::translate_pair_on(
                &vs,
                ps,
                &g.target_formats,
                gpu.subgroups.size,
                gpu.host(),
                dual_source,
            )
            .map_err(|e| e.to_string())?;
            (a, Some(b))
        }
        None => (
            io::translate_stage_on(&vs, &[], None, gpu.subgroups.size, gpu.host())
                .map_err(|e| e.to_string())?,
            None,
        ),
    };
    if let Some(s) = support {
        let link = ps.as_ref().map(|p| io::link(&vs, p));
        let Some(StageIo::Mesh(m)) = io::stage_io(&vs, &g.target_formats, link.as_ref()) else {
            return Err("the linked mesh stage has no mesh I/O".into());
        };
        s.check_outputs(&m)?;
    }
    for t in std::iter::once(&tv)
        .chain(tp.iter())
        .chain(task.iter().map(|(_, t)| t))
    {
        // OpCapability instructions begin the module and each occupies two words.
        let float16 = t.words[5..]
            .as_chunks::<2>()
            .0
            .iter()
            .take_while(|i| i[0] == (2 << 16) | spirv::Op::Capability as u32)
            .any(|i| i[1] == spirv::Capability::Float16 as u32);
        if float16 && !gpu.caps.float16 {
            return Err("fp16 interpolation needs shaderFloat16 and shaderRoundingModeRTEFloat16, which this device lacks".into());
        }
        if t.memory_addresses {
            return Err("a stage that reads memory through an address it loaded".into());
        }
    }
    gpu.subgroups.adapt(
        &mut tv.words,
        if mesh {
            vk::ShaderStageFlags::MESH_EXT
        } else {
            vk::ShaderStageFlags::VERTEX
        },
    )?;
    if let Some((_, t)) = &mut task {
        gpu.subgroups
            .adapt(&mut t.words, vk::ShaderStageFlags::TASK_EXT)?;
        if !t.samplers.is_empty() && t.samplers != tv.samplers {
            return Err("amplification static samplers need a shared stage layout".into());
        }
    }
    if let Some(t) = &mut tp {
        gpu.subgroups
            .adapt(&mut t.words, vk::ShaderStageFlags::FRAGMENT)?;
    }
    // the pair's static samplers: both stages carry the whole list
    let layouts = layouts_of(&tv.samplers)?;
    let input = if mesh {
        Input {
            bindings: Vec::new(),
            attributes: Vec::new(),
        }
    } else {
        vertex_input(g, &vio)?
    };
    let color = color_formats(g)?;
    let depth = match g.depth_format {
        0 => None,
        f => Some((
            f,
            format::lookup(f, FLAG_DEPTH_STENCIL).ok_or_else(|| format!("depth format {f}"))?,
        )),
    };
    let topo = topology(g.topology_type)?;
    if rect && topo != vk::PrimitiveTopology::TRIANGLE_LIST {
        return Err(format!(
            "a rectangle list on topology type {}",
            g.topology_type
        ));
    }
    let gs = if rect {
        let iface = io::rect_interface(&vs, ps.as_ref(), &g.target_formats)
            .ok_or("unsupported rectangle-list interface (half-precision inputs need typed geometry outputs)")?;
        Some(rectangle_gs(&iface))
    } else {
        None
    };
    let blends: Vec<_> = g
        .target_formats
        .iter()
        .enumerate()
        .map(|(i, &format)| attachment(&target_blend(&fixed, i, format)))
        .collect::<Result<_, _>>()?;
    let mut rows = vs.record().map(|r| r.layout.clone()).unwrap_or_default();
    for r in ps
        .as_ref()
        .and_then(|p| p.record())
        .map_or(&[][..], |r| &r.layout[..])
    {
        if !rows.contains(r) {
            rows.push(*r);
        }
    }
    if let Some((s, _)) = &task {
        for r in s.record().map_or(&[][..], |r| &r.layout[..]) {
            if !rows.contains(r) {
                rows.push(*r);
            }
        }
    }
    let d = &gpu.device;
    validate(&tv.words, producer);
    if let Some((_, t)) = &task {
        validate(&t.words, "amplification");
    }
    if let Some(t) = &tp {
        validate(&t.words, "pixel");
    }
    if let Some(w) = &gs {
        validate(w, "rectangle");
    }
    {
        let mut modules: Vec<(&str, &[u32])> = vec![(producer, &tv.words)];
        if let Some(t) = &tp {
            modules.push(("pixel", &t.words));
        }
        if let Some(w) = &gs {
            modules.push(("rectangle", w));
        }
        if let Some((_, t)) = &task {
            modules.push(("amplification", &t.words));
        }
        fits_the_driver(&modules)?;
        trace::driver(pd, &modules);
    }
    // SAFETY: every object made here is destroyed before returning (modules) or owned by the
    // returned `Built`.
    unsafe {
        let module = |w: &[u32]| {
            d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(w), None)
                .map_err(|e| format!("vkCreateShaderModule: {e}"))
        };
        let vm = module(&tv.words)?;
        let pm = match tp.as_ref().map(|t| module(&t.words)).transpose() {
            Ok(m) => m,
            Err(e) => {
                d.destroy_shader_module(vm, None);
                return Err(e);
            }
        };
        let gm = match gs.as_ref().map(|w| module(w)).transpose() {
            Ok(m) => m,
            Err(e) => {
                d.destroy_shader_module(vm, None);
                if let Some(pm) = pm {
                    d.destroy_shader_module(pm, None);
                }
                return Err(e);
            }
        };
        let tm = match task.as_ref().map(|(_, t)| module(&t.words)).transpose() {
            Ok(m) => m,
            Err(e) => {
                for m in [Some(vm), pm, gm].into_iter().flatten() {
                    d.destroy_shader_module(m, None);
                }
                return Err(e);
            }
        };
        let entry = c"main";
        let mut stages = vec![vk::PipelineShaderStageCreateInfo::default()
            .stage(if mesh {
                vk::ShaderStageFlags::MESH_EXT
            } else {
                vk::ShaderStageFlags::VERTEX
            })
            .module(vm)
            .name(entry)];
        if let Some(pm) = pm {
            stages.push(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .module(pm)
                    .name(entry),
            );
        }
        if let Some(gm) = gm {
            stages.insert(
                1,
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::GEOMETRY)
                    .module(gm)
                    .name(entry),
            );
        }
        if let Some(tm) = tm {
            stages.insert(
                0,
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::TASK_EXT)
                    .module(tm)
                    .name(entry),
            );
        }
        let vi = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&input.bindings)
            .vertex_attribute_descriptions(&input.attributes);
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(topo);
        let vp = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let bias = fixed.depth_bias != 0 || fixed.slope_bias != 0.0;
        let rs = vk::PipelineRasterizationStateCreateInfo::default()
            .depth_clamp_enable(!fixed.depth_clip)
            .polygon_mode(if fixed.fill == 2 {
                vk::PolygonMode::LINE
            } else {
                vk::PolygonMode::FILL
            })
            .cull_mode(match fixed.cull {
                1 => vk::CullModeFlags::NONE,
                2 => vk::CullModeFlags::FRONT,
                _ => vk::CullModeFlags::BACK,
            })
            .front_face(if fixed.front_ccw {
                vk::FrontFace::COUNTER_CLOCKWISE
            } else {
                vk::FrontFace::CLOCKWISE
            })
            .depth_bias_enable(bias)
            .depth_bias_constant_factor(constant_bias(g.depth_format, fixed.depth_bias))
            .depth_bias_slope_factor(fixed.slope_bias)
            .line_width(1.0);
        // D3D12 conservative rasterization (tier 1: a pixel any part of which the primitive
        // covers) is overestimation by the device's own uncertainty, no extra size
        let mut conservative = vk::PipelineRasterizationConservativeStateCreateInfoEXT::default()
            .conservative_rasterization_mode(vk::ConservativeRasterizationModeEXT::OVERESTIMATE);
        let rs = if fixed.conservative {
            rs.push_next(&mut conservative)
        } else {
            rs
        };
        let mask = [fixed.sample_mask];
        let ms = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1)
            .sample_mask(&mask)
            .alpha_to_coverage_enable(fixed.alpha_to_coverage);
        let ds_state = &fixed.depth;
        let has_stencil =
            depth.is_some_and(|(_, i)| i.aspect.contains(vk::ImageAspectFlags::STENCIL));
        let ds = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(depth.is_some() && ds_state.depth_enable)
            .depth_write_enable(depth.is_some() && ds_state.depth_write)
            .depth_compare_op(compare(ds_state.depth_func))
            .stencil_test_enable(has_stencil && ds_state.stencil_enable)
            .front(stencil_op(
                &ds_state.front,
                ds_state.read_mask,
                ds_state.write_mask,
            ))
            .back(stencil_op(
                &ds_state.back,
                ds_state.read_mask,
                ds_state.write_mask,
            ));
        let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blends);
        let mut dynamic = vec![
            vk::DynamicState::VIEWPORT,
            vk::DynamicState::SCISSOR,
            vk::DynamicState::BLEND_CONSTANTS,
            vk::DynamicState::STENCIL_REFERENCE,
        ];
        if !mesh {
            dynamic.extend([
                vk::DynamicState::PRIMITIVE_TOPOLOGY,
                vk::DynamicState::PRIMITIVE_RESTART_ENABLE,
            ]);
        }
        // Strides are bound with the vertex buffers: without a binding there is nothing to bind
        // them to (VUID-vkCmdDraw-pStrides-04913).
        if !input.bindings.is_empty() {
            dynamic.push(vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE);
        }
        let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic);
        let formats: Vec<vk::Format> = color.iter().map(|c| c.1).collect();
        let mut rendering =
            vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);
        if let Some((_, i)) = depth {
            rendering = rendering.depth_attachment_format(i.format);
            if has_stencil {
                rendering = rendering.stencil_attachment_format(i.format);
            }
        }
        let mut info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .viewport_state(&vp)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .depth_stencil_state(&ds)
            .color_blend_state(&cb)
            .dynamic_state(&dy)
            .layout(layouts.layout)
            .push_next(&mut rendering);
        if !mesh {
            info = info.vertex_input_state(&vi).input_assembly_state(&ia);
        }
        let made = d.create_graphics_pipelines(gpu.pipeline_cache(), &[info], None);
        d.destroy_shader_module(vm, None);
        for m in [pm, gm, tm].into_iter().flatten() {
            d.destroy_shader_module(m, None);
        }
        let pipeline = match made {
            Ok(p) => p[0],
            Err((_, e)) => return Err(format!("vkCreateGraphicsPipelines: {e}")),
        };
        gpu.pipeline_added();
        Ok(Built {
            pipeline,
            mesh,
            task: task.is_some(),
            layouts,
            rows,
            color,
            depth,
            vertex_slots: input.bindings.iter().map(|b| b.binding).collect(),
            strip_cut: fixed.strip_cut != 0,
            topology: topo,
            topology_type: g.topology_type,
        })
    }
}

/// A translated module and the layout rows of its program.
type Injected = (Vec<u32>, Vec<RootLayout>);

#[cfg(test)]
thread_local! {
    /// Modules (and layout rows) that stand for the translation of the compute pipelines of
    /// these serials, so that dispatches are tested whatever the translator covers.
    pub(super) static COMPUTE_MODULES: std::cell::RefCell<HashMap<u64, Injected>> =
        Default::default();
}

#[cfg(test)]
fn injected(serial: u64) -> Option<(Vec<u32>, Vec<RootLayout>)> {
    COMPUTE_MODULES.with(|m| m.borrow().get(&serial).cloned())
}

#[cfg(not(test))]
fn injected(_serial: u64) -> Option<(Vec<u32>, Vec<RootLayout>)> {
    None
}

/// A compute pipeline (chunk 10c): the CS translated alone (`io::translate_stage`), the pipeline
/// layout of its static samplers, the push constant being the root block's address.
fn build_compute(
    gpu: &Gpu,
    layouts_of: &LayoutsOf<'_>,
    pd: &PipelineData,
    injected: Option<&Injected>,
) -> Result<Built, String> {
    if let Some(s) = pd.stages.iter().find(|s| s.name != "compute") {
        return Err(format!("a stage {} in a compute pipeline", s.name));
    }
    let (mut words, static_samplers, rows) = match injected {
        Some((words, rows)) => (words.clone(), Vec::new(), rows.clone()),
        None => {
            let bytes = stage(pd, "compute").ok_or("no compute stage")?;
            let cs = parse_stage(bytes, "compute")?;
            let t = io::translate_stage_on(&cs, &[], None, gpu.subgroups.size, gpu.host())
                .map_err(|e| e.to_string())?;
            if t.memory_addresses {
                return Err("a stage that reads memory through an address it loaded".into());
            }
            let rows = cs.record().map(|r| r.layout.clone()).unwrap_or_default();
            (t.words, t.samplers, rows)
        }
    };
    gpu.subgroups
        .adapt(&mut words, vk::ShaderStageFlags::COMPUTE)?;
    let layouts = layouts_of(&static_samplers)?;
    validate(&words, "compute");
    fits_the_driver(&[("compute", &words)])?;
    trace::driver(pd, &[("compute", &words)]);
    let d = &gpu.device;
    // SAFETY: the module is destroyed before returning; the pipeline is owned by the `Built`.
    unsafe {
        let module = d
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
            .map_err(|e| format!("vkCreateShaderModule: {e}"))?;
        let info = vk::ComputePipelineCreateInfo::default()
            .stage(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(module)
                    .name(c"main"),
            )
            .layout(layouts.layout);
        let made = d.create_compute_pipelines(gpu.pipeline_cache(), &[info], None);
        d.destroy_shader_module(module, None);
        let pipeline = match made {
            Ok(p) => p[0],
            Err((_, e)) => return Err(format!("vkCreateComputePipelines: {e}")),
        };
        gpu.pipeline_added();
        Ok(Built {
            pipeline,
            mesh: false,
            task: false,
            layouts,
            rows,
            color: Vec::new(),
            depth: None,
            vertex_slots: Vec::new(),
            strip_cut: false,
            topology_type: 0,
            topology: vk::PrimitiveTopology::POINT_LIST,
        })
    }
}

/// The state the backend refuses rather than approximates.
fn check_fixed(f: &FixedState, g: &GraphicsState, conservative: bool) -> Result<(), String> {
    if f.conservative && !conservative {
        return Err("conservative rasterization without VK_EXT_conservative_rasterization".into());
    }
    if g.sample_count > 1 {
        return Err(format!("{} samples per pixel", g.sample_count));
    }
    Ok(())
}

/// The DXGI format of the other member of an sRGB / UNORM pair of 8-bit formats.
pub fn srgb_twin(dxgi: u32) -> Option<u32> {
    match dxgi {
        28 => Some(29),
        29 => Some(28),
        87 => Some(91),
        91 => Some(87),
        88 => Some(93),
        93 => Some(88),
        _ => None,
    }
}

#[cfg(test)]
mod a8_tests {
    use super::*;

    #[test]
    fn integer_targets_ignore_blending_and_src1_factors_per_slot() {
        let mut f = FixedState::default();
        f.targets[0] = Blend {
            enable: true,
            src: 16,
            write_mask: 5,
            ..Blend::default()
        };
        for format in [3, 42] {
            let a = attachment(&target_blend(&f, 0, format)).unwrap();
            assert_eq!(a.blend_enable, vk::FALSE);
            assert_eq!(a.color_write_mask.as_raw(), 5);
            assert_eq!(dual_source(&f, &[format], false), Ok(false));
            // A shared blend state still applies to the float target in a mixed MRT set.
            assert_eq!(
                attachment(&target_blend(&f, 1, 28)).unwrap().blend_enable,
                vk::TRUE
            );
            assert!(dual_source(&f, &[format, 28], true).is_err());
        }
        f.targets[0].logic_enable = true;
        assert!(attachment(&target_blend(&f, 0, 42)).is_err());
    }

    #[test]
    fn dual_source_factors_follow_d3d12_order() {
        for (f, expected) in [
            (16, vk::BlendFactor::SRC1_COLOR),
            (17, vk::BlendFactor::ONE_MINUS_SRC1_COLOR),
            (18, vk::BlendFactor::SRC1_ALPHA),
            (19, vk::BlendFactor::ONE_MINUS_SRC1_ALPHA),
        ] {
            assert_eq!(blend_factor(f).unwrap(), expected);
            for slot in 0..4 {
                let mut b = Blend {
                    enable: true,
                    ..Blend::default()
                };
                match slot {
                    0 => b.src = f,
                    1 => b.dst = f,
                    2 => b.src_alpha = f,
                    _ => b.dst_alpha = f,
                }
                let a = attachment(&b).unwrap();
                assert_eq!(
                    [
                        a.src_color_blend_factor,
                        a.dst_color_blend_factor,
                        a.src_alpha_blend_factor,
                        a.dst_alpha_blend_factor
                    ][slot],
                    expected
                );
                let mut fixed = FixedState::default();
                fixed.targets[0] = b;
                assert_eq!(dual_source(&fixed, &[28], true), Ok(true));
                assert!(dual_source(&fixed, &[28], false)
                    .unwrap_err()
                    .contains("dualSrcBlend"));
                assert!(dual_source(&fixed, &[28, 28], true)
                    .unwrap_err()
                    .contains("single color target"));
                fixed.targets[0].enable = false;
                assert_eq!(dual_source(&fixed, &[28], false), Ok(false));
            }
        }
        assert!(blend_factor(12).is_err());
        assert!(blend_factor(22).is_err());
    }

    #[test]
    fn dual_source_uses_only_effective_blend_targets() {
        let mut f = FixedState::default();
        f.targets[1] = Blend {
            enable: true,
            src: 16,
            ..Blend::default()
        };
        assert_eq!(dual_source(&f, &[28, 28], false), Ok(false));
        f.independent_blend = true;
        assert_eq!(dual_source(&f, &[28], false), Ok(false));
        assert_eq!(dual_source(&f, &[], false), Ok(false));
        assert!(dual_source(&f, &[28, 28], true).is_err());
    }

    #[test]
    fn a8_blend_uses_the_alpha_state_for_the_one_channel() {
        let b = Blend {
            enable: true,
            src: 5,
            dst: 6,
            op: 3,
            src_alpha: 2,
            dst_alpha: 7,
            op_alpha: 1,
            write_mask: 0x8,
            ..Blend::default()
        };
        let a = a8_blend(&b);
        assert_eq!((a.src, a.dst, a.op, a.write_mask), (2, 7, 1, 1));
        assert_eq!(
            a8_blend(&Blend {
                write_mask: 0x7,
                ..b
            })
            .write_mask,
            0
        );
        assert!(io::a8_target(65) && !io::a8_target(28));
    }

    #[test]
    fn x8_blend_reads_destination_alpha_as_one() {
        let b = Blend {
            enable: true,
            src: 7,
            dst: 8,
            src_alpha: 8,
            dst_alpha: 7,
            ..Blend::default()
        };
        let x = x8_blend(&b);
        assert_eq!((x.src, x.dst, x.src_alpha, x.dst_alpha), (2, 1, 1, 2));
        let f = FixedState {
            targets: [b; 8],
            ..FixedState::default()
        };
        let e = target_blend(&f, 0, 67);
        assert_eq!((e.src, e.dst), (2, 1));
        assert_eq!(srgb_twin(88), Some(93));
        assert_eq!(srgb_twin(93), Some(88));
    }
}

#[cfg(test)]
mod size_tests {
    use super::*;

    #[test]
    fn combined_modules_must_fit_the_pipeline_cap() {
        let half = vec![0u32; MAX_MODULE_WORDS / 2];
        let extra = [0u32];
        assert_eq!(
            fits_the_driver(&[("vertex", &half), ("pixel", &half)]),
            Ok(())
        );
        let e = fits_the_driver(&[("vertex", &half), ("pixel", &half), ("geometry", &extra)])
            .unwrap_err();
        assert!(e.starts_with("the pipeline modules total"));
    }

    #[test]
    fn a_module_above_the_cap_is_refused_by_name() {
        let small = vec![0u32; 1000];
        let big = vec![0u32; 2 * MAX_MODULE_WORDS];
        assert_eq!(fits_the_driver(&[("compute", &small)]), Ok(()));
        let at_cap = vec![0u32; MAX_MODULE_WORDS];
        assert_eq!(fits_the_driver(&[("vertex", &at_cap)]), Ok(()));
        let over = vec![0u32; MAX_MODULE_WORDS + 1];
        assert!(fits_the_driver(&[("compute", &over)]).is_err());
        let e = fits_the_driver(&[("vertex", &small), ("pixel", &big)]).unwrap_err();
        assert_eq!(
            e,
            "the pixel module is 16.0 MiB of SPIR-V, above the 8 MiB the driver is given"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::constant_bias;

    #[test]
    fn the_console_depth_bias_counts_in_16_bit_steps() {
        assert_eq!(constant_bias(40, 100), 100.0);
        let step = constant_bias(118, 1) * 2f32.powi(-24);
        assert!((step - 1.0 / 65535.0).abs() < 1e-9);
    }
}
