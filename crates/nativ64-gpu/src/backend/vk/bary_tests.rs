//! Synthetic triangle draws through the production translator and Vulkan backend.
use super::draw::tests::{clear, draw, floats, pipeline, pixel, state, title_memory, TRIANGLE};
use super::replay::tests::{rtv, texture};
use super::tests::{gpu_changes_lock, gpu_or_skip};
use super::VkBackend;
use crate::d3d12::command::{Command, RootView};
use crate::shader::spirv::tests::stage::{
    self,
    bary::{self, DrawPath},
};
use std::io::Write;

fn render(path: DrawPath) -> bool {
    let _changes = gpu_changes_lock();
    let Some(g) = gpu_or_skip() else { return false };
    if !matches!(path, DrawPath::Offset) && !g.caps.fragment_barycentric {
        eprintln!("SKIPPED barycentric {path:?}: fragmentShaderBarycentric unavailable");
        return false;
    }
    if matches!(path, DrawPath::Sample) && !g.caps.sample_rate_shading {
        eprintln!("SKIPPED barycentric {path:?}: sampleRateShading unavailable");
        return false;
    }
    let mut b = VkBackend::new(&g);
    let (width, height) = (32, 16);
    let target = texture(width, height, 28, 1);
    let handle = rtv(target);
    let verts = title_memory(&floats(&TRIANGLE));
    let pipe = pipeline(
        stage::draw_vs_pulling_with_outputs(),
        bary::draw_ps(path),
        None,
    );
    let mut list = clear(handle, [0.0; 4]);
    list.extend(state(pipe, handle));
    list.extend([
        Command::RootView {
            compute: false,
            slot: 0,
            view: RootView::Srv,
            address: verts,
        },
        draw(3),
    ]);
    b.execute(&[list]);
    assert_eq!(
        (b.stats.draws, b.stats.drawn),
        (1, 1),
        "{path:?}: {:?}",
        b.stats
    );
    assert_eq!(b.stats.draw_skips.total(), 0);
    let image = b.read_back(target).unwrap();
    // VS attributes are (0,0), (2,0), (0,2), with clip w=1. The flipped
    // viewport gives i=(x+.5)/(2W), j=(1-(y+.5)/H)/2. Single-sample interior
    // pixels evaluate centroid/sample at the center as well.
    for y in [2, 5, 9, 13] {
        for x in [1, 4, 8, 12] {
            let center = [
                (x as f32 + 0.5) / width as f32,
                1.0 - (y as f32 + 0.5) / height as f32,
            ];
            let expected = if matches!(path, DrawPath::Offset) {
                [
                    center[0] + 0.25 / width as f32,
                    center[1] + 0.5 / height as f32,
                ]
            } else {
                // Manual coordinates are i+.25 and j*.5.
                [center[0] + 0.5, center[1] * 0.5]
            };
            let got = pixel(&image, x, y);
            for ch in 0..2 {
                assert!(
                    (f32::from(got[ch]) / 255.0 - expected[ch]).abs() <= 2.0 / 255.0,
                    "{path:?} ({x},{y}) channel {ch}: {got:?}, expected {expected:?}"
                );
            }
            assert_eq!(&got[2..], &[255, 255], "{path:?} ({x},{y})");
        }
    }
    eprintln!(
        "barycentric {path:?}: triangle readback matched on {}",
        g.name()
    );
    true
}

#[test]
fn bary_device_paths_match_analytic_varyings() {
    let mut passed = 0;
    let mut skipped = 0;
    for path in [
        DrawPath::Offset,
        DrawPath::Manual,
        DrawPath::Centroid,
        DrawPath::Sample,
    ] {
        if render(path) {
            passed += 1;
        } else {
            skipped += 1;
        }
    }
    // Write directly so libtest's success-output capture cannot hide missing coverage.
    writeln!(
        std::io::stderr().lock(),
        "barycentric device cases: {passed} passed, {skipped} skipped"
    )
    .unwrap();
}
