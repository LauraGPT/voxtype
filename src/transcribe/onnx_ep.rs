//! Shared helper that registers ONNX Runtime execution providers for any
//! ONNX-backed engine in voxtype.
//!
//! [`register_gpu_eps`] offers all compiled GPU EPs. Engines whose graphs
//! are incompatible with MIGraphX use [`register_nvidia_eps`] instead.
//! Three marker features in `Cargo.toml` control availability:
//!
//! - `onnx-cuda-enabled`     — CUDA EP (NVIDIA)
//! - `onnx-migraphx-enabled` — MIGraphX EP (AMD)
//! - `onnx-tensorrt-enabled` — TensorRT EP (NVIDIA, optimized)
//!
//! Enabling any per-engine feature like `sensevoice-cuda` or
//! `moonshine-tensorrt` transitively enables the matching marker, so this
//! helper sees the right EPs without each engine duplicating the cfg
//! plumbing.
//!
//! Order matters: ort tries EPs in sequence and falls through to the
//! next on registration failure. Specialized EPs (TensorRT) come before
//! their generic siblings (CUDA). The CPU EP is always implicit at the
//! bottom of the chain — even if every GPU EP fails to register at
//! runtime (no GPU, missing driver, missing companion .so files), ort
//! still runs the model on CPU.

#[cfg(feature = "onnx-common")]
use ort::execution_providers::ExecutionProviderDispatch;
#[cfg(feature = "onnx-common")]
use ort::session::builder::{BuilderResult, SessionBuilder};

/// Register GPU EPs onto a session builder.
///
/// `engine_label` and `session_label` are used only for logging
/// (`"Cohere encoder: registering execution providers [...]"`). Returns
/// the modified builder; if no EPs are compiled in or registration
/// fails, falls through unchanged and ort uses the CPU EP.
#[cfg(feature = "onnx-common")]
#[allow(clippy::result_large_err)] // ort owns the public BuilderResult error shape.
pub fn register_gpu_eps(
    builder: SessionBuilder,
    engine_label: &str,
    session_label: &str,
) -> BuilderResult {
    register_eps(builder, engine_label, session_label, true)
}

/// Register only NVIDIA providers. These graphs must stay on CPU on AMD
/// even when another engine enables the shared MIGraphX marker.
#[cfg(feature = "onnx-common")]
#[allow(clippy::result_large_err)]
pub fn register_nvidia_eps(
    builder: SessionBuilder,
    engine_label: &str,
    session_label: &str,
) -> BuilderResult {
    register_eps(builder, engine_label, session_label, false)
}

#[cfg(feature = "onnx-common")]
#[allow(clippy::result_large_err)]
fn register_eps(
    builder: SessionBuilder,
    engine_label: &str,
    session_label: &str,
    allow_migraphx: bool,
) -> BuilderResult {
    // Do not probe or warn about cuDNN on CPU or AMD-only builds.
    let cudnn = cfg!(any(
        feature = "onnx-tensorrt-enabled",
        feature = "onnx-cuda-enabled"
    )) && crate::setup::parakeet::cudnn_present_or_warn();
    let providers = compiled_providers(allow_migraphx, cudnn);
    if providers.is_empty() {
        return Ok(builder);
    }
    let names: Vec<&'static str> = providers.iter().map(|(n, _)| *n).collect();
    tracing::info!("{engine_label} {session_label}: registering execution providers {names:?}");
    let dispatches: Vec<_> = providers.into_iter().map(|(_, ep)| ep).collect();
    builder.with_execution_providers(dispatches)
}

#[cfg(feature = "onnx-common")]
fn compiled_providers(
    allow_migraphx: bool,
    cudnn: bool,
) -> Vec<(&'static str, ExecutionProviderDispatch)> {
    let mut providers: Vec<(&'static str, ExecutionProviderDispatch)> = Vec::new();

    if cfg!(feature = "onnx-tensorrt-enabled") && cudnn {
        use ort::execution_providers::TensorRTExecutionProvider;
        providers.push(("TensorRT", TensorRTExecutionProvider::default().build()));
    }
    if cfg!(feature = "onnx-cuda-enabled") && cudnn {
        use ort::execution_providers::CUDAExecutionProvider;
        providers.push(("CUDA", CUDAExecutionProvider::default().build()));
    }
    if cfg!(feature = "onnx-migraphx-enabled") && allow_migraphx {
        use ort::execution_providers::MIGraphXExecutionProvider;
        providers.push(("MIGraphX", MIGraphXExecutionProvider::default().build()));
    }

    providers
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvidia_sessions_keep_cpu_fallback_without_cudnn() {
        assert!(compiled_providers(false, false).is_empty());
    }

    #[test]
    fn nvidia_sessions_prefer_tensorrt_then_cuda_and_never_try_migraphx() {
        let names: Vec<_> = compiled_providers(false, true)
            .into_iter()
            .map(|(name, _)| name)
            .collect();
        let expected: &[&str] = match (
            cfg!(feature = "onnx-tensorrt-enabled"),
            cfg!(feature = "onnx-cuda-enabled"),
        ) {
            (true, true) => &["TensorRT", "CUDA"],
            (true, false) => &["TensorRT"],
            (false, true) => &["CUDA"],
            (false, false) => &[],
        };
        assert_eq!(names, expected);
    }
}
