//! Which files of a wheel (ONNX Runtime's, NVIDIA's, the plugins') are shared libraries wessh
//! loads, and the name each is installed under. Everything else — headers, static libraries,
//! Python code — is skipped, and the libraries land flat in one directory.

use anyhow::Result;
use std::path::{Path, PathBuf};

/// Directory names under which archives keep their shared libraries (the plugin wheels use
/// their own package directory instead of `lib/`).
const LIBRARY_DIRS: [&str; 4] = ["lib", "bin", "onnxruntime_ep_nv_tensorrt_rtx", "onnxruntime_ep_webgpu"];

/// Libraries the archives carry that nothing wessh runs loads: TensorRT for RTX's plugin layers
/// (its provider doesn't link them, and TensorRT for RTX runs no plugin layers), cuDNN's RNN and
/// attention kernels (checked: every model runs on CUDA without them) and the BLAS shim.
const UNUSED_LIBRARIES: [&str; 3] = ["tensorrt_plugins", "cudnn_adv", "nvblas"];

/// If `member` (a `/`-separated archive path) is a shared library inside one of
/// [`LIBRARY_DIRS`] that wessh uses, the file name to install it under.
#[must_use]
pub fn library_file_name(member: &str) -> Option<&str> {
    let mut parts = member.trim_end_matches('/').split('/');
    let name = parts.next_back()?;
    let in_library_dir = parts.any(|dir| LIBRARY_DIRS.contains(&dir));
    let used = !UNUSED_LIBRARIES.iter().any(|unused| name.contains(unused));
    (in_library_dir && used && is_shared_library(name)).then_some(name)
}

/// Where ONNX Runtime's wheels keep its libraries, beside the Python bindings wessh doesn't load.
const ORT_WHEEL_DIR: &str = "onnxruntime/capi/";
const ORT_PYTHON_BINDINGS: &str = "onnxruntime_pybind11_state";

/// If `member` of an ONNX Runtime wheel is one of its libraries, the file name to install it under.
#[must_use]
pub fn ort_library_file_name(member: &str) -> Option<String> {
    let name = member.strip_prefix(ORT_WHEEL_DIR)?;
    let library = !name.contains('/') && !name.starts_with(ORT_PYTHON_BINDINGS) && is_shared_library(name);
    library.then(|| name.to_owned())
}

/// `libonnxruntime.so.1.32.0` or `libonnxruntime.1.32.0.dylib`: the core library under its version.
fn is_versioned_runtime(name: &str) -> bool {
    name.starts_with("libonnxruntime.so.")
        || (name.starts_with("libonnxruntime.") && has_extension(name, "dylib") && name != "libonnxruntime.dylib")
}

/// Give the versioned core library among `installed` the name wessh loads it by (`libonnxruntime.so`
/// → `libonnxruntime.so.1.32.0`), a symlink as in ONNX Runtime's own archives, so the version stays
/// visible. Windows' `onnxruntime.dll` has no version in its name and needs nothing.
pub fn link_runtime_library(installed: &[PathBuf], link_name: &str) -> Result<()> {
    let Some(library) = installed.iter().find(|path| path.file_name().is_some_and(|name| is_versioned_runtime(&name.to_string_lossy())))
    else {
        return Ok(());
    };
    let link = library.with_file_name(link_name);
    match std::fs::remove_file(&link) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e.into()),
        _ => {}
    }
    symlink(library.file_name().unwrap_or_default(), &link)
}

#[cfg(unix)]
fn symlink(target: &std::ffi::OsStr, link: &Path) -> Result<()> {
    std::os::unix::fs::symlink(target, link)?;
    Ok(())
}

#[cfg(not(unix))]
fn symlink(target: &std::ffi::OsStr, link: &Path) -> Result<()> {
    std::fs::copy(link.with_file_name(target), link)?;
    Ok(())
}

/// `libfoo.so`, `libfoo.so.1.2`, `foo.dll`, `libfoo.1.dylib`.
#[must_use]
pub fn is_shared_library(name: &str) -> bool {
    let versioned_so = name
        .split_once(".so.")
        .is_some_and(|(_, version)| version.split('.').all(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit())));
    versioned_so || ["so", "dll", "dylib"].into_iter().any(|extension| has_extension(name, extension))
}

fn has_extension(name: &str, extension: &str) -> bool {
    name.rsplit_once('.').is_some_and(|(_, actual)| actual.eq_ignore_ascii_case(extension))
}

/// Make an installed program executable.
pub fn make_executable(path: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        /// rwxr-xr-x
        const EXECUTABLE: u32 = 0o755;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(EXECUTABLE))?;
    }
    #[cfg(not(unix))]
    std::fs::metadata(path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_shared_libraries_from_library_dirs() {
        let keep = [
            ("nvidia/cu13/lib/libcudart.so.13", "libcudart.so.13"),
            ("nvidia/cu13/bin/x86_64/cudart64_13.dll", "cudart64_13.dll"),
            ("nvidia/cudnn/bin/cudnn64_9.dll", "cudnn64_9.dll"),
            ("onnxruntime_ep_nv_tensorrt_rtx/libtensorrt_rtx.so.1.6.1", "libtensorrt_rtx.so.1.6.1"),
            ("onnxruntime_ep_nv_tensorrt_rtx/onnxruntime_providers_nv_tensorrt_rtx.dll", "onnxruntime_providers_nv_tensorrt_rtx.dll"),
            ("onnxruntime_ep_webgpu/libonnxruntime_providers_webgpu.so", "libonnxruntime_providers_webgpu.so"),
        ];
        for (member, name) in keep {
            assert_eq!(library_file_name(member), Some(name), "{member}");
        }
    }

    #[test]
    fn skips_everything_else() {
        let skip = [
            "nvidia/cu13/lib/libcudart_static.a",
            "nvidia/cu13/lib/x64/cudart.lib",
            "nvidia/cu13/include/cuda.h",
            "nvidia/cu13/lib/",
            "nvidia/cu13/libcudart.so.13",
            "nvidia_cuda_runtime-13.4.92.dist-info/RECORD",
            "tensorrt_libs/libnvinfer.so.10.debug",
            "tensorrt_libs/__init__.py",
            "onnxruntime_ep_nv_tensorrt_rtx/libtensorrt_plugins.so",
            "onnxruntime_ep_nv_tensorrt_rtx/tensorrt_plugins.dll",
            "nvidia/cudnn/lib/libcudnn_adv.so.9",
            "nvidia/cudnn/bin/cudnn_adv64_9.dll",
            "nvidia/cu13/lib/libnvblas.so.13",
        ];
        for member in skip {
            assert_eq!(library_file_name(member), None, "{member}");
        }
    }

    #[test]
    fn keeps_ort_wheel_libraries() {
        let keep = [
            ("onnxruntime/capi/libonnxruntime.so.1.32.0", "libonnxruntime.so.1.32.0"),
            ("onnxruntime/capi/libonnxruntime_providers_shared.so", "libonnxruntime_providers_shared.so"),
            ("onnxruntime/capi/libonnxruntime_providers_cuda.so", "libonnxruntime_providers_cuda.so"),
            ("onnxruntime/capi/libonnxruntime.1.32.0.dylib", "libonnxruntime.1.32.0.dylib"),
            ("onnxruntime/capi/onnxruntime.dll", "onnxruntime.dll"),
            ("onnxruntime/capi/onnxruntime_providers_tensorrt.dll", "onnxruntime_providers_tensorrt.dll"),
        ];
        for (member, name) in keep {
            assert_eq!(ort_library_file_name(member).as_deref(), Some(name), "{member}");
        }
        let skip = [
            "onnxruntime/capi/onnxruntime_pybind11_state.cpython-313-x86_64-linux-gnu.so",
            "onnxruntime/capi/onnxruntime_pybind11_state.pyd",
            "onnxruntime/capi/onnxruntime_pybind11_state.so",
            "onnxruntime/capi/onnxruntime.lib",
            "onnxruntime/capi/_pybind_state.py",
            "onnxruntime/capi/",
            "onnxruntime/libonnxruntime.so.1.32.0",
            "onnxruntime-1.32.0.dist-info/RECORD",
        ];
        for member in skip {
            assert_eq!(ort_library_file_name(member), None, "{member}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn links_the_unversioned_runtime_name() {
        let dir = std::env::temp_dir().join(format!("wessh-runtime-link-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let installed = ["libonnxruntime_providers_shared.so", "libonnxruntime.so.1.32.0"].map(|name| dir.join(name));
        for path in &installed {
            std::fs::write(path, "elf").unwrap();
        }
        std::fs::write(dir.join("libonnxruntime.so"), "old").unwrap();
        link_runtime_library(&installed, "libonnxruntime.so").unwrap();
        assert_eq!(std::fs::read_link(dir.join("libonnxruntime.so")).unwrap(), Path::new("libonnxruntime.so.1.32.0"));
        assert_eq!(std::fs::read_to_string(dir.join("libonnxruntime.so")).unwrap(), "elf");
        assert!(link_runtime_library(&[dir.join("onnxruntime.dll")], "onnxruntime.dll").is_ok());
        std::fs::remove_dir_all(dir).unwrap();
    }
}
