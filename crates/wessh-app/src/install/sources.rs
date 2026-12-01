//! Where each component comes from: ONNX Runtime's wheels on PyPI (and, for CUDA 12, on
//! Microsoft's own package feed), NVIDIA's CUDA wheels on PyPI, the models on Hugging Face, and a
//! static ffmpeg from the `imageio-ffmpeg` wheels on PyPI.

use super::fetch::{self, Download};
use super::platform::{Arch, Flavour, Os, Target};
use anyhow::{Context, Result, bail};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;
use wessh_core::assets::Asset;
use wessh_core::runtime::locate::Plugin;

/// ONNX Runtime release installed by default; `ort` 2.0.0-rc.13 (`api-28`) loads 1.28 and newer.
pub const ORT_VERSION: &str = "1.32.0";
/// The last ONNX Runtime release Microsoft built for CUDA 12; PyPI's `onnxruntime-gpu` is CUDA 13.
pub const ORT_CUDA12_VERSION: &str = "1.29.0";
const ORT_CUDA12_INDEX: &str =
    "https://aiinfra.pkgs.visualstudio.com/PublicPackages/_packaging/onnxruntime-cuda-12/pypi/simple/onnxruntime-gpu/";
const PYPI: &str = "https://pypi.org/pypi";

/// Which ONNX Runtime package carries a flavour.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OrtPackage {
    /// `onnxruntime` on PyPI: the CPU build, which also loads CoreML and the plugin providers.
    Cpu,
    /// `onnxruntime-gpu` on PyPI.
    Cuda13,
    /// `onnxruntime-gpu` on Microsoft's CUDA 12 feed.
    Cuda12,
}

fn ort_package(target: Target, flavour: Flavour) -> Result<OrtPackage> {
    Ok(match (target.os, target.arch, flavour) {
        (Os::Linux | Os::Windows, _, Flavour::Cpu | Flavour::Rtx | Flavour::Webgpu) => OrtPackage::Cpu,
        (Os::Linux | Os::Windows, Arch::X86_64, Flavour::Cuda13) => OrtPackage::Cuda13,
        (Os::Linux | Os::Windows, Arch::X86_64, Flavour::Cuda12) => OrtPackage::Cuda12,
        (Os::Mac, Arch::Aarch64, Flavour::Cpu | Flavour::Coreml | Flavour::Webgpu) => OrtPackage::Cpu,
        (Os::Mac, Arch::X86_64, _) => bail!(
            "Microsoft no longer publishes ONNX Runtime for Intel Macs; run `brew install onnxruntime` and start wessh with \
             --ort \"$(brew --prefix onnxruntime)/lib/libonnxruntime.dylib\""
        ),
        (os, arch, flavour) => bail!("there is no {flavour} build of ONNX Runtime for {os:?} {arch:?}; try --flavour cpu"),
    })
}

/// The release to install for `flavour` when `requested` is asked for: CUDA 12 builds stop at
/// [`ORT_CUDA12_VERSION`], so the default version means that one there.
#[must_use]
pub fn ort_version_for(flavour: Flavour, requested: &str) -> &str {
    if flavour == Flavour::Cuda12 && requested == ORT_VERSION { ORT_CUDA12_VERSION } else { requested }
}

/// The ONNX Runtime wheel for a platform and flavour, and the version it is.
pub fn ort_wheel(target: Target, flavour: Flavour, requested: &str) -> Result<(String, Download)> {
    let version = ort_version_for(flavour, requested);
    let candidates = match ort_package(target, flavour)? {
        OrtPackage::Cpu => pypi_candidates("onnxruntime")?,
        OrtPackage::Cuda13 => pypi_candidates("onnxruntime-gpu")?,
        OrtPackage::Cuda12 => simple_index_candidates(ORT_CUDA12_INDEX)?,
    };
    let wheel = candidates
        .into_iter()
        .find(|c| c.version == version && wheel_supports(&c.filename, target))
        .with_context(|| format!("no ONNX Runtime {version} ({flavour}) for {:?} {:?}", target.os, target.arch))?;
    let size = match wheel.size {
        Some(size) => Some(size),
        None => fetch::head(&wheel.url)?.0,
    };
    Ok((version.to_owned(), Download { url: wheel.url, file_name: wheel.filename, size, sha256: wheel.sha256 }))
}

/// An NVIDIA redistributable shipped as a Python wheel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Wheel {
    pub package: &'static str,
    /// Name people know the library by.
    pub label: &'static str,
    /// Only versions starting with this are compatible (pins the CUDA generation).
    pub versions: &'static str,
    /// File-name prefix of the main library, per `[unix, windows]`; proves it is installed.
    library: [&'static str; 2],
}

const fn wheel(package: &'static str, label: &'static str, versions: &'static str, unix: &'static str, windows: &'static str) -> Wheel {
    Wheel { package, label, versions, library: [unix, windows] }
}

/// The CUDA 13 libraries ONNX Runtime's CUDA provider and cuDNN load.
const CUDA13: [Wheel; 7] = [
    wheel("nvidia-cuda-runtime", "CUDA runtime", "13.", "libcudart.so", "cudart64_"),
    wheel("nvidia-cublas", "cuBLAS", "13.", "libcublasLt.so", "cublasLt64_"),
    wheel("nvidia-cufft", "cuFFT", "12.", "libcufft.so", "cufft64_"),
    wheel("nvidia-curand", "cuRAND", "10.", "libcurand.so", "curand64_"),
    wheel("nvidia-cudnn-cu13", "cuDNN", "9.", "libcudnn.so", "cudnn64_"),
    wheel("nvidia-nvjitlink", "nvJitLink", "13.", "libnvJitLink.so", "nvJitLink_"),
    wheel("nvidia-cuda-nvrtc", "NVRTC", "13.", "libnvrtc.so", "nvrtc64_"),
];

const CUDA12: [Wheel; 7] = [
    wheel("nvidia-cuda-runtime-cu12", "CUDA runtime", "12.", "libcudart.so", "cudart64_"),
    wheel("nvidia-cublas-cu12", "cuBLAS", "12.", "libcublasLt.so", "cublasLt64_"),
    wheel("nvidia-cufft-cu12", "cuFFT", "11.", "libcufft.so", "cufft64_"),
    wheel("nvidia-curand-cu12", "cuRAND", "10.", "libcurand.so", "curand64_"),
    wheel("nvidia-cudnn-cu12", "cuDNN", "9.", "libcudnn.so", "cudnn64_"),
    wheel("nvidia-nvjitlink-cu12", "nvJitLink", "12.", "libnvJitLink.so", "nvJitLink_"),
    wheel("nvidia-cuda-nvrtc-cu12", "NVRTC", "12.", "libnvrtc.so", "nvrtc64_"),
];

/// Wheels needed for a CUDA major version.
#[must_use]
pub fn cuda_wheels(cuda_major: u32) -> Vec<Wheel> {
    if cuda_major >= 13 { CUDA13.to_vec() } else { CUDA12.to_vec() }
}

/// The wheel carrying an execution-provider plugin: the plugin, and for TensorRT for RTX its own
/// TensorRT-RTX and CUDA runtime (the driver provides the rest), built for `cuda_major`.
#[must_use]
pub const fn plugin_wheel(plugin: Plugin, cuda_major: u32) -> Wheel {
    match plugin {
        Plugin::NvRtx => wheel(
            if cuda_major >= 13 { "onnxruntime-ep-nv-tensorrt-rtx-cu13" } else { "onnxruntime-ep-nv-tensorrt-rtx-cu12" },
            "TensorRT for RTX",
            "0.",
            "libonnxruntime_providers_nv_tensorrt_rtx.so",
            "onnxruntime_providers_nv_tensorrt_rtx.dll",
        ),
        Plugin::WebGpu => {
            wheel("onnxruntime-ep-webgpu", "WebGPU", "0.", "libonnxruntime_providers_webgpu", "onnxruntime_providers_webgpu.dll")
        }
    }
}

/// Our face models have no FFT operators. ORT 1.28.2 and newer load cuFFT only for FFT ops;
/// older/custom runtimes retain the full compatibility set.
#[must_use]
pub fn cuda_wheels_for_runtime(cuda_major: u32, ort_version: &str) -> Vec<Wheel> {
    let optional_fft =
        semver::Version::parse(ort_version).is_ok_and(|version| version.pre.is_empty() && version >= semver::Version::new(1, 28, 2));
    cuda_wheels(cuda_major).into_iter().filter(|wheel| !optional_fft || wheel.label != "cuFFT").collect()
}

impl Wheel {
    /// Whether this wheel's main library is already in `dir`.
    #[must_use]
    pub fn is_installed(&self, dir: &Path, os: Os) -> bool {
        let prefix = self.library[usize::from(os == Os::Windows)];
        std::fs::read_dir(dir).is_ok_and(|entries| entries.flatten().any(|e| e.file_name().to_string_lossy().starts_with(prefix)))
    }

    /// Newest compatible wheel for `target`: its version and download.
    pub fn resolve(&self, target: Target) -> Result<(String, Download)> {
        let best = pick(pypi_candidates(self.package)?, self.versions, target)
            .with_context(|| format!("no {} {}x wheel for {:?} {:?}", self.package, self.versions, target.os, target.arch))?;
        let (size, sha256) = match best.size {
            Some(size) => (Some(size), best.sha256),
            None => (fetch::head(&best.url)?.0, best.sha256),
        };
        Ok((best.version, Download { url: best.url, file_name: best.filename, size, sha256 }))
    }
}

/// One downloadable wheel file.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Candidate {
    version: String,
    filename: String,
    url: String,
    size: Option<u64>,
    sha256: Option<String>,
}

#[derive(Deserialize)]
struct PypiProject {
    releases: HashMap<String, Vec<PypiFile>>,
}

#[derive(Deserialize)]
struct PypiFile {
    filename: String,
    url: String,
    size: u64,
    digests: PypiDigests,
    #[serde(default)]
    yanked: bool,
}

#[derive(Deserialize)]
struct PypiDigests {
    sha256: String,
}

fn pypi_candidates(package: &str) -> Result<Vec<Candidate>> {
    let project: PypiProject = fetch::get_json(&format!("{PYPI}/{package}/json"))?;
    Ok(project
        .releases
        .into_iter()
        .flat_map(|(version, files)| {
            files.into_iter().filter(|f| !f.yanked).map(move |f| Candidate {
                version: version.clone(),
                filename: f.filename,
                url: f.url,
                size: Some(f.size),
                sha256: fetch::normalize_sha256(&f.digests.sha256),
            })
        })
        .collect())
}

/// The wheels a PEP 503 simple index page links to (`…/name-1.2.3-….whl#sha256=…`).
fn simple_index_candidates(index: &str) -> Result<Vec<Candidate>> {
    let page = fetch::get_text(index, "text/html")?;
    Ok(parse_simple_index(&page))
}

fn parse_simple_index(page: &str) -> Vec<Candidate> {
    page.split("href=\"")
        .skip(1)
        .filter_map(|rest| {
            let link = rest.split('"').next()?.replace("&amp;", "&");
            let (url, fragment) = link.split_once('#').unwrap_or((&link, ""));
            let filename = url.rsplit('/').next()?.to_owned();
            let version = filename.strip_suffix(".whl")?.split('-').nth(1)?.to_owned();
            let sha256 = fragment.strip_prefix("sha256=").and_then(fetch::normalize_sha256);
            Some(Candidate { version, filename, url: url.to_owned(), size: None, sha256 })
        })
        .collect()
}

/// Whether a wheel's platform tag runs on `target`.
fn wheel_supports(filename: &str, target: Target) -> bool {
    let Some(platform) = filename.strip_suffix(".whl").and_then(|f| f.rsplit('-').next()) else { return false };
    platform.split('.').any(|tag| match (target.os, target.arch) {
        (Os::Linux, Arch::X86_64) => tag.starts_with("manylinux") && tag.ends_with("_x86_64"),
        (Os::Linux, Arch::Aarch64) => tag.starts_with("manylinux") && tag.ends_with("_aarch64"),
        (Os::Windows, Arch::X86_64) => tag == "win_amd64",
        (Os::Windows, Arch::Aarch64) => tag == "win_arm64",
        (Os::Mac, Arch::Aarch64) => tag.starts_with("macosx") && (tag.ends_with("_arm64") || tag.ends_with("_universal2")),
        (Os::Mac, Arch::X86_64) => tag.starts_with("macosx") && (tag.ends_with("_x86_64") || tag.ends_with("_intel")),
    })
}

/// Sort key of a final release (`13.4.92`); `None` for pre-releases like `13.7.0.10rc1`.
fn release_key(version: &str) -> Option<Vec<u64>> {
    version.split('.').map(|part| part.parse().ok()).collect()
}

/// Newest final release matching the version prefix with a wheel for `target`.
fn pick(candidates: Vec<Candidate>, versions: &str, target: Target) -> Option<Candidate> {
    candidates
        .into_iter()
        .filter(|c| c.version.starts_with(versions) && wheel_supports(&c.filename, target))
        .filter_map(|c| Some((release_key(&c.version)?, c)))
        .max_by(|(a, _), (b, _)| a.cmp(b))
        .map(|(_, c)| c)
}

/// PyPI package whose wheels carry one static ffmpeg build per platform (21–31 MB).
pub const FFMPEG_PACKAGE: &str = "imageio-ffmpeg";
/// Only these releases are known to keep their binary under [`FFMPEG_MEMBER_PREFIX`].
const FFMPEG_VERSIONS: &str = "0.";
/// Archive path prefix of the ffmpeg executable inside those wheels
/// (`imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2`).
pub const FFMPEG_MEMBER_PREFIX: &str = "imageio_ffmpeg/binaries/ffmpeg-";

/// The newest `imageio-ffmpeg` wheel for `target`.
pub fn ffmpeg_download(target: Target) -> Result<(String, Download)> {
    let best = pick(pypi_candidates(FFMPEG_PACKAGE)?, FFMPEG_VERSIONS, target)
        .with_context(|| format!("no ffmpeg build for {:?} {:?}", target.os, target.arch))?;
    Ok((best.version, Download { url: best.url, file_name: best.filename, size: best.size, sha256: best.sha256 }))
}

/// A model with its size and SHA-256 (Hugging Face publishes both for LFS files).
pub fn model_download(asset: &Asset) -> Result<Download> {
    let (size, sha256) = fetch::head(asset.url)?;
    Ok(Download { url: asset.url.to_owned(), file_name: asset.file.to_owned(), size, sha256 })
}

#[cfg(test)]
mod tests {
    use super::*;

    const LINUX_X64: Target = Target { os: Os::Linux, arch: Arch::X86_64 };
    const WINDOWS_X64: Target = Target { os: Os::Windows, arch: Arch::X86_64 };

    fn candidate(version: &str, platform: &str) -> Candidate {
        let filename = format!("nvidia_cublas-{version}-py3-none-{platform}.whl");
        Candidate { version: version.to_owned(), url: format!("https://files/{filename}"), filename, size: Some(1), sha256: None }
    }

    #[test]
    fn ort_packages() {
        let package = |target, flavour| ort_package(target, flavour).unwrap();
        let mac_arm = Target { os: Os::Mac, arch: Arch::Aarch64 };
        let linux_arm = Target { os: Os::Linux, arch: Arch::Aarch64 };
        assert_eq!(package(LINUX_X64, Flavour::Cuda13), OrtPackage::Cuda13);
        assert_eq!(package(WINDOWS_X64, Flavour::Cuda12), OrtPackage::Cuda12);
        assert_eq!(package(LINUX_X64, Flavour::Cpu), OrtPackage::Cpu);
        assert_eq!(package(LINUX_X64, Flavour::Rtx), OrtPackage::Cpu);
        assert_eq!(package(WINDOWS_X64, Flavour::Webgpu), OrtPackage::Cpu);
        assert_eq!(package(mac_arm, Flavour::Coreml), OrtPackage::Cpu);
        assert_eq!(package(linux_arm, Flavour::Cpu), OrtPackage::Cpu);
        assert!(ort_package(Target { os: Os::Mac, arch: Arch::X86_64 }, Flavour::Cpu).is_err());
        assert!(ort_package(linux_arm, Flavour::Cuda13).is_err());
    }

    #[test]
    fn cuda12_gets_its_last_release() {
        assert_eq!(ort_version_for(Flavour::Cuda12, ORT_VERSION), ORT_CUDA12_VERSION);
        assert_eq!(ort_version_for(Flavour::Cuda12, "1.28.0"), "1.28.0");
        assert_eq!(ort_version_for(Flavour::Cuda13, ORT_VERSION), ORT_VERSION);
    }

    #[test]
    fn reads_simple_index_links() {
        let page = r#"<a href="https://feed/pypi/download/onnxruntime-gpu/1.29/onnxruntime_gpu-1.29.0-cp313-cp313-win_amd64.whl#sha256=C7D8C76D90FE6DFD86D4E4A0398C9811B999179B98F6DE8572849EB24599D22A" data-requires-python="&gt;=3.11">onnxruntime_gpu-1.29.0-cp313-cp313-win_amd64.whl</a><br/>
            <a href="https://feed/x?a=1&amp;b=2/onnxruntime_gpu-1.30.0.dev1-cp313-cp313-win_amd64.whl">x</a>"#;
        let candidates = parse_simple_index(page);
        assert_eq!(candidates.len(), 2);
        assert_eq!(candidates[0].version, "1.29.0");
        assert_eq!(candidates[0].filename, "onnxruntime_gpu-1.29.0-cp313-cp313-win_amd64.whl");
        assert_eq!(candidates[0].sha256.as_deref(), Some("c7d8c76d90fe6dfd86d4e4a0398c9811b999179b98f6de8572849eb24599d22a"));
        assert!(wheel_supports(&candidates[0].filename, WINDOWS_X64));
        assert_eq!(candidates[1].url, "https://feed/x?a=1&b=2/onnxruntime_gpu-1.30.0.dev1-cp313-cp313-win_amd64.whl");
        assert_eq!(candidates[1].sha256, None);
    }

    #[test]
    fn wheel_platform_tags() {
        let linux = "nvidia_cufft-12.4.0.43-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl";
        assert!(wheel_supports(linux, LINUX_X64));
        assert!(!wheel_supports(linux, WINDOWS_X64));
        assert!(!wheel_supports(linux, Target { os: Os::Linux, arch: Arch::Aarch64 }));
        assert!(wheel_supports("nvidia_cufft-12.4.0.43-py3-none-win_amd64.whl", WINDOWS_X64));
        assert!(!wheel_supports("nvidia_cublas-13.1.0.3.tar.gz", LINUX_X64));
        let mac_arm = Target { os: Os::Mac, arch: Arch::Aarch64 };
        let mac_intel = Target { os: Os::Mac, arch: Arch::X86_64 };
        assert!(wheel_supports("imageio_ffmpeg-0.6.0-py3-none-macosx_11_0_arm64.whl", mac_arm));
        assert!(!wheel_supports("imageio_ffmpeg-0.6.0-py3-none-macosx_11_0_arm64.whl", mac_intel));
        assert!(wheel_supports("imageio_ffmpeg-0.6.0-py3-none-macosx_10_9_intel.macosx_10_9_x86_64.whl", mac_intel));
        assert!(!wheel_supports("imageio_ffmpeg-0.6.0-py3-none-win32.whl", WINDOWS_X64));
        assert!(wheel_supports("onnxruntime_ep_webgpu-0.4.0-py3-none-macosx_14_0_universal2.whl", mac_arm));
    }

    #[test]
    fn picks_newest_compatible_final_release() {
        let candidates = vec![
            candidate("13.8.1.7", "manylinux_2_27_x86_64"),
            candidate("13.8.0.4", "win_amd64"),
            candidate("13.10.0.1rc1", "win_amd64"),
            candidate("13.7.0.27", "win_amd64"),
            candidate("14.0.0.1", "win_amd64"),
        ];
        assert_eq!(pick(candidates.clone(), "13.", WINDOWS_X64).unwrap().version, "13.8.0.4");
        assert_eq!(pick(candidates.clone(), "13.", LINUX_X64).unwrap().version, "13.8.1.7");
        assert!(pick(candidates, "12.", LINUX_X64).is_none());
    }

    #[test]
    fn numeric_version_order() {
        assert!(release_key("13.10.0").unwrap() > release_key("13.9.5").unwrap());
        assert_eq!(release_key("10.13.3.9.post1"), None);
    }

    #[test]
    fn face_runtime_skips_fft_but_preserves_older_runtime_dependencies() {
        for major in [12, 13] {
            let current = cuda_wheels_for_runtime(major, ORT_VERSION);
            assert_eq!(current.len(), 6);
            assert!(!current.iter().any(|wheel| wheel.label == "cuFFT"));
            for version in ["1.27.0", "1.28.1", "custom", "1.29.0-rc.1"] {
                assert_eq!(cuda_wheels_for_runtime(major, version), cuda_wheels(major));
            }
        }
    }

    #[test]
    fn wheel_sets() {
        assert_eq!(cuda_wheels(13).len(), CUDA13.len());
        assert!(cuda_wheels(12).iter().all(|w| w.package.contains("cu12")));
    }
}
