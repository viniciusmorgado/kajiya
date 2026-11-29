//! Fetches the Sponza glTF model from the Khronos glTF sample assets.
//!
//! The model is not part of the repository (Crytek's Sponza is distributed
//! under its own terms, see the README of the Khronos sample); it is
//! downloaded once into the scene directory, which git ignores.

use anyhow::Context as _;
use std::io::Write as _;
use std::path::Path;

const BASE_URL: &str =
    "https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models/Sponza/glTF";
const GLTF_FILE: &str = "Sponza.gltf";
const LICENSE_URL: &str =
    "https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/Sponza";

/// Path of the glTF file inside `dir`, downloading the model first when it
/// is missing and `allow_download` is set.
pub fn ensure_sponza(dir: &Path, allow_download: bool) -> anyhow::Result<std::path::PathBuf> {
    let gltf_path = dir.join(GLTF_FILE);
    if gltf_path.exists() {
        return Ok(gltf_path);
    }
    if !allow_download {
        anyhow::bail!(
            "{gltf_path:?} not found; run without --no-download, or download Sponza from {LICENSE_URL}"
        );
    }

    std::fs::create_dir_all(dir).with_context(|| format!("creating {dir:?}"))?;
    println!("Downloading Sponza ({LICENSE_URL}) into {dir:?}...");

    let gltf = fetch(&format!("{BASE_URL}/{GLTF_FILE}"))?;
    let json: serde_json::Value = serde_json::from_slice(&gltf).context("parsing Sponza.gltf")?;

    // Every external file the glTF refers to: buffers and images.
    let mut uris: Vec<String> = ["buffers", "images"]
        .iter()
        .filter_map(|key| json.get(key)?.as_array())
        .flatten()
        .filter_map(|item| item.get("uri")?.as_str())
        .filter(|uri| !uri.starts_with("data:"))
        .map(str::to_owned)
        .collect();
    uris.sort();
    uris.dedup();

    for (i, uri) in uris.iter().enumerate() {
        if uri.contains("..") || uri.starts_with('/') {
            anyhow::bail!("unexpected path in Sponza.gltf: {uri:?}");
        }
        let target = dir.join(uri);
        if target.exists() {
            continue;
        }
        println!("  [{}/{}] {uri}", i + 1, uris.len());
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent)?;
        }
        write_atomically(&target, &fetch(&format!("{BASE_URL}/{uri}"))?)?;
    }

    // The glTF goes last: its presence marks a complete download.
    write_atomically(&gltf_path, &gltf)?;
    println!("Sponza downloaded.");
    Ok(gltf_path)
}

fn fetch(url: &str) -> anyhow::Result<Vec<u8>> {
    let response = ureq::get(url)
        .call()
        .with_context(|| format!("downloading {url}"))?;
    let mut bytes = Vec::new();
    std::io::copy(&mut response.into_body().into_reader(), &mut bytes)
        .with_context(|| format!("downloading {url}"))?;
    Ok(bytes)
}

fn write_atomically(path: &Path, bytes: &[u8]) -> anyhow::Result<()> {
    let partial = path.with_extension("part");
    let mut file =
        std::fs::File::create(&partial).with_context(|| format!("creating {partial:?}"))?;
    file.write_all(bytes)?;
    file.sync_all()?;
    std::fs::rename(&partial, path).with_context(|| format!("writing {path:?}"))?;
    Ok(())
}
