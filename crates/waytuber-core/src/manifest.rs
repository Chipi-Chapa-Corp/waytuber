use crate::types::{ModelEntry, ModelKind};
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PngTuberManifest {
    pub name: String,
    pub idle: PathBuf,
    pub blink: Option<PathBuf>,
    pub talk: Option<PathBuf>,
    pub talk_blink: Option<PathBuf>,
    #[serde(default)]
    pub expressions: BTreeMap<String, PathBuf>,
    #[serde(default = "default_bounce")]
    pub bounce_strength: f32,
    #[serde(default = "default_scale")]
    pub scale: f32,
    #[serde(default)]
    pub offset_y: f32,
}

const fn default_bounce() -> f32 {
    18.0
}

const fn default_scale() -> f32 {
    0.88
}

impl PngTuberManifest {
    pub fn load(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path)
            .with_context(|| format!("reading pngtuber manifest {}", path.display()))?;
        let manifest: Self = toml::from_str(&raw)
            .with_context(|| format!("parsing pngtuber manifest {}", path.display()))?;
        Ok(manifest)
    }

    pub fn resolve_asset(&self, manifest_dir: &Path, rel: &Path) -> PathBuf {
        if rel.is_absolute() {
            rel.to_path_buf()
        } else {
            manifest_dir.join(rel)
        }
    }
}

pub fn system_model_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(env_dir) = std::env::var("WAYTUBER_MODELS_DIR") {
        dirs.push(PathBuf::from(env_dir));
    }
    dirs.push(PathBuf::from("/usr/local/share/waytuber/models"));
    dirs.push(PathBuf::from("/usr/share/waytuber/models"));
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            let sibling = parent.join("assets");
            if sibling.is_dir() {
                dirs.push(sibling);
            }
            if let Some(root) = parent.parent().and_then(|p| p.parent()) {
                let repo_assets = root.join("assets");
                if repo_assets.is_dir() {
                    dirs.push(repo_assets);
                }
            }
        }
    }
    let cwd_assets = PathBuf::from("assets");
    if cwd_assets.is_dir() {
        dirs.push(cwd_assets);
    }
    dirs
}

pub fn discover_models(search_dirs: &[PathBuf]) -> Vec<ModelEntry> {
    let mut entries = Vec::new();
    let mut seen_sources = HashSet::new();
    let mut all_dirs: Vec<PathBuf> = search_dirs.to_vec();
    all_dirs.extend(system_model_dirs());

    for dir in all_dirs {
        if !dir.exists() {
            continue;
        }
        scan_dir(&dir, &mut entries, &mut seen_sources);
    }
    entries
}

fn scan_dir(dir: &Path, entries: &mut Vec<ModelEntry>, seen: &mut HashSet<String>) {
    let Ok(read_dir) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = read_dir.filter_map(|e| e.ok().map(|d| d.path())).collect();
    paths.sort();

    for path in paths {
        if path.is_dir() {
            let manifest = path.join("avatar.toml");
            if manifest.is_file() {
                if let Ok(entry) = inspect_model_path(&manifest) {
                    if seen.insert(entry.source.clone()) {
                        entries.push(entry);
                    }
                }
            } else {
                scan_dir(&path, entries, seen);
            }
            continue;
        }
        if let Ok(entry) = inspect_model_path(&path) {
            if seen.insert(entry.source.clone()) {
                entries.push(entry);
            }
        }
    }
}

pub fn inspect_model_path(path: &Path) -> Result<ModelEntry> {
    if !path.exists() {
        bail!("model path does not exist: {}", path.display());
    }
    if path.is_dir() {
        let manifest = path.join("avatar.toml");
        if manifest.is_file() {
            return inspect_model_path(&manifest);
        }
        bail!("directory {} does not contain avatar.toml", path.display());
    }

    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();

    let canonical = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("avatar")
        .to_string();

    match ext.as_str() {
        "vrm" => Ok(ModelEntry {
            id: stem.clone(),
            name: stem,
            kind: ModelKind::Vrm,
            source: canonical.to_string_lossy().into_owned(),
            expressions: vec![
                "neutral".into(),
                "happy".into(),
                "angry".into(),
                "sad".into(),
                "relaxed".into(),
                "surprised".into(),
            ],
            bones: Vec::new(),
        }),
        "glb" | "gltf" => Ok(ModelEntry {
            id: stem.clone(),
            name: stem,
            kind: ModelKind::Gltf,
            source: canonical.to_string_lossy().into_owned(),
            expressions: vec!["neutral".into()],
            bones: Vec::new(),
        }),
        "toml" => {
            let manifest = PngTuberManifest::load(&canonical)?;
            let mut exprs = vec!["neutral".to_string()];
            exprs.extend(manifest.expressions.keys().cloned());
            let dir_id = canonical
                .parent()
                .and_then(|p| p.file_name())
                .and_then(|s| s.to_str())
                .unwrap_or(&manifest.name)
                .to_string();
            Ok(ModelEntry {
                id: dir_id,
                name: manifest.name,
                kind: ModelKind::PngTuber,
                source: canonical.to_string_lossy().into_owned(),
                expressions: exprs,
                bones: Vec::new(),
            })
        }
        "png" | "webp" | "jpg" | "jpeg" => Ok(ModelEntry {
            id: stem.clone(),
            name: stem,
            kind: ModelKind::PngTuber,
            source: canonical.to_string_lossy().into_owned(),
            expressions: vec!["neutral".into()],
            bones: Vec::new(),
        }),
        _ => bail!("unsupported model extension '.{ext}' for {}", path.display()),
    }
}

pub fn resolve_model_spec(spec: &str, search_dirs: &[PathBuf]) -> Result<ModelEntry> {
    let trimmed = spec.trim();

    let candidate = PathBuf::from(trimmed);
    if candidate.exists() {
        return inspect_model_path(&candidate);
    }

    let discovered = discover_models(search_dirs);
    if let Some(found) = discovered.iter().find(|m| {
        m.id.eq_ignore_ascii_case(trimmed)
            || m.name.eq_ignore_ascii_case(trimmed)
            || m.source == trimmed
    }) {
        return Ok(found.clone());
    }

    bail!("model '{trimmed}' not found (pass a .vrm/.glb/.png/.toml path or installed model id)")
}
