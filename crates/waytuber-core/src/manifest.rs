use crate::types::{ModelEntry, ModelKind};
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

pub const BUILTIN_WAYTUBER_CHAN: &str = "builtin://waytuber-chan";
pub const BUILTIN_NEON_FOX: &str = "builtin://neon-fox";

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

pub fn builtin_models() -> Vec<ModelEntry> {
    let common_expressions = vec![
        "neutral".to_string(),
        "happy".to_string(),
        "sad".to_string(),
        "angry".to_string(),
        "surprised".to_string(),
        "relaxed".to_string(),
        "wink".to_string(),
    ];
    vec![
        ModelEntry {
            id: "waytuber-chan".to_string(),
            name: "Waytuber-chan (Built-in)".to_string(),
            kind: ModelKind::Builtin,
            source: BUILTIN_WAYTUBER_CHAN.to_string(),
            expressions: common_expressions.clone(),
            bones: vec!["head".into(), "neck".into(), "leftEye".into(), "rightEye".into()],
        },
        ModelEntry {
            id: "neon-fox".to_string(),
            name: "Neon Fox (Built-in)".to_string(),
            kind: ModelKind::Builtin,
            source: BUILTIN_NEON_FOX.to_string(),
            expressions: common_expressions,
            bones: vec![
                "head".into(),
                "leftEar".into(),
                "rightEar".into(),
                "leftEye".into(),
                "rightEye".into(),
            ],
        },
    ]
}

pub fn discover_models(search_dirs: &[PathBuf]) -> Vec<ModelEntry> {
    let mut entries = builtin_models();
    for dir in search_dirs {
        if !dir.exists() {
            continue;
        }
        scan_dir(dir, &mut entries);
    }
    entries
}

fn scan_dir(dir: &Path, entries: &mut Vec<ModelEntry>) {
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
                    entries.push(entry);
                }
            } else {
                scan_dir(&path, entries);
            }
            continue;
        }
        if let Ok(entry) = inspect_model_path(&path) {
            entries.push(entry);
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
    if let Some(builtin) = builtin_models()
        .into_iter()
        .find(|m| m.source == trimmed || m.id.eq_ignore_ascii_case(trimmed))
    {
        return Ok(builtin);
    }

    let candidate = PathBuf::from(trimmed);
    if candidate.exists() {
        return inspect_model_path(&candidate);
    }

    let discovered = discover_models(search_dirs);
    if let Some(found) = discovered.into_iter().find(|m| {
        m.id.eq_ignore_ascii_case(trimmed)
            || m.name.eq_ignore_ascii_case(trimmed)
            || m.source == trimmed
    }) {
        return Ok(found);
    }

    bail!("model '{trimmed}' not found (pass a file path, builtin://waytuber-chan, or installed model id)")
}
