use crate::types::{CameraConfig, PoseOverride, TrackingConfig};
use anyhow::{Context, Result};
use directories::ProjectDirs;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct AppPaths {
    pub config_dir: PathBuf,
    pub data_dir: PathBuf,
    pub models_dir: PathBuf,
    pub tracking_models_dir: PathBuf,
    pub dataset_dir: PathBuf,
    pub config_file: PathBuf,
    pub calibration_file: PathBuf,
}

impl AppPaths {
    pub fn discover() -> Result<Self> {
        let project = ProjectDirs::from("io.github", "waytuber", "waytuber")
            .context("could not resolve XDG base directories")?;
        let config_dir = project.config_dir().to_path_buf();
        let data_dir = project.data_dir().to_path_buf();
        let models_dir = data_dir.join("models");
        let tracking_models_dir = data_dir.join("tracking");
        let dataset_dir = data_dir.join("dataset");
        let config_file = config_dir.join("config.toml");
        let calibration_file = config_dir.join("calibration.json");
        Ok(Self {
            config_dir,
            data_dir,
            models_dir,
            tracking_models_dir,
            dataset_dir,
            config_file,
            calibration_file,
        })
    }

    pub fn ensure_dirs(&self) -> Result<()> {
        fs::create_dir_all(&self.config_dir)
            .with_context(|| format!("creating config dir {}", self.config_dir.display()))?;
        fs::create_dir_all(&self.models_dir)
            .with_context(|| format!("creating models dir {}", self.models_dir.display()))?;
        fs::create_dir_all(&self.tracking_models_dir)
            .with_context(|| format!("creating tracking dir {}", self.tracking_models_dir.display()))?;
        fs::create_dir_all(&self.dataset_dir)
            .with_context(|| format!("creating dataset dir {}", self.dataset_dir.display()))?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WaytuberConfig {
    pub default_model: String,
    pub notifications_enabled: bool,
    pub global_shortcuts_enabled: bool,
    pub extra_model_dirs: Vec<PathBuf>,
    pub camera: CameraConfig,
    pub tracking: TrackingConfig,
    pub pose: PoseOverride,
}

impl Default for WaytuberConfig {
    fn default() -> Self {
        Self {
            default_model: "Seed-san".to_string(),
            notifications_enabled: true,
            global_shortcuts_enabled: false,
            extra_model_dirs: Vec::new(),
            camera: CameraConfig::default(),
            tracking: TrackingConfig::default(),
            pose: PoseOverride::default(),
        }
    }
}

impl WaytuberConfig {
    pub fn load(path: &Path) -> Result<Self> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = fs::read_to_string(path)
            .with_context(|| format!("reading config {}", path.display()))?;
        let cfg: Self = toml::from_str(&raw)
            .with_context(|| format!("parsing config {}", path.display()))?;
        Ok(cfg)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .with_context(|| format!("creating config parent {}", parent.display()))?;
        }
        let serialized = toml::to_string_pretty(self).context("serializing config")?;
        let tmp = path.with_extension("toml.tmp");
        fs::write(&tmp, serialized)
            .with_context(|| format!("writing temp config {}", tmp.display()))?;
        fs::rename(&tmp, path)
            .with_context(|| format!("committing config {}", path.display()))?;
        Ok(())
    }
}
