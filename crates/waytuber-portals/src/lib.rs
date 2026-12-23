use anyhow::{Context, Result, anyhow};
use ashpd::desktop::{
    CreateSessionOptions,
    background::Background,
    camera::{Camera, CameraAccessOptions, OpenPipeWireRemoteOptions},
    file_chooser::{FileFilter, SelectedFiles},
    global_shortcuts::{BindShortcutsOptions, GlobalShortcuts, NewShortcut},
    notification::{Notification, NotificationProxy},
    settings::Settings,
};
use futures_util::StreamExt;
use std::os::fd::OwnedFd;
use std::path::PathBuf;
use tokio::sync::mpsc;
use waytuber_core::PortalCapabilities;

pub const SHORTCUT_TOGGLE_CAMERA: &str = "toggle-camera";
pub const SHORTCUT_CYCLE_EXPRESSION: &str = "cycle-expression";
pub const SHORTCUT_RESET_POSE: &str = "reset-pose";
pub const SHORTCUT_TOGGLE_MIC: &str = "toggle-mic";

pub async fn probe_capabilities() -> PortalCapabilities {
    let mut caps = PortalCapabilities::default();

    if let Ok(conn) = zbus::Connection::session().await {
        if let Ok(p) = zbus::fdo::IntrospectableProxy::builder(&conn)
            .destination("org.freedesktop.portal.Desktop")
            .path("/org/freedesktop/portal/desktop")
            .build()
            .await
        {
            if let Ok(xml) = p.introspect().await {
                caps.file_chooser = xml.contains("org.freedesktop.portal.FileChooser");
                caps.global_shortcuts = xml.contains("org.freedesktop.portal.GlobalShortcuts");
                caps.camera = xml.contains("org.freedesktop.portal.Camera");
                caps.notification = xml.contains("org.freedesktop.portal.Notification");
                caps.background = xml.contains("org.freedesktop.portal.Background");
                caps.settings = xml.contains("org.freedesktop.portal.Settings");
            }
        }
    }

    if caps.camera {
        if let Ok(cam) = Camera::new().await {
            caps.camera_present = cam.is_present().await.unwrap_or(false);
        }
    }

    if caps.settings {
        if let Ok(settings) = Settings::new().await {
            if let Ok(color) = settings.accent_color().await {
                let r = (color.red() * 255.0).round().clamp(0.0, 255.0) as u8;
                let g = (color.green() * 255.0).round().clamp(0.0, 255.0) as u8;
                let b = (color.blue() * 255.0).round().clamp(0.0, 255.0) as u8;
                caps.accent_color = Some(format!("#{r:02x}{g:02x}{b:02x}"));
            }
        }
    }

    caps
}

pub fn parse_accent_rgb(hex: &str) -> Option<[u8; 3]> {
    let s = hex.strip_prefix('#')?;
    if s.len() != 6 {
        return None;
    }
    let r = u8::from_str_radix(&s[0..2], 16).ok()?;
    let g = u8::from_str_radix(&s[2..4], 16).ok()?;
    let b = u8::from_str_radix(&s[4..6], 16).ok()?;
    Some([r, g, b])
}

fn file_uri_to_path(uri: &str) -> Result<PathBuf> {
    let raw = uri
        .strip_prefix("file://")
        .ok_or_else(|| anyhow!("selected URI is not a local file: {uri}"))?;
    let path_part = raw.strip_prefix("localhost").unwrap_or(raw);
    let mut bytes = Vec::with_capacity(path_part.len());
    let src = path_part.as_bytes();
    let mut i = 0;
    while i < src.len() {
        if src[i] == b'%' && i + 2 < src.len() {
            if let Ok(hex_str) = std::str::from_utf8(&src[i + 1..i + 3]) {
                if let Ok(b) = u8::from_str_radix(hex_str, 16) {
                    bytes.push(b);
                    i += 3;
                    continue;
                }
            }
        }
        bytes.push(src[i]);
        i += 1;
    }
    let decoded = String::from_utf8(bytes).context("decoding file URI UTF-8")?;
    Ok(PathBuf::from(decoded))
}

pub async fn pick_model_file() -> Result<Option<PathBuf>> {
    let all_filter = FileFilter::new("VTuber Models (VRM, glTF, PNGTuber)")
        .glob("*.vrm")
        .glob("*.glb")
        .glob("*.gltf")
        .glob("*.toml")
        .glob("*.png")
        .glob("*.webp");

    let vrm_filter = FileFilter::new("3D VRM / glTF Models")
        .glob("*.vrm")
        .glob("*.glb")
        .glob("*.gltf");

    let png_filter = FileFilter::new("2D PNGTuber Packs & Images")
        .glob("*.toml")
        .glob("*.png")
        .glob("*.webp");

    let response = SelectedFiles::open_file()
        .title("Select VTuber Model for Waytuber")
        .accept_label("Load Model")
        .modal(true)
        .multiple(false)
        .filter(all_filter)
        .filter(vrm_filter)
        .filter(png_filter)
        .send()
        .await
        .context("opening XDG FileChooser portal")?
        .response();

    match response {
        Ok(files) => {
            if let Some(uri) = files.uris().first() {
                let path = file_uri_to_path(uri.as_str())?;
                Ok(Some(path))
            } else {
                Ok(None)
            }
        }
        Err(ashpd::Error::Response(ashpd::desktop::ResponseError::Cancelled)) => Ok(None),
        Err(err) => Err(anyhow!("FileChooser portal error: {err}")),
    }
}

pub async fn open_camera_pipewire_fd() -> Result<OwnedFd> {
    let camera = Camera::new()
        .await
        .context("connecting to XDG Camera portal")?;
    if !camera.is_present().await.unwrap_or(false) {
        return Err(anyhow!("no camera reported by org.freedesktop.portal.Camera"));
    }
    camera
        .request_access(CameraAccessOptions::default())
        .await
        .context("requesting camera access through portal")?;
    let fd = camera
        .open_pipe_wire_remote(OpenPipeWireRemoteOptions::default())
        .await
        .context("opening PipeWire remote FD from Camera portal")?;
    Ok(fd)
}

pub async fn send_notification(id: &str, title: &str, body: &str) -> Result<()> {
    let proxy = NotificationProxy::new()
        .await
        .context("connecting to XDG Notification portal")?;
    let notification = Notification::new(title).body(body);
    proxy
        .add_notification(id, notification)
        .await
        .context("sending portal notification")?;
    Ok(())
}

pub async fn request_background(autostart: bool) -> Result<bool> {
    let resp = Background::request()
        .reason("Keep Waytuber virtual camera daemon running in the background")
        .auto_start(autostart)
        .send()
        .await
        .context("calling XDG Background portal")?
        .response()
        .context("Background portal request rejected")?;
    Ok(resp.auto_start())
}

pub async fn spawn_global_shortcuts(
    tx: mpsc::UnboundedSender<String>,
) -> Result<Vec<String>> {
    let portal = GlobalShortcuts::new()
        .await
        .context("connecting to XDG GlobalShortcuts portal")?;
    let session = portal
        .create_session(CreateSessionOptions::default())
        .await
        .context("creating GlobalShortcuts session")?;

    let shortcuts = vec![
        NewShortcut::new(SHORTCUT_TOGGLE_CAMERA, "Toggle Waytuber virtual camera")
            .preferred_trigger("LOGO+SHIFT+v"),
        NewShortcut::new(SHORTCUT_CYCLE_EXPRESSION, "Cycle Waytuber expression")
            .preferred_trigger("LOGO+SHIFT+e"),
        NewShortcut::new(SHORTCUT_RESET_POSE, "Reset Waytuber avatar pose")
            .preferred_trigger("LOGO+SHIFT+r"),
        NewShortcut::new(SHORTCUT_TOGGLE_MIC, "Toggle Waytuber mic lip-sync")
            .preferred_trigger("LOGO+SHIFT+m"),
    ];

    let bound = portal
        .bind_shortcuts(&session, &shortcuts, None, BindShortcutsOptions::default())
        .await
        .context("binding shortcuts through GlobalShortcuts portal")?
        .response()
        .context("GlobalShortcuts bind response failed")?;

    let ids: Vec<String> = bound
        .shortcuts()
        .iter()
        .map(|s| format!("{} ({})", s.id(), s.trigger_description()))
        .collect();

    tokio::spawn(async move {
        let _keep_session = session;
        match portal.receive_activated().await {
            Ok(mut stream) => {
                while let Some(activated) = stream.next().await {
                    let id = activated.shortcut_id().to_string();
                    tracing::info!(shortcut = %id, "GlobalShortcuts portal triggered");
                    if tx.send(id).is_err() {
                        break;
                    }
                }
            }
            Err(err) => {
                tracing::warn!("GlobalShortcuts activated stream ended: {err}");
            }
        }
    });

    Ok(ids)
}
