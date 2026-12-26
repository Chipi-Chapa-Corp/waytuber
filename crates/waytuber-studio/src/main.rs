mod dbus;
mod preview;

use crate::dbus::{DaemonClient, DaemonRequest, DaemonResponse};
use crate::preview::PreviewReceiver;
use gtk4 as gtk;
use gtk4::gdk;
use gtk4::glib;
use gtk4::prelude::*;
use libadwaita as adw;
use libadwaita::prelude::*;
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::mpsc;
use waytuber_core::{
    CalibrationState, DaemonStatus, ModelEntry, PoseOverride, TrackingConfig, TrainingState,
};

const APP_ID: &str = "io.github.waytuber.Studio";
const STYLE_CSS: &str = include_str!("style.css");

fn parse_initial_tab() -> String {
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--tab" {
            if let Some(t) = args.next() {
                return match t.as_str() {
                    "calibrate" | "train" | "settings" => t,
                    _ => "calibrate".to_string(),
                };
            }
        } else if let Some(t) = arg.strip_prefix("--tab=") {
            return match t {
                "calibrate" | "train" | "settings" => t.to_string(),
                _ => "calibrate".to_string(),
            };
        }
    }
    "calibrate".to_string()
}

fn main() -> glib::ExitCode {
    let initial_tab = Rc::new(parse_initial_tab());
    let app = adw::Application::builder().application_id(APP_ID).build();

    let tab_clone = initial_tab.clone();
    app.connect_activate(move |app| {
        if let Some(win) = app.active_window() {
            win.present();
            return;
        }
        load_css();
        build_ui(app, &tab_clone);
    });

    app.run_with_args::<&str>(&[])
}

fn load_css() {
    let style_mgr = adw::StyleManager::default();
    style_mgr.set_color_scheme(adw::ColorScheme::ForceDark);

    let provider = gtk::CssProvider::new();
    provider.load_from_string(STYLE_CSS);
    if let Some(display) = gdk::Display::default() {
        gtk::style_context_add_provider_for_display(
            &display,
            &provider,
            gtk::STYLE_PROVIDER_PRIORITY_APPLICATION,
        );
    }
}

struct SharedUiState {
    status: Option<DaemonStatus>,
    models: Vec<ModelEntry>,
    calibration: CalibrationState,
    training: TrainingState,
}

fn build_ui(app: &adw::Application, initial_tab: &str) {
    let (client, resp_rx) = DaemonClient::spawn();
    let preview = Rc::new(RefCell::new(PreviewReceiver::start()));
    let syncing_settings = Rc::new(Cell::new(false));
    let state = Rc::new(RefCell::new(SharedUiState {
        status: None,
        models: Vec::new(),
        calibration: CalibrationState::default(),
        training: TrainingState::default(),
    }));

    let stack = adw::ViewStack::new();
    stack.set_vexpand(true);
    stack.set_hexpand(true);

    let switcher = adw::ViewSwitcher::builder()
        .stack(&stack)
        .policy(adw::ViewSwitcherPolicy::Wide)
        .build();

    let header = adw::HeaderBar::builder()
        .title_widget(&switcher)
        .build();

    let conn_badge = gtk::Label::new(Some("Connecting…"));
    conn_badge.add_css_class("status-pill");
    header.pack_end(&conn_badge);

    // ===================== TAB 1: CALIBRATE =====================
    let cal_picture = make_preview_picture();
    let cal_status_pill = gtk::Label::new(Some("Waiting for camera…"));
    cal_status_pill.add_css_class("status-pill");
    let cal_stage = make_preview_stage(&cal_picture, &cal_status_pill);

    let cal_segments: Vec<gtk::ProgressBar> = (0..6)
        .map(|_| {
            let pb = gtk::ProgressBar::new();
            pb.set_size_request(20, 6);
            pb.set_hexpand(true);
            pb.add_css_class("segment-bar");
            pb
        })
        .collect();
    let cal_seg_row = gtk::Box::new(gtk::Orientation::Horizontal, 6);
    for pb in &cal_segments {
        cal_seg_row.append(pb);
    }

    let cal_title = gtk::Label::new(Some("Guided Calibration"));
    cal_title.set_xalign(0.0);
    cal_title.set_hexpand(true);
    cal_title.add_css_class("step-title");

    let cal_badge = gtk::Label::new(Some("Ready"));
    cal_badge.add_css_class("step-badge");

    let cal_title_row = gtk::Box::new(gtk::Orientation::Horizontal, 10);
    cal_title_row.append(&cal_title);
    cal_title_row.append(&cal_badge);

    let cal_instruction = gtk::Label::new(Some(
        "Calibrate your camera angle, head range, blinks, expressions, arms, and hands.",
    ));
    cal_instruction.set_xalign(0.0);
    cal_instruction.set_wrap(true);
    cal_instruction.set_max_width_chars(38);
    cal_instruction.set_width_chars(10);
    cal_instruction.add_css_class("step-subtitle");

    let cal_hold_bar = gtk::ProgressBar::new();
    cal_hold_bar.set_visible(false);

    let cal_checklist_box = gtk::Box::new(gtk::Orientation::Vertical, 8);
    cal_checklist_box.set_vexpand(true);

    let cal_back_btn = gtk::Button::with_label("Back");
    cal_back_btn.add_css_class("tonal-pill");
    let cal_skip_btn = gtk::Button::with_label("Skip");
    cal_skip_btn.add_css_class("tonal-pill");
    let cal_next_btn = gtk::Button::with_label("Start Calibration");
    cal_next_btn.add_css_class("primary-pill");

    let cal_actions = gtk::Box::new(gtk::Orientation::Horizontal, 8);
    cal_actions.append(&cal_back_btn);
    let cal_spacer = gtk::Box::new(gtk::Orientation::Horizontal, 0);
    cal_spacer.set_hexpand(true);
    cal_actions.append(&cal_spacer);
    cal_actions.append(&cal_skip_btn);
    cal_actions.append(&cal_next_btn);

    let cal_train_cta = gtk::Button::with_label("Train Personal Models →");
    cal_train_cta.add_css_class("tonal-pill");
    cal_train_cta.set_hexpand(true);

    let cal_right = gtk::Box::new(gtk::Orientation::Vertical, 14);
    cal_right.add_css_class("studio-card");
    cal_right.set_size_request(380, -1);
    cal_right.set_hexpand(false);
    cal_right.append(&cal_seg_row);
    cal_right.append(&cal_title_row);
    cal_right.append(&cal_instruction);
    cal_right.append(&cal_hold_bar);
    cal_right.append(&cal_checklist_box);
    cal_right.append(&cal_actions);
    cal_right.append(&cal_train_cta);

    let cal_page = gtk::Box::new(gtk::Orientation::Horizontal, 18);
    cal_page.set_margin_top(16);
    cal_page.set_margin_bottom(16);
    cal_page.set_margin_start(18);
    cal_page.set_margin_end(18);
    cal_page.append(&cal_stage);
    cal_page.append(&cal_right);

    // ===================== TAB 2: TRAIN =====================
    let tr_picture = make_preview_picture();
    let tr_status_pill = gtk::Label::new(Some("Ready to record"));
    tr_status_pill.add_css_class("status-pill");
    let tr_stage = make_preview_stage(&tr_picture, &tr_status_pill);

    let tr_title = gtk::Label::new(Some("Train Personal Models"));
    tr_title.set_xalign(0.0);
    tr_title.set_hexpand(true);
    tr_title.add_css_class("step-title");

    let tr_badge = gtk::Label::new(Some("Idle"));
    tr_badge.add_css_class("step-badge");

    let tr_title_row = gtk::Box::new(gtk::Orientation::Horizontal, 10);
    tr_title_row.append(&tr_title);
    tr_title_row.append(&tr_badge);

    let tr_instruction = gtk::Label::new(Some(
        "Record 5 single-gesture clips to train personal eyes.onnx (blinks/winks/wide).",
    ));
    tr_instruction.set_xalign(0.0);
    tr_instruction.set_wrap(true);
    tr_instruction.set_max_width_chars(38);
    tr_instruction.set_width_chars(10);
    tr_instruction.add_css_class("step-subtitle");

    let tr_progress_bar = gtk::ProgressBar::new();
    tr_progress_bar.set_size_request(80, 8);
    tr_progress_bar.set_visible(false);

    let tr_metrics_label = gtk::Label::new(None);
    tr_metrics_label.set_xalign(0.0);
    tr_metrics_label.set_wrap(true);
    tr_metrics_label.set_max_width_chars(38);
    tr_metrics_label.set_width_chars(10);
    tr_metrics_label.add_css_class("metric-detail");
    tr_metrics_label.set_visible(false);

    let tr_list_box = gtk::Box::new(gtk::Orientation::Vertical, 6);
    let tr_scroll = gtk::ScrolledWindow::builder()
        .hscrollbar_policy(gtk::PolicyType::Never)
        .vexpand(true)
        .child(&tr_list_box)
        .build();

    let tr_start_cap_btn = gtk::Button::with_label("Record Emotes");
    tr_start_cap_btn.add_css_class("primary-pill");
    let tr_record_btn = gtk::Button::with_label("Record (Space)");
    tr_record_btn.add_css_class("danger-pill");
    tr_record_btn.set_visible(false);
    let tr_redo_btn = gtk::Button::with_label("Redo");
    tr_redo_btn.add_css_class("tonal-pill");
    tr_redo_btn.set_visible(false);
    let tr_prev_btn = gtk::Button::with_label("Back");
    tr_prev_btn.add_css_class("tonal-pill");
    tr_prev_btn.set_visible(false);
    let tr_next_btn = gtk::Button::with_label("Next");
    tr_next_btn.add_css_class("tonal-pill");
    tr_next_btn.set_visible(false);
    let tr_run_btn = gtk::Button::with_label("Train Models");
    tr_run_btn.add_css_class("primary-pill");
    tr_run_btn.set_visible(false);
    let tr_cancel_btn = gtk::Button::with_label("Cancel");
    tr_cancel_btn.add_css_class("tonal-pill");
    tr_cancel_btn.set_visible(false);
    let tr_reset_btn = gtk::Button::with_label("Reset");
    tr_reset_btn.add_css_class("tonal-pill");

    let tr_primary_row = gtk::Box::new(gtk::Orientation::Horizontal, 8);
    tr_primary_row.append(&tr_start_cap_btn);
    tr_primary_row.append(&tr_record_btn);
    tr_primary_row.append(&tr_run_btn);
    tr_primary_row.append(&tr_cancel_btn);

    let tr_nav_row = gtk::Box::new(gtk::Orientation::Horizontal, 8);
    tr_nav_row.append(&tr_prev_btn);
    tr_nav_row.append(&tr_redo_btn);
    let tr_spacer = gtk::Box::new(gtk::Orientation::Horizontal, 0);
    tr_spacer.set_hexpand(true);
    tr_nav_row.append(&tr_spacer);
    tr_nav_row.append(&tr_reset_btn);
    tr_nav_row.append(&tr_next_btn);

    let tr_right = gtk::Box::new(gtk::Orientation::Vertical, 12);
    tr_right.add_css_class("studio-card");
    tr_right.set_size_request(380, -1);
    tr_right.set_hexpand(false);
    tr_right.append(&tr_title_row);
    tr_right.append(&tr_instruction);
    tr_right.append(&tr_progress_bar);
    tr_right.append(&tr_metrics_label);
    tr_right.append(&tr_scroll);
    tr_right.append(&tr_primary_row);
    tr_right.append(&tr_nav_row);

    let tr_page = gtk::Box::new(gtk::Orientation::Horizontal, 18);
    tr_page.set_margin_top(16);
    tr_page.set_margin_bottom(16);
    tr_page.set_margin_start(18);
    tr_page.set_margin_end(18);
    tr_page.append(&tr_stage);
    tr_page.append(&tr_right);

    // ===================== TAB 3: SETTINGS =====================
    let prefs_page = adw::PreferencesPage::new();

    // Camera group
    let cam_group = adw::PreferencesGroup::builder()
        .title("Virtual Camera")
        .build();
    let cam_enabled_row = adw::SwitchRow::builder()
        .title("PipeWire Virtual Camera")
        .subtitle("Expose Waytuber Virtual Camera to Discord, OBS, and browsers")
        .build();
    let res_options = gtk::StringList::new(&["1280×720 (HD)", "1920×1080 (Full HD)", "960×540"]);
    let res_row = adw::ComboRow::builder()
        .title("Resolution")
        .model(&res_options)
        .build();
    let fps_options = gtk::StringList::new(&["30 FPS", "60 FPS"]);
    let fps_row = adw::ComboRow::builder()
        .title("Frame Rate")
        .model(&fps_options)
        .build();
    let bg_options = gtk::StringList::new(&["Studio", "Chroma Green", "Transparent"]);
    let bg_row = adw::ComboRow::builder()
        .title("Background")
        .model(&bg_options)
        .build();
    let lazy_row = adw::SwitchRow::builder()
        .title("Lazy Rendering")
        .subtitle("Pause GPU rendering when no app reads the camera")
        .build();
    cam_group.add(&cam_enabled_row);
    cam_group.add(&res_row);
    cam_group.add(&fps_row);
    cam_group.add(&bg_row);
    cam_group.add(&lazy_row);
    prefs_page.add(&cam_group);

    // Model group
    let model_group = adw::PreferencesGroup::builder()
        .title("Avatar Model")
        .build();
    let model_list = gtk::StringList::new(&[]);
    let model_row = adw::ComboRow::builder()
        .title("Active Model")
        .model(&model_list)
        .build();
    let pick_model_btn = gtk::Button::with_label("Load .vrm / .glb…");
    pick_model_btn.add_css_class("tonal-pill");
    pick_model_btn.set_valign(gtk::Align::Center);
    let pick_row = adw::ActionRow::builder()
        .title("Import Model File")
        .subtitle("Open via XDG FileChooser portal")
        .build();
    pick_row.add_suffix(&pick_model_btn);
    model_group.add(&model_row);
    model_group.add(&pick_row);
    prefs_page.add(&model_group);

    // Tracking group
    let track_group = adw::PreferencesGroup::builder()
        .title("Tracking")
        .build();
    let face_row = adw::SwitchRow::builder()
        .title("Face & Body Camera")
        .subtitle("Native Rust ONNX GPU tracking (face, hands, body, 3-axis tongue)")
        .build();
    let cam_dev_row = adw::EntryRow::builder()
        .title("Physical Camera (empty = auto)")
        .show_apply_button(true)
        .build();
    let mic_row = adw::SwitchRow::builder()
        .title("Microphone Lip-Sync")
        .build();
    let mic_gain_adj = gtk::Adjustment::new(14.0, 2.0, 40.0, 1.0, 4.0, 0.0);
    let mic_gain_row = adw::SpinRow::builder()
        .title("Mic Lip-Sync Gain")
        .adjustment(&mic_gain_adj)
        .digits(1)
        .build();
    let vmc_row = adw::SwitchRow::builder()
        .title("VMC / OSC Input (UDP 39539)")
        .build();
    let idle_row = adw::SwitchRow::builder()
        .title("Idle Breathing & Sway")
        .build();
    let debug_row = adw::SwitchRow::builder()
        .title("50/50 Split Debug Overlay")
        .subtitle("Show full 16:9 webcam + landmarks alongside avatar")
        .build();
    track_group.add(&face_row);
    track_group.add(&cam_dev_row);
    track_group.add(&mic_row);
    track_group.add(&mic_gain_row);
    track_group.add(&vmc_row);
    track_group.add(&idle_row);
    track_group.add(&debug_row);
    prefs_page.add(&track_group);

    // Pose & Calibration group
    let pose_group = adw::PreferencesGroup::builder()
        .title("Pose & Personal Models")
        .build();
    let zoom_adj = gtk::Adjustment::new(1.0, 0.5, 2.2, 0.05, 0.2, 0.0);
    let zoom_row = adw::SpinRow::builder()
        .title("Camera Zoom")
        .adjustment(&zoom_adj)
        .digits(2)
        .build();
    let freeze_row = adw::SwitchRow::builder()
        .title("Freeze Pose")
        .build();
    let reset_pose_btn = gtk::Button::with_label("Reset Pose");
    reset_pose_btn.add_css_class("tonal-pill");
    reset_pose_btn.set_valign(gtk::Align::Center);
    let reset_pose_row = adw::ActionRow::builder()
        .title("Center Framing")
        .subtitle("Reset head offset and zoom to default")
        .build();
    reset_pose_row.add_suffix(&reset_pose_btn);

    let reset_cal_btn = gtk::Button::with_label("Reset");
    reset_cal_btn.add_css_class("tonal-pill");
    reset_cal_btn.set_valign(gtk::Align::Center);
    let cal_status_row = adw::ActionRow::builder()
        .title("Personal Calibration")
        .subtitle("Not calibrated yet")
        .build();
    cal_status_row.add_suffix(&reset_cal_btn);

    let reset_nn_btn = gtk::Button::with_label("Reset");
    reset_nn_btn.add_css_class("tonal-pill");
    reset_nn_btn.set_valign(gtk::Align::Center);
    let nn_status_row = adw::ActionRow::builder()
        .title("Trained Neural Models (eyes.onnx)")
        .subtitle("Using base MediaPipe tracker")
        .build();
    nn_status_row.add_suffix(&reset_nn_btn);

    pose_group.add(&zoom_row);
    pose_group.add(&freeze_row);
    pose_group.add(&reset_pose_row);
    pose_group.add(&cal_status_row);
    pose_group.add(&nn_status_row);
    prefs_page.add(&pose_group);

    let p_cal = stack.add_titled(&cal_page, Some("calibrate"), "Calibrate");
    p_cal.set_icon_name(Some("preferences-system-symbolic"));
    let p_train = stack.add_titled(&tr_page, Some("train"), "Train");
    p_train.set_icon_name(Some("media-record-symbolic"));
    let p_set = stack.add_titled(&prefs_page, Some("settings"), "Settings");
    p_set.set_icon_name(Some("emblem-system-symbolic"));

    let toolbar = adw::ToolbarView::new();
    toolbar.add_top_bar(&header);
    toolbar.set_content(Some(&stack));

    let window = adw::ApplicationWindow::builder()
        .application(app)
        .title("Waytuber Studio")
        .default_width(1180)
        .default_height(700)
        .content(&toolbar)
        .build();
    window.set_size_request(920, 580);

    // Spacebar shortcut for recording in Train tab; Escape cancels active session
    let key_ctrl = gtk::EventControllerKey::new();
    key_ctrl.set_propagation_phase(gtk::PropagationPhase::Capture);
    {
        let client = client.clone();
        let stack = stack.clone();
        let state = state.clone();
        key_ctrl.connect_key_pressed(move |_, key, _, _| {
            if key == gdk::Key::space && stack.visible_child_name().as_deref() == Some("train") {
                let st = state.borrow();
                if st.training.phase == "capture" {
                    client.send(DaemonRequest::TrainingSetRecording(!st.training.recording));
                    return glib::Propagation::Stop;
                }
            }
            glib::Propagation::Proceed
        });
    }
    window.add_controller(key_ctrl);

    // Tab switching auto-manages calibration/training overlays cleanly
    {
        let client = client.clone();
        let state = state.clone();
        stack.connect_visible_child_name_notify(move |s| {
            let name = s.visible_child_name().map(|g| g.to_string()).unwrap_or_default();
            let st = state.borrow();
            if name != "calibrate" && st.calibration.active {
                client.send(DaemonRequest::CancelCalibration);
            }
            if name != "train" && st.training.phase == "capture" {
                client.send(DaemonRequest::CancelTraining);
            }
        });
    }

    // Calibrate button handlers
    {
        let client = client.clone();
        let state = state.clone();
        cal_next_btn.connect_clicked(move |_| {
            let active = state.borrow().calibration.active;
            if active {
                client.send(DaemonRequest::CalibrationNext);
            } else {
                client.send(DaemonRequest::StartCalibration);
            }
        });
    }
    {
        let client = client.clone();
        let state = state.clone();
        cal_back_btn.connect_clicked(move |_| {
            let st = state.borrow();
            if st.calibration.active && st.calibration.step_index > 0 {
                client.send(DaemonRequest::CalibrationBack);
            } else if st.calibration.active {
                client.send(DaemonRequest::CancelCalibration);
            } else {
                client.send(DaemonRequest::ResetCalibration);
            }
        });
    }
    {
        let client = client.clone();
        cal_skip_btn.connect_clicked(move |_| {
            client.send(DaemonRequest::CalibrationSkip);
        });
    }
    {
        let stack = stack.clone();
        let client = client.clone();
        cal_train_cta.connect_clicked(move |_| {
            stack.set_visible_child_name("train");
            client.send(DaemonRequest::StartTrainingCapture);
        });
    }

    // Train button handlers
    {
        let client = client.clone();
        tr_start_cap_btn.connect_clicked(move |_| {
            client.send(DaemonRequest::StartTrainingCapture);
        });
    }
    {
        let client = client.clone();
        let state = state.clone();
        tr_record_btn.connect_clicked(move |_| {
            let rec = state.borrow().training.recording;
            client.send(DaemonRequest::TrainingSetRecording(!rec));
        });
    }
    {
        let client = client.clone();
        tr_prev_btn.connect_clicked(move |_| client.send(DaemonRequest::TrainingBack));
    }
    {
        let client = client.clone();
        tr_next_btn.connect_clicked(move |_| client.send(DaemonRequest::TrainingNext));
    }
    {
        let client = client.clone();
        tr_redo_btn.connect_clicked(move |_| client.send(DaemonRequest::TrainingRedo));
    }
    {
        let client = client.clone();
        tr_run_btn.connect_clicked(move |_| client.send(DaemonRequest::StartTrainingRun));
    }
    {
        let client = client.clone();
        tr_cancel_btn.connect_clicked(move |_| client.send(DaemonRequest::CancelTraining));
    }
    {
        let client = client.clone();
        tr_reset_btn.connect_clicked(move |_| client.send(DaemonRequest::ResetTrainedModels));
    }

    // Settings handlers
    let send_camera_cfg = {
        let client = client.clone();
        let syncing = syncing_settings.clone();
        let res_row = res_row.clone();
        let fps_row = fps_row.clone();
        let bg_row = bg_row.clone();
        let lazy_row = lazy_row.clone();
        Rc::new(move || {
            if syncing.get() {
                return;
            }
            let (width, height) = match res_row.selected() {
                1 => (1920, 1080),
                2 => (960, 540),
                _ => (1280, 720),
            };
            let fps = if fps_row.selected() == 1 { 60 } else { 30 };
            let background = match bg_row.selected() {
                1 => "chroma",
                2 => "transparent",
                _ => "studio",
            }
            .to_string();
            client.send(DaemonRequest::ConfigureCamera {
                width,
                height,
                fps,
                background,
                lazy_render: lazy_row.is_active(),
            });
        })
    };

    {
        let client = client.clone();
        let syncing = syncing_settings.clone();
        cam_enabled_row.connect_active_notify(move |r| {
            if !syncing.get() {
                client.send(DaemonRequest::SetCameraEnabled(r.is_active()));
            }
        });
    }
    {
        let f = send_camera_cfg.clone();
        res_row.connect_selected_notify(move |_| f());
    }
    {
        let f = send_camera_cfg.clone();
        fps_row.connect_selected_notify(move |_| f());
    }
    {
        let f = send_camera_cfg.clone();
        bg_row.connect_selected_notify(move |_| f());
    }
    {
        let f = send_camera_cfg.clone();
        lazy_row.connect_active_notify(move |_| f());
    }

    {
        let client = client.clone();
        let syncing = syncing_settings.clone();
        let state = state.clone();
        model_row.connect_selected_notify(move |r| {
            if syncing.get() {
                return;
            }
            let st = state.borrow();
            if let Some(m) = st.models.get(r.selected() as usize) {
                client.send(DaemonRequest::LoadModel(m.source.clone()));
            }
        });
    }
    {
        let client = client.clone();
        pick_model_btn.connect_clicked(move |_| client.send(DaemonRequest::PickModel));
    }

    let send_tracking = {
        let client = client.clone();
        let syncing = syncing_settings.clone();
        let state = state.clone();
        let face_row = face_row.clone();
        let mic_row = mic_row.clone();
        let mic_gain_row = mic_gain_row.clone();
        let vmc_row = vmc_row.clone();
        let idle_row = idle_row.clone();
        Rc::new(move || {
            if syncing.get() {
                return;
            }
            let st = state.borrow();
            let base = st
                .status
                .as_ref()
                .map(|s| s.tracking.config.clone())
                .unwrap_or_default();
            client.send(DaemonRequest::ConfigureTracking(TrackingConfig {
                mic_enabled: mic_row.is_active(),
                mic_gain: mic_gain_row.value() as f32,
                vmc_enabled: vmc_row.is_active(),
                camera_portal_enabled: face_row.is_active(),
                idle_enabled: idle_row.is_active(),
                ..base
            }));
        })
    };
    {
        let f = send_tracking.clone();
        face_row.connect_active_notify(move |_| f());
    }
    {
        let f = send_tracking.clone();
        mic_row.connect_active_notify(move |_| f());
    }
    {
        let f = send_tracking.clone();
        mic_gain_row.connect_value_notify(move |_| f());
    }
    {
        let f = send_tracking.clone();
        vmc_row.connect_active_notify(move |_| f());
    }
    {
        let f = send_tracking.clone();
        idle_row.connect_active_notify(move |_| f());
    }
    {
        let client = client.clone();
        let syncing = syncing_settings.clone();
        cam_dev_row.connect_apply(move |r| {
            if !syncing.get() {
                client.send(DaemonRequest::SetTrackingCamera(r.text().to_string()));
            }
        });
    }
    {
        let client = client.clone();
        let syncing = syncing_settings.clone();
        debug_row.connect_active_notify(move |r| {
            if !syncing.get() {
                client.send(DaemonRequest::SetDebugOverlay(r.is_active()));
            }
        });
    }

    let send_pose = {
        let client = client.clone();
        let syncing = syncing_settings.clone();
        let state = state.clone();
        let zoom_row = zoom_row.clone();
        let freeze_row = freeze_row.clone();
        Rc::new(move || {
            if syncing.get() {
                return;
            }
            let st = state.borrow();
            let mut pose = st
                .status
                .as_ref()
                .map(|s| s.pose.clone())
                .unwrap_or_else(PoseOverride::default);
            pose.zoom = zoom_row.value() as f32;
            pose.frozen = freeze_row.is_active();
            client.send(DaemonRequest::SetPose(pose));
        })
    };
    {
        let f = send_pose.clone();
        zoom_row.connect_value_notify(move |_| f());
    }
    {
        let f = send_pose.clone();
        freeze_row.connect_active_notify(move |_| f());
    }
    {
        let client = client.clone();
        reset_pose_btn.connect_clicked(move |_| client.send(DaemonRequest::ResetPose));
    }
    {
        let client = client.clone();
        reset_cal_btn.connect_clicked(move |_| client.send(DaemonRequest::ResetCalibration));
    }
    {
        let client = client.clone();
        reset_nn_btn.connect_clicked(move |_| client.send(DaemonRequest::ResetTrainedModels));
    }

    // Cleanup on close
    {
        let client = client.clone();
        let preview = preview.clone();
        let state = state.clone();
        window.connect_close_request(move |_| {
            let st = state.borrow();
            if st.calibration.active {
                client.send(DaemonRequest::CancelCalibration);
            }
            if st.training.phase == "capture" {
                client.send(DaemonRequest::CancelTraining);
            }
            preview.borrow_mut().stop();
            glib::Propagation::Proceed
        });
    }

    // 33ms PipeWire texture refresh timer
    let last_frame_seq = Rc::new(Cell::new(0u64));
    {
        let preview = preview.clone();
        let cal_picture = cal_picture.clone();
        let tr_picture = tr_picture.clone();
        let last_seq = last_frame_seq.clone();
        glib::timeout_add_local(std::time::Duration::from_millis(33), move || {
            if let Some((w, h, rgba, seq)) = preview.borrow().take_if_newer(last_seq.get()) {
                last_seq.set(seq);
                let bytes = glib::Bytes::from_owned(rgba);
                let tex = gdk::MemoryTexture::new(
                    w as i32,
                    h as i32,
                    gdk::MemoryFormat::R8g8b8a8,
                    &bytes,
                    (w * 4) as usize,
                );
                cal_picture.set_paintable(Some(&tex));
                tr_picture.set_paintable(Some(&tex));
            }
            glib::ControlFlow::Continue
        });
    }

    // 140ms D-Bus response drain + fast poll timer
    let resp_rx = Rc::new(RefCell::new(resp_rx));
    let poll_tick = Rc::new(Cell::new(0u32));
    let last_preview_live = Rc::new(Cell::new(false));
    {
        let client = client.clone();
        let preview = preview.clone();
        let last_preview_live = last_preview_live.clone();
        let syncing = syncing_settings.clone();
        let resp_rx = resp_rx.clone();
        let state = state.clone();
        let conn_badge = conn_badge.clone();
        let cal_status_pill = cal_status_pill.clone();
        let cal_segments = cal_segments.clone();
        let cal_title = cal_title.clone();
        let cal_badge = cal_badge.clone();
        let cal_instruction = cal_instruction.clone();
        let cal_hold_bar = cal_hold_bar.clone();
        let cal_checklist_box = cal_checklist_box.clone();
        let cal_back_btn = cal_back_btn.clone();
        let cal_skip_btn = cal_skip_btn.clone();
        let cal_next_btn = cal_next_btn.clone();
        let tr_status_pill = tr_status_pill.clone();
        let tr_title = tr_title.clone();
        let tr_badge = tr_badge.clone();
        let tr_instruction = tr_instruction.clone();
        let tr_progress_bar = tr_progress_bar.clone();
        let tr_metrics_label = tr_metrics_label.clone();
        let tr_list_box = tr_list_box.clone();
        let tr_start_cap_btn = tr_start_cap_btn.clone();
        let tr_record_btn = tr_record_btn.clone();
        let tr_redo_btn = tr_redo_btn.clone();
        let tr_prev_btn = tr_prev_btn.clone();
        let tr_next_btn = tr_next_btn.clone();
        let tr_run_btn = tr_run_btn.clone();
        let tr_cancel_btn = tr_cancel_btn.clone();
        let tr_reset_btn = tr_reset_btn.clone();
        let cam_enabled_row = cam_enabled_row.clone();
        let res_row = res_row.clone();
        let fps_row = fps_row.clone();
        let bg_row = bg_row.clone();
        let lazy_row = lazy_row.clone();
        let model_list = model_list.clone();
        let model_row = model_row.clone();
        let face_row = face_row.clone();
        let cam_dev_row = cam_dev_row.clone();
        let mic_row = mic_row.clone();
        let mic_gain_row = mic_gain_row.clone();
        let vmc_row = vmc_row.clone();
        let idle_row = idle_row.clone();
        let debug_row = debug_row.clone();
        let zoom_row = zoom_row.clone();
        let freeze_row = freeze_row.clone();
        let cal_status_row = cal_status_row.clone();
        let nn_status_row = nn_status_row.clone();

        glib::timeout_add_local(std::time::Duration::from_millis(140), move || {
            let mut got_update = false;
            let mut models_updated = false;
            loop {
                let msg = match resp_rx.borrow().try_recv() {
                    Ok(m) => m,
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => return glib::ControlFlow::Break,
                };
                match msg {
                    DaemonResponse::Snapshot {
                        status,
                        models,
                        calibration,
                        training,
                    } => {
                        let mut st = state.borrow_mut();
                        st.status = Some(status);
                        st.models = models;
                        st.calibration = calibration;
                        st.training = training;
                        got_update = true;
                        models_updated = true;
                        conn_badge.set_label("Connected");
                        conn_badge.add_css_class("status-pill-ok");
                    }
                    DaemonResponse::Poll {
                        status,
                        calibration,
                        training,
                    } => {
                        let mut st = state.borrow_mut();
                        st.status = Some(status);
                        st.calibration = calibration;
                        st.training = training;
                        got_update = true;
                        conn_badge.set_label("Connected");
                        conn_badge.add_css_class("status-pill-ok");
                    }
                    DaemonResponse::Status(status) => {
                        state.borrow_mut().status = Some(status);
                        got_update = true;
                    }
                    DaemonResponse::Calibration(cal) => {
                        state.borrow_mut().calibration = cal;
                        got_update = true;
                    }
                    DaemonResponse::Training(tr) => {
                        state.borrow_mut().training = tr;
                        got_update = true;
                    }
                    DaemonResponse::Error(_err) => {
                        conn_badge.set_label("Daemon offline");
                        conn_badge.remove_css_class("status-pill-ok");
                        cal_status_pill.set_label("Daemon offline");
                    }
                }
            }

            let preview_live = preview.borrow().is_live();
            if preview_live != last_preview_live.get() {
                last_preview_live.set(preview_live);
                got_update = true;
            }

            if got_update {
                let (cal_snap, tr_snap, status_snap, models_snap) = {
                    let st = state.borrow();
                    (
                        st.calibration.clone(),
                        st.training.clone(),
                        st.status.clone(),
                        st.models.clone(),
                    )
                };
                render_calibration_ui(
                    &cal_snap,
                    status_snap.as_ref(),
                    preview_live,
                    &cal_status_pill,
                    &cal_segments,
                    &cal_title,
                    &cal_badge,
                    &cal_instruction,
                    &cal_hold_bar,
                    &cal_checklist_box,
                    &cal_back_btn,
                    &cal_skip_btn,
                    &cal_next_btn,
                );
                render_training_ui(
                    &tr_snap,
                    preview_live,
                    &tr_status_pill,
                    &tr_title,
                    &tr_badge,
                    &tr_instruction,
                    &tr_progress_bar,
                    &tr_metrics_label,
                    &tr_list_box,
                    &tr_start_cap_btn,
                    &tr_record_btn,
                    &tr_redo_btn,
                    &tr_prev_btn,
                    &tr_next_btn,
                    &tr_run_btn,
                    &tr_cancel_btn,
                    &tr_reset_btn,
                );
                if let Some(ref status) = status_snap {
                    syncing.set(true);
                    sync_settings_ui(
                        status,
                        &models_snap,
                        models_updated,
                        &cam_enabled_row,
                        &res_row,
                        &fps_row,
                        &bg_row,
                        &lazy_row,
                        &model_list,
                        &model_row,
                        &face_row,
                        &cam_dev_row,
                        &mic_row,
                        &mic_gain_row,
                        &vmc_row,
                        &idle_row,
                        &debug_row,
                        &zoom_row,
                        &freeze_row,
                        &cal_status_row,
                        &nn_status_row,
                    );
                    syncing.set(false);
                }
            }

            let t = poll_tick.get().wrapping_add(1);
            poll_tick.set(t);
            let fast_needed = {
                let st = state.borrow();
                st.calibration.active
                    || st.training.phase == "capture"
                    || st.training.phase == "training"
            };
            if fast_needed || t % 10 == 0 {
                client.send(DaemonRequest::PollFast);
            }
            glib::ControlFlow::Continue
        });
    }

    stack.set_visible_child_name(initial_tab);
    client.send(DaemonRequest::RefreshAll);
    if initial_tab == "calibrate" {
        client.send(DaemonRequest::StartCalibration);
    }

    window.present();
}

fn make_preview_picture() -> gtk::Picture {
    let pic = gtk::Picture::new();
    pic.set_content_fit(gtk::ContentFit::Contain);
    pic.set_can_shrink(true);
    pic.set_hexpand(true);
    pic.set_vexpand(true);
    pic
}

fn make_preview_stage(pic: &gtk::Picture, badge: &gtk::Label) -> gtk::Overlay {
    let frame = gtk::Box::new(gtk::Orientation::Vertical, 0);
    frame.add_css_class("studio-stage");
    frame.set_overflow(gtk::Overflow::Hidden);
    frame.set_size_request(480, 360);
    frame.set_hexpand(true);
    frame.set_vexpand(true);
    frame.append(pic);

    badge.set_halign(gtk::Align::End);
    badge.set_valign(gtk::Align::Start);
    badge.set_ellipsize(gtk::pango::EllipsizeMode::End);
    badge.set_max_width_chars(30);
    badge.set_margin_top(14);
    badge.set_margin_end(14);

    let overlay = gtk::Overlay::new();
    overlay.set_hexpand(true);
    overlay.set_vexpand(true);
    overlay.set_child(Some(&frame));
    overlay.add_overlay(badge);
    overlay
}

#[allow(clippy::too_many_arguments)]
fn render_calibration_ui(
    cal: &CalibrationState,
    status: Option<&DaemonStatus>,
    preview_live: bool,
    status_pill: &gtk::Label,
    segments: &[gtk::ProgressBar],
    title: &gtk::Label,
    badge: &gtk::Label,
    instruction: &gtk::Label,
    hold_bar: &gtk::ProgressBar,
    checklist_box: &gtk::Box,
    back_btn: &gtk::Button,
    skip_btn: &gtk::Button,
    next_btn: &gtk::Button,
) {
    let face_ok = cal.face_detected || status.is_some_and(|s| s.tracking.face_detected);
    if !preview_live {
        status_pill.set_label("Virtual camera reconnecting…");
        status_pill.remove_css_class("status-pill-ok");
    } else if face_ok {
        if cal.hands_detected > 0 {
            status_pill.set_label(&format!(
                "Face · {} {}",
                cal.hands_detected,
                if cal.hands_detected == 1 { "hand" } else { "hands" }
            ));
        } else {
            status_pill.set_label("Face tracked");
        }
        status_pill.add_css_class("status-pill-ok");
    } else {
        status_pill.set_label("No face detected");
        status_pill.remove_css_class("status-pill-ok");
    }

    let total_steps = cal.total_steps.max(1);
    for (i, pb) in segments.iter().enumerate() {
        let idx = i as u32;
        pb.set_visible(idx < total_steps);
        if cal.completed || (cal.active && idx < cal.step_index) {
            pb.set_fraction(1.0);
            pb.add_css_class("segment-done");
        } else if cal.active && idx == cal.step_index {
            pb.set_fraction((cal.step_progress as f64).clamp(0.08, 1.0));
            pb.remove_css_class("segment-done");
        } else {
            pb.set_fraction(0.0);
            pb.remove_css_class("segment-done");
        }
    }

    clear_box(checklist_box);

    if cal.completed {
        title.set_label(if cal.step_title.is_empty() {
            "Calibration saved"
        } else {
            &cal.step_title
        });
        badge.set_label("Done");
        instruction.set_label(if cal.instruction.is_empty() {
            "Personal 3D face anatomy and neutral anchor are saved and active."
        } else {
            &cal.instruction
        });
        hold_bar.set_visible(false);
        back_btn.set_label("Reset");
        back_btn.set_visible(true);
        skip_btn.set_visible(false);
        next_btn.set_sensitive(true);
        next_btn.set_label("Recalibrate");
    } else if cal.active {
        let fitting = cal.step_id == "fitting";
        title.set_label(&cal.step_title);
        badge.set_label(&format!("{} / {}", cal.step_index + 1, total_steps));
        instruction.set_label(&cal.instruction);
        hold_bar.set_visible(true);
        hold_bar.set_fraction((cal.step_progress as f64).clamp(0.0, 1.0));
        for item in &cal.checklist {
            let row = gtk::Box::new(gtk::Orientation::Horizontal, 12);
            row.add_css_class("check-row");
            if item.done {
                row.add_css_class("check-row-done");
            }
            let dot = gtk::Label::new(Some(if item.done { "✓" } else { "" }));
            dot.add_css_class("check-dot");
            if item.done {
                dot.add_css_class("check-dot-done");
            }
            let lbl = gtk::Label::new(Some(&item.label));
            lbl.set_xalign(0.0);
            lbl.set_hexpand(true);
            row.append(&dot);
            row.append(&lbl);
            checklist_box.append(&row);
        }
        back_btn.set_label(if cal.step_index > 0 { "Back" } else { "Cancel" });
        back_btn.set_visible(!fitting);
        skip_btn.set_visible(!fitting);
        next_btn.set_sensitive(!fitting);
        next_btn.set_label(if fitting {
            "Fitting…"
        } else if cal.step_index + 1 >= total_steps {
            "Finish"
        } else {
            "Next"
        });
    } else {
        title.set_label("3D Face Calibration");
        badge.set_label(if cal.profile_saved { "Saved" } else { "Ready" });
        instruction.set_label(
            "2 quick steps (10s total): hold a relaxed face for 3s, then turn & smile for 7s so the 3D tracker fits your face.",
        );
        hold_bar.set_visible(false);
        back_btn.set_label("Reset");
        back_btn.set_visible(cal.profile_saved);
        skip_btn.set_visible(false);
        next_btn.set_sensitive(true);
        next_btn.set_label(if cal.profile_saved {
            "Recalibrate"
        } else {
            "Start Calibration"
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn render_training_ui(
    tr: &TrainingState,
    preview_live: bool,
    status_pill: &gtk::Label,
    title: &gtk::Label,
    badge: &gtk::Label,
    instruction: &gtk::Label,
    progress_bar: &gtk::ProgressBar,
    metrics_label: &gtk::Label,
    list_box: &gtk::Box,
    start_cap_btn: &gtk::Button,
    record_btn: &gtk::Button,
    redo_btn: &gtk::Button,
    prev_btn: &gtk::Button,
    next_btn: &gtk::Button,
    run_btn: &gtk::Button,
    cancel_btn: &gtk::Button,
    reset_btn: &gtk::Button,
) {
    status_pill.remove_css_class("status-pill-rec");
    status_pill.remove_css_class("status-pill-ok");

    clear_box(list_box);

    match tr.phase.as_str() {
        "capture" | "ready" => {
            if !preview_live {
                status_pill.set_label("Virtual camera reconnecting…");
            } else if tr.recording && tr.countdown_sec > 0.05 {
                status_pill.set_label(&format!("Get ready… {:.1}s", tr.countdown_sec));
                status_pill.add_css_class("status-pill-rec");
            } else if tr.recording {
                status_pill.set_label(&format!(
                    "● REC  {} / {}",
                    tr.current_captured, tr.current_target
                ));
                status_pill.add_css_class("status-pill-rec");
            } else if tr.face_detected {
                status_pill.set_label("Face ready — press Record");
                status_pill.add_css_class("status-pill-ok");
            } else {
                status_pill.set_label("No face detected");
            }

            title.set_label(&tr.emote_title);
            badge.set_label(&format!("{} / {}", tr.emote_index + 1, tr.total_emotes.max(1)));
            instruction.set_label(&tr.instruction);

            progress_bar.set_visible(true);
            progress_bar.set_fraction(
                (tr.current_captured as f64 / tr.current_target.max(1) as f64).clamp(0.0, 1.0),
            );
            metrics_label.set_visible(true);
            metrics_label.set_label(&format!(
                "Captured {} / {} frames for this emote ({} total)",
                tr.current_captured, tr.current_target, tr.total_captured
            ));

            for (i, e) in tr.emotes.iter().enumerate() {
                let row = gtk::Box::new(gtk::Orientation::Horizontal, 10);
                row.add_css_class("emote-row");
                if i as u32 == tr.emote_index {
                    row.add_css_class("emote-row-active");
                } else if e.captured >= e.target {
                    row.add_css_class("emote-row-done");
                }
                let name = gtk::Label::new(Some(&e.title));
                name.set_xalign(0.0);
                name.set_hexpand(true);
                let count = gtk::Label::new(Some(&format!("{} / {}", e.captured, e.target)));
                row.append(&name);
                row.append(&count);
                list_box.append(&row);
            }

            start_cap_btn.set_visible(false);
            record_btn.set_visible(true);
            record_btn.set_label(if tr.recording {
                "Stop Recording"
            } else {
                "Record (Space)"
            });
            run_btn.set_visible(tr.total_captured >= 24 && !tr.recording);
            run_btn.set_label("Train Now →");
            cancel_btn.set_visible(true);
            prev_btn.set_visible(tr.emote_index > 0);
            next_btn.set_visible(tr.emote_index + 1 < tr.total_emotes);
            redo_btn.set_visible(tr.current_captured > 0 && !tr.recording);
            reset_btn.set_visible(false);
        }
        "training" => {
            status_pill.set_label(&format!(
                "Training {}%",
                (tr.progress * 100.0).round() as u32
            ));
            status_pill.add_css_class("status-pill-ok");

            title.set_label(if tr.active_model_stage.is_empty() {
                "Training neural models…"
            } else {
                &tr.active_model_stage
            });
            badge.set_label(&format!("Epoch {} / {}", tr.epoch, tr.total_epochs.max(1)));
            instruction.set_label(
                "Training a custom eyes.onnx (blinks/winks/wide) CNN on your clips.",
            );
            progress_bar.set_visible(true);
            progress_bar.set_fraction((tr.progress as f64).clamp(0.02, 1.0));
            metrics_label.set_visible(true);
            metrics_label.set_label(&format!(
                "Loss: {:.4}   •   Val score: {:.0}%   •   Elapsed: {:.1}s",
                tr.train_loss,
                tr.val_metric * 100.0,
                tr.elapsed_sec
            ));

            start_cap_btn.set_visible(false);
            record_btn.set_visible(false);
            run_btn.set_visible(false);
            cancel_btn.set_visible(true);
            prev_btn.set_visible(false);
            next_btn.set_visible(false);
            redo_btn.set_visible(false);
            reset_btn.set_visible(false);
        }
        "done" => {
            status_pill.set_label("Personal models active");
            status_pill.add_css_class("status-pill-ok");

            title.set_label("Training complete");
            badge.set_label(&format!("{:.1}s", tr.elapsed_sec));
            instruction.set_label(
                "Your personal eyes.onnx model is saved and hot-loaded into waytuberd.",
            );
            progress_bar.set_visible(true);
            progress_bar.set_fraction(1.0);
            metrics_label.set_visible(false);

            append_model_cards(list_box, &tr.trained_models);

            start_cap_btn.set_visible(true);
            start_cap_btn.set_label("Record New Dataset");
            record_btn.set_visible(false);
            run_btn.set_visible(tr.has_saved_dataset);
            run_btn.set_label("Retrain");
            cancel_btn.set_visible(false);
            prev_btn.set_visible(false);
            next_btn.set_visible(false);
            redo_btn.set_visible(false);
            reset_btn.set_visible(!tr.trained_models.is_empty());
        }
        "error" => {
            status_pill.set_label("Training failed");
            status_pill.add_css_class("status-pill-rec");
            title.set_label("Training error");
            badge.set_label("Error");
            instruction.set_label(
                tr.error
                    .as_deref()
                    .unwrap_or("Could not train models on the current dataset."),
            );
            progress_bar.set_visible(false);
            metrics_label.set_visible(false);
            start_cap_btn.set_visible(true);
            start_cap_btn.set_label("Record Emotes");
            record_btn.set_visible(false);
            run_btn.set_visible(tr.has_saved_dataset);
            run_btn.set_label("Retry Training");
            cancel_btn.set_visible(false);
            prev_btn.set_visible(false);
            next_btn.set_visible(false);
            redo_btn.set_visible(false);
            reset_btn.set_visible(false);
        }
        _ => {
            if !tr.trained_models.is_empty() {
                status_pill.set_label("Personal models active");
                status_pill.add_css_class("status-pill-ok");
            } else {
                status_pill.set_label("Base tracker");
            }
            title.set_label("Train Personal Models");
            badge.set_label(if tr.trained_models.is_empty() {
                "Not trained"
            } else {
                "Active"
            });
            instruction.set_label(
                "Record 5 guided emotes (~20 seconds) to train a personal Sigrid-style eyes.onnx model locally.",
            );
            progress_bar.set_visible(false);
            metrics_label.set_visible(tr.total_captured > 0);
            if tr.total_captured > 0 {
                metrics_label.set_label(&format!(
                    "Saved dataset ready: {} recorded frames",
                    tr.total_captured
                ));
            }

            append_model_cards(list_box, &tr.trained_models);

            start_cap_btn.set_visible(true);
            start_cap_btn.set_label("Record Emotes & Train");
            record_btn.set_visible(false);
            run_btn.set_visible(tr.has_saved_dataset);
            run_btn.set_label("Retrain Saved");
            cancel_btn.set_visible(false);
            prev_btn.set_visible(false);
            next_btn.set_visible(false);
            redo_btn.set_visible(false);
            reset_btn.set_visible(!tr.trained_models.is_empty() || tr.total_captured > 0);
        }
    }
}

fn append_model_cards(container: &gtk::Box, models: &[waytuber_core::TrainedModelSummary]) {
    for m in models {
        let card = gtk::Box::new(gtk::Orientation::Vertical, 4);
        card.add_css_class("metric-card");
        let top = gtk::Box::new(gtk::Orientation::Horizontal, 8);
        let name = gtk::Label::new(Some(&m.name));
        name.set_xalign(0.0);
        name.set_hexpand(true);
        name.add_css_class("metric-title");
        let score = gtk::Label::new(Some(&m.score_label));
        score.add_css_class("step-badge");
        top.append(&name);
        top.append(&score);
        let detail = gtk::Label::new(Some(&format!("{} samples • {}", m.samples, m.onnx_path)));
        detail.set_xalign(0.0);
        detail.set_ellipsize(gtk::pango::EllipsizeMode::Middle);
        detail.add_css_class("metric-detail");
        card.append(&top);
        card.append(&detail);
        container.append(&card);
    }
}

#[allow(clippy::too_many_arguments)]
fn sync_settings_ui(
    st: &DaemonStatus,
    models: &[ModelEntry],
    models_updated: bool,
    cam_enabled_row: &adw::SwitchRow,
    res_row: &adw::ComboRow,
    fps_row: &adw::ComboRow,
    bg_row: &adw::ComboRow,
    lazy_row: &adw::SwitchRow,
    model_list: &gtk::StringList,
    model_row: &adw::ComboRow,
    face_row: &adw::SwitchRow,
    cam_dev_row: &adw::EntryRow,
    mic_row: &adw::SwitchRow,
    mic_gain_row: &adw::SpinRow,
    vmc_row: &adw::SwitchRow,
    idle_row: &adw::SwitchRow,
    debug_row: &adw::SwitchRow,
    zoom_row: &adw::SpinRow,
    freeze_row: &adw::SwitchRow,
    cal_status_row: &adw::ActionRow,
    nn_status_row: &adw::ActionRow,
) {
    if cam_enabled_row.is_active() != st.camera_enabled {
        cam_enabled_row.set_active(st.camera_enabled);
    }
    let res_idx = match (st.camera_config.width, st.camera_config.height) {
        (1920, 1080) => 1,
        (960, 540) => 2,
        _ => 0,
    };
    if res_row.selected() != res_idx {
        res_row.set_selected(res_idx);
    }
    let fps_idx = if st.camera_config.fps >= 50 { 1 } else { 0 };
    if fps_row.selected() != fps_idx {
        fps_row.set_selected(fps_idx);
    }
    let bg = st.camera_config.background;
    let bg_idx = if bg.a == 0 {
        2
    } else if bg.r == 0 && bg.g == 255 && bg.b == 0 {
        1
    } else {
        0
    };
    if bg_row.selected() != bg_idx {
        bg_row.set_selected(bg_idx);
    }
    if lazy_row.is_active() != st.camera_config.lazy_render {
        lazy_row.set_active(st.camera_config.lazy_render);
    }

    if models_updated {
        let cur_n = model_list.n_items();
        if cur_n > 0 {
            model_list.splice(0, cur_n, &[]);
        }
        let mut active_idx = 0u32;
        for (i, m) in models.iter().enumerate() {
            model_list.append(&m.name);
            if m.id == st.active_model.id {
                active_idx = i as u32;
            }
        }
        if !models.is_empty() {
            model_row.set_selected(active_idx);
        }
    }

    let tc = &st.tracking.config;
    if face_row.is_active() != tc.camera_portal_enabled {
        face_row.set_active(tc.camera_portal_enabled);
    }
    let dev = tc.camera_device.as_deref().unwrap_or("");
    if cam_dev_row.text().as_str() != dev && !cam_dev_row.has_focus() {
        cam_dev_row.set_text(dev);
    }
    if mic_row.is_active() != tc.mic_enabled {
        mic_row.set_active(tc.mic_enabled);
    }
    if (mic_gain_row.value() - tc.mic_gain as f64).abs() > 0.05 {
        mic_gain_row.set_value(tc.mic_gain as f64);
    }
    if vmc_row.is_active() != tc.vmc_enabled {
        vmc_row.set_active(tc.vmc_enabled);
    }
    if idle_row.is_active() != tc.idle_enabled {
        idle_row.set_active(tc.idle_enabled);
    }
    if debug_row.is_active() != tc.debug_overlay {
        debug_row.set_active(tc.debug_overlay);
    }
    if (zoom_row.value() - st.pose.zoom as f64).abs() > 0.01 {
        zoom_row.set_value(st.pose.zoom as f64);
    }
    if freeze_row.is_active() != st.pose.frozen {
        freeze_row.set_active(st.pose.frozen);
    }

    cal_status_row.set_subtitle(if st.tracking.calibrated {
        "Active (~/.config/waytuber/calibration.json)"
    } else {
        "Not calibrated yet"
    });
    nn_status_row.set_subtitle(
        if st.tracking.eyes_model_loaded {
            "Active: eyes.onnx"
        } else {
            "Not trained yet — open Train tab to record & train"
        },
    );
}

fn clear_box(b: &gtk::Box) {
    while let Some(child) = b.first_child() {
        b.remove(&child);
    }
}
