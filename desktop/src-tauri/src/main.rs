#![cfg_attr(not(test), windows_subsystem = "windows")]
mod audio;
mod meeting;
mod pcm;
mod session;
mod speech;

use std::sync::Mutex;
use tauri::{Manager, State, WebviewUrl, WebviewWindowBuilder};

type Active = Mutex<Option<session::Session>>;

#[tauri::command]
async fn list_devices() -> Result<audio::Devices, String> {
    audio::devices()
}

#[tauri::command]
async fn start_session(
    app: tauri::AppHandle,
    active: State<'_, Active>,
    mic: String,
    output: String,
    mode: session::Mode,
    voice: session::VoiceRoute,
    japanese: bool,
    model: speech::VoiceModel,
) -> Result<(), String> {
    {
        let mut slot = active.lock().map_err(|_| "Restart Relay to reset audio.")?;
        if slot.is_some() {
            return Err("Audio is already running.".into());
        }
        *slot = Some(session::Session::start(
            mic, output, mode, japanese, voice, model,
        )?);
    }
    if mode == session::Mode::Captions {
        let result = WebviewWindowBuilder::new(
            &app,
            "preview",
            WebviewUrl::App("index.html#captions".into()),
        )
        .title("Relay — Live translation")
        .inner_size(690.0, 284.0)
        .min_inner_size(440.0, 220.0)
        .center()
        .decorations(false)
        .always_on_top(true)
        .build();
        if let Err(e) = result {
            *active.lock().map_err(|_| "Restart Relay to reset audio.")? = None;
            return Err(e.to_string());
        }
    }
    Ok(())
}

#[tauri::command]
async fn read_status(active: State<'_, Active>) -> Result<Option<session::Status>, String> {
    let slot = active.lock().map_err(|_| "Restart Relay to reset audio.")?;
    slot.as_ref().map(|session| session.snapshot()).transpose()
}

#[tauri::command]
async fn read_captions(active: State<'_, Active>) -> Result<Option<session::Status>, String> {
    let slot = active.lock().map_err(|_| "Restart Relay to reset audio.")?;
    slot.as_ref().map(|session| session.captions()).transpose()
}

#[tauri::command]
async fn stop_session(app: tauri::AppHandle, active: State<'_, Active>) -> Result<(), String> {
    *active.lock().map_err(|_| "Restart Relay to reset audio.")? = None;
    if let Some(window) = app.get_webview_window("preview") {
        window.destroy().map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn main() {
    tauri::Builder::default()
        .manage(Active::default())
        .on_window_event(|window, event| {
            if matches!(event, tauri::WindowEvent::Destroyed) {
                if let Ok(mut slot) = window.state::<Active>().lock() {
                    *slot = None;
                }
                if window.label() == "main"
                    && let Some(preview) = window.get_webview_window("preview")
                {
                    let _ = preview.close();
                }
            }
        })
        .invoke_handler(tauri::generate_handler![
            list_devices,
            start_session,
            read_status,
            read_captions,
            stop_session
        ])
        .run(tauri::generate_context!())
        .expect("Unable to launch Relay");
}
