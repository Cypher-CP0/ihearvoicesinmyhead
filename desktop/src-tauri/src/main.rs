#![cfg_attr(not(test), windows_subsystem = "windows")]
mod audio;

use std::sync::Mutex;
use tauri::{Manager, State, WebviewUrl, WebviewWindowBuilder};

type Active = Mutex<Option<audio::Check>>;

#[tauri::command]
async fn list_devices() -> Result<audio::Devices, String> {
    audio::devices()
}

#[tauri::command]
async fn start_check(active: State<'_, Active>, mic: String, output: String) -> Result<(), String> {
    let mut slot = active
        .lock()
        .map_err(|_| "Restart the app to reset audio.")?;
    if slot.is_some() {
        return Err("An audio check is already running.".into());
    }
    *slot = Some(audio::Check::start(&mic, &output)?);
    Ok(())
}

#[tauri::command]
async fn read_levels(active: State<'_, Active>) -> Result<[f32; 2], String> {
    let mut slot = active
        .lock()
        .map_err(|_| "Restart the app to reset audio.")?;
    let result = slot.as_ref().ok_or("Audio check ended.")?.levels();
    if result.is_err() {
        *slot = None;
    }
    result
}

#[tauri::command]
async fn stop_check(active: State<'_, Active>) -> Result<(), String> {
    *active
        .lock()
        .map_err(|_| "Restart the app to reset audio.")? = None;
    Ok(())
}

#[tauri::command]
async fn preview(app: tauri::AppHandle, japanese: bool) -> Result<(), String> {
    if let Some(previous) = app.get_webview_window("preview") {
        previous.destroy().map_err(|e| e.to_string())?;
    }
    let path = if japanese {
        "index.html#ja"
    } else {
        "index.html#en"
    };
    WebviewWindowBuilder::new(&app, "preview", WebviewUrl::App(path.into()))
        .title("Relay — Sample subtitles")
        .inner_size(540.0, 160.0)
        .center()
        .decorations(false)
        .resizable(false)
        .always_on_top(true)
        .build()
        .map_err(|e| e.to_string())?;
    Ok(())
}

fn main() {
    tauri::Builder::default()
        .manage(Active::default())
        .on_window_event(|window, event| {
            if window.label() == "main" && matches!(event, tauri::WindowEvent::Destroyed) {
                if let Ok(mut slot) = window.state::<Active>().lock() {
                    *slot = None;
                }
                if let Some(preview) = window.get_webview_window("preview") {
                    let _ = preview.close();
                }
            }
        })
        .invoke_handler(tauri::generate_handler![
            list_devices,
            start_check,
            read_levels,
            stop_check,
            preview
        ])
        .run(tauri::generate_context!())
        .expect("Unable to launch Relay");
}
