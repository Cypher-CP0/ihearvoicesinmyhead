//! Small, thread-confined wrapper around the Vosk 0.3.45 C API.
use libloading::os::windows::{
    LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32, Library,
};
use std::{
    ffi::{CStr, CString, c_char, c_void},
    path::{Path, PathBuf},
    sync::OnceLock,
};

type Handle = *mut c_void;
type ReadText = unsafe extern "C" fn(Handle) -> *const c_char;

struct Api {
    model: unsafe extern "C" fn(*const c_char) -> Handle,
    free_model: unsafe extern "C" fn(Handle),
    new: unsafe extern "C" fn(Handle, f32) -> Handle,
    free: unsafe extern "C" fn(Handle),
    accept: unsafe extern "C" fn(Handle, *const i16, i32) -> i32,
    partial: ReadText,
    result: ReadText,
    _library: Library,
}

fn assets() -> Result<PathBuf, String> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let folder = exe.with_file_name("speech");
    if folder.is_dir() {
        return Ok(folder);
    }
    #[cfg(debug_assertions)]
    {
        let dev = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("speech");
        if dev.is_dir() {
            return Ok(dev);
        }
    }
    Err("Speech files missing. Keep the speech folder beside Relay.exe.".into())
}

impl Api {
    fn load(folder: &Path) -> Result<Self, libloading::Error> {
        // SAFETY: resolve the pinned C exports from the app's full DLL path only.
        // Keep the library loaded for the lifetime of every function pointer.
        unsafe {
            let lib = Library::load_with_flags(
                folder.join("vosk").join("libvosk.dll"),
                LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32,
            )?;
            let log = lib.get::<unsafe extern "C" fn(i32)>(c"vosk_set_log_level")?;
            log(-1);
            Ok(Self {
                model: *lib.get(c"vosk_model_new")?,
                free_model: *lib.get(c"vosk_model_free")?,
                new: *lib.get(c"vosk_recognizer_new")?,
                free: *lib.get(c"vosk_recognizer_free")?,
                accept: *lib.get(c"vosk_recognizer_accept_waveform_s")?,
                partial: *lib.get(c"vosk_recognizer_partial_result")?,
                result: *lib.get(c"vosk_recognizer_result")?,
                _library: lib,
            })
        }
    }
}

pub struct Recognizer {
    api: &'static Api,
    handle: Handle,
}

impl Recognizer {
    pub fn new(japanese: bool) -> Result<Self, String> {
        Self::from_folder(&assets()?, japanese)
    }

    fn from_folder(folder: &Path, japanese: bool) -> Result<Self, String> {
        static API: OnceLock<Result<Api, String>> = OnceLock::new();
        let api = API
            .get_or_init(|| {
                Api::load(folder).map_err(|e| {
                    format!(
                        "Cannot load the speech engine. Check the speech folder and restart. {e:?}"
                    )
                })
            })
            .as_ref()
            .map_err(Clone::clone)?;
        let name = if japanese {
            "vosk-model-small-ja-0.22"
        } else {
            "vosk-model-small-en-us-0.15"
        };
        let path = CString::new(folder.join(name).to_string_lossy().as_bytes())
            .map_err(|e| e.to_string())?;
        // SAFETY: Vosk takes its own model reference on successful recognizer creation.
        unsafe {
            let model = (api.model)(path.as_ptr());
            if model.is_null() {
                return Err(format!("Cannot load {name}. Check the speech folder."));
            }
            let handle = (api.new)(model, 16000.0);
            (api.free_model)(model);
            if handle.is_null() {
                return Err("Could not start speech recognition.".into());
            }
            Ok(Self { api, handle })
        }
    }

    pub fn feed(&mut self, pcm: &[i16]) -> Result<Option<String>, String> {
        // SAFETY: the slice is valid for this call and we parse the borrowed JSON
        // before another recognizer call can invalidate it.
        unsafe {
            let done = (self.api.accept)(self.handle, pcm.as_ptr(), pcm.len() as i32);
            let (read, key) = match done {
                0 => (self.api.partial, "partial"),
                1 => (self.api.result, "text"),
                _ => return Err("Speech processing stopped. Restart live subtitles.".into()),
            };
            let text = read(self.handle);
            if text.is_null() {
                return Err("The speech engine returned no result.".into());
            }
            let json: serde_json::Value = serde_json::from_slice(CStr::from_ptr(text).to_bytes())
                .map_err(|e| e.to_string())?;
            Ok(json[key]
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(String::from))
        }
    }
}

impl Drop for Recognizer {
    fn drop(&mut self) {
        // SAFETY: this is the unique owner of the non-null recognizer.
        unsafe { (self.api.free)(self.handle) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires installed models and RELAY_TEST_PCM with 16 kHz mono English PCM"]
    fn recognize_speech() {
        let root = std::env::var_os("RELAY_TEST_MODELS")
            .map(PathBuf::from)
            .unwrap_or_else(|| assets().unwrap());
        let mut english = Recognizer::from_folder(&root, false).unwrap();
        let mut japanese = Recognizer::from_folder(&root, true).unwrap();
        let bytes = std::fs::read(std::env::var("RELAY_TEST_PCM").unwrap()).unwrap();
        let mut pcm: Vec<i16> = bytes
            .chunks_exact(2)
            .map(|s| i16::from_le_bytes([s[0], s[1]]))
            .collect();
        pcm.extend([0; 16000]);
        let mut words = std::collections::HashSet::new();
        for frame in pcm.chunks(1600) {
            if let Some(s) = english.feed(frame).unwrap() {
                words.insert(s);
            }
            assert!(japanese.feed(&[0; 1600]).unwrap().is_none());
        }
        assert!(words.len() >= 2, "Expected changing speech results");
        println!("{} distinct caption updates", words.len());
    }
}
