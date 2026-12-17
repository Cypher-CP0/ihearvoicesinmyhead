import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  ArrowsLeftRight,
  ArrowClockwise,
  CaretDown,
  ClosedCaptioning,
  DotsSixVertical,
  Headphones,
  Microphone,
  ShieldCheck,
  SpeakerHigh,
  Square,
  Waveform,
  X,
} from "@phosphor-icons/react";
import "./style.css";

type Device = { id: string; name: string; default: boolean };
type Devices = { microphones: Device[]; outputs: Device[] };
type Levels = [number, number];

declare global {
  interface Window {
    __TAURI__?: {
      core: {
        invoke: <T>(
          command: string,
          args?: Record<string, unknown>,
        ) => Promise<T>;
      };
      window: { getCurrentWindow: () => { close: () => Promise<void> } };
    };
  }
}

function invoke<T>(
  command: string,
  args?: Record<string, unknown>,
): Promise<T> {
  if (!window.__TAURI__)
    return Promise.reject("Open the Windows app to access audio devices.");
  return window.__TAURI__.core.invoke<T>(command, args);
}

const silent: Levels = [-80, -80];
const languages = ["English", "Japanese"];
function CaptionPreview({ japanese }: { japanese: boolean }) {
  const text = japanese
    ? ["こんにちは。声が聞こえますか？", "Yes, I can hear you clearly."]
    : ["Hi, can you hear me?", "はい、よく聞こえます。"];
  const close = () => window.__TAURI__?.window.getCurrentWindow().close();
  useEffect(() => {
    const escape = (e: KeyboardEvent) => {
      if (e.key === "Escape") void close();
    };
    window.addEventListener("keydown", escape);
    return () => window.removeEventListener("keydown", escape);
  }, []);
  return (
    <main className="preview">
      <header data-tauri-drag-region>
        <DotsSixVertical size={20} /> Sample subtitles
        <button onClick={close} aria-label="Close preview">
          <X size={18} />
        </button>
      </header>
      {text.map((phrase, i) => (
        <p key={phrase}>
          <span>{i ? "Other" : "You"}</span>
          <b lang={(i === 0) === japanese ? "ja" : "en"}>{phrase}</b>
        </p>
      ))}
    </main>
  );
}

function Meter({
  db,
  live,
  name,
}: {
  db: number;
  live: boolean;
  name: string;
}) {
  const count = Math.max(0, Math.ceil((db + 60) * 0.5));
  return (
    <div className="meter">
      <div
        role="meter"
        aria-label={name + " peak"}
        aria-valuenow={db}
        aria-valuemin={-80}
        aria-valuemax={0}
        aria-valuetext={live ? Math.round(db) + " dBFS" : "Idle"}
      >
        {Array.from({ length: 30 }, (_, i) => (
          <i key={i} className={i < count ? "on" : ""} />
        ))}
      </div>
      <output aria-live="off">
        {live && db > -80 ? Math.round(db) : "—"} dB
      </output>
    </div>
  );
}

function DeviceRow({
  mic,
  options,
  value,
  set,
  disabled,
  db,
  live,
}: {
  mic?: boolean;
  options: Device[];
  value: string;
  set: (v: string) => void;
  disabled: boolean;
  db: number;
  live: boolean;
}) {
  const name = mic ? "Microphone" : "Meeting playback";
  const Icon = mic ? Microphone : SpeakerHigh;
  return (
    <section className="row">
      <label htmlFor={name.replace(" ", "-")}>
        <Icon size={21} />
        {name}
      </label>
      <div className="field">
        <div className="select">
          <select
            id={name.replace(" ", "-")}
            disabled={disabled || !options.length}
            value={value}
            onChange={(e) => set(e.target.value)}
          >
            {!options.length && <option>No device found</option>}
            {options.map((d) => (
              <option value={d.id} key={d.id}>
                {d.name}
                {d.default ? " (default)" : ""}
              </option>
            ))}
          </select>
          <CaretDown size={15} />
        </div>
        <Meter name={name} db={db} live={live} />
      </div>
    </section>
  );
}

function App() {
  const [devices, setDevices] = useState<Devices>({
    microphones: [],
    outputs: [],
  });
  const [mic, setMic] = useState("");
  const [output, setOutput] = useState("");
  const [japanese, setJapanese] = useState(
    localStorage.getItem("speak") === "ja",
  );
  const [state, setState] = useState<
    "loading" | "idle" | "starting" | "live" | "stopping"
  >("loading");
  const [levels, setLevels] = useState<Levels>(silent);
  const [error, setError] = useState("");
  const [previewError, setPreviewError] = useState("");
  const live = state === "live";
  const locked = state !== "idle";

  async function refresh() {
    setState("loading");
    setError("");
    try {
      await invoke("stop_check");
      const found = await invoke<Devices>("list_devices");
      const choose = (list: Device[], existing: string) =>
        (
          list.find((d) => d.id === existing) ??
          list.find((d) => d.default) ??
          list[0]
        )?.id ?? "";
      setDevices(found);
      setMic(choose(found.microphones, mic));
      setOutput(choose(found.outputs, output));
      if (!found.microphones.length || !found.outputs.length) {
        setError("Connect a microphone and a playback device, then refresh.");
      }
    } catch (e) {
      setError(String(e));
    } finally {
      setState("idle");
    }
  }
  useEffect(() => {
    void refresh();
  }, []);
  useEffect(() => {
    if (!live) return;
    let closed = false;
    let timer: number;
    async function poll() {
      try {
        const next = await invoke<Levels>("read_levels");
        if (closed) return;
        setLevels(next);
        timer = window.setTimeout(poll, 70);
      } catch (e) {
        if (closed) return;
        setLevels(silent);
        setError(String(e));
        setState("idle");
      }
    }
    void poll();
    return () => {
      closed = true;
      clearTimeout(timer);
    };
  }, [live]);

  async function toggle() {
    setError("");
    setState(live ? "stopping" : "starting");
    try {
      if (live) await invoke("stop_check");
      else await invoke("start_check", { mic, output });
      setLevels(silent);
      setState(live ? "idle" : "live");
    } catch (e) {
      setState(live ? "live" : "idle");
      setError(String(e));
    }
  }
  function swap() {
    localStorage.setItem("speak", japanese ? "en" : "ja");
    setJapanese(!japanese);
  }

  return (
    <main className="setup">
      <header className="brand">
        <Waveform weight="bold" size={28} />
        Relay
        <span>
          <ShieldCheck size={17} />
          Local audio only
        </span>
      </header>
      <h1>Meeting setup</h1>
      <div className="languages">
        {["I speak", "They speak"].map((label, i) => (
          <label key={label}>
            {label}
            <div className="select">
              <select
                aria-label={label}
                value={languages[japanese ? 1 - i : i]}
                onChange={swap}
              >
                {languages.map((l) => (
                  <option key={l}>{l}</option>
                ))}
              </select>
              <CaretDown size={17} />
            </div>
          </label>
        ))}
        <button
          className="swap"
          title="Swap languages"
          aria-label="Swap languages"
          onClick={swap}
        >
          <ArrowsLeftRight size={20} />
        </button>
      </div>
      <div className="subhead">
        <h2>Audio sources</h2>
        <button disabled={locked} onClick={refresh}>
          <ArrowClockwise size={16} /> Refresh
        </button>
      </div>
      <div className="sources">
        <DeviceRow
          mic
          options={devices.microphones}
          value={mic}
          set={setMic}
          disabled={locked}
          live={live}
          db={levels[0]}
        />
        <DeviceRow
          options={devices.outputs}
          value={output}
          set={setOutput}
          disabled={locked}
          live={live}
          db={levels[1]}
        />
      </div>
      {error ? (
        <p role="alert">{error}</p>
      ) : (
        <p className="hint">
          <Headphones size={18} />
          {live
            ? "Speak, then play a sound. Each source should move its own meter."
            : "Use headphones. Playback includes all apps on the selected device."}
        </p>
      )}
      <footer>
        <button
          className="secondary"
          onClick={async () => {
            setPreviewError("");
            try {
              await invoke("preview", { japanese });
            } catch (e) {
              setPreviewError(String(e));
            }
          }}
        >
          <ClosedCaptioning size={21} />
          Preview subtitles
        </button>
        <button
          className="primary"
          disabled={!live && (locked || !mic || !output)}
          onClick={toggle}
        >
          {live ? <Square weight="fill" size={15} /> : <Waveform size={21} />}
          {
            {
              loading: "Finding devices…",
              idle: "Start audio check",
              starting: "Starting…",
              live: "Stop audio check",
              stopping: "Stopping…",
            }[state]
          }
        </button>
      </footer>
      {previewError && <p role="alert">{previewError}</p>}
      <aside>
        Subtitles use sample text. The audio check measures levels only.
      </aside>
    </main>
  );
}
createRoot(document.getElementById("root")!).render(
  location.hash ? (
    <CaptionPreview japanese={location.hash === "#ja"} />
  ) : (
    <App />
  ),
);
