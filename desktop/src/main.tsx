import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { ArrowsLeftRightIcon as ArrowsLeftRight } from "@phosphor-icons/react/dist/csr/ArrowsLeftRight";
import { ArrowClockwiseIcon as ArrowClockwise } from "@phosphor-icons/react/dist/csr/ArrowClockwise";
import { CaretDownIcon as CaretDown } from "@phosphor-icons/react/dist/csr/CaretDown";
import { ClosedCaptioningIcon as ClosedCaptioning } from "@phosphor-icons/react/dist/csr/ClosedCaptioning";
import { DotsSixVerticalIcon as DotsSixVertical } from "@phosphor-icons/react/dist/csr/DotsSixVertical";
import { HeadphonesIcon as Headphones } from "@phosphor-icons/react/dist/csr/Headphones";
import { MicrophoneIcon as Microphone } from "@phosphor-icons/react/dist/csr/Microphone";
import { ShieldCheckIcon as ShieldCheck } from "@phosphor-icons/react/dist/csr/ShieldCheck";
import { SpeakerHighIcon as SpeakerHigh } from "@phosphor-icons/react/dist/csr/SpeakerHigh";
import { SquareIcon as Square } from "@phosphor-icons/react/dist/csr/Square";
import { WaveformIcon as Waveform } from "@phosphor-icons/react/dist/csr/Waveform";
import { XIcon as X } from "@phosphor-icons/react/dist/csr/X";
import "./style.css";

type Device = {
  id: string;
  name: string;
  default: boolean;
  cable: boolean;
  standard: boolean;
};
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
function Captions() {
  const [lines, setLines] = useState(["", ""]);
  const [translations, setTranslations] = useState(["", ""]);
  const [japanese, setJapanese] = useState(false);
  const [error, setError] = useState("");
  const [meeting, setMeeting] = useState(false);
  const [samLocal, setSamLocal] = useState(false);
  const [listening, setListening] = useState(false);
  const [speaking, setSpeaking] = useState(false);
  const [generating, setGenerating] = useState(false);
  const [warning, setWarning] = useState("");
  const close = () => window.__TAURI__?.window.getCurrentWindow().close();
  useEffect(() => {
    let closed = false;
    let timer: number;
    const escape = (e: KeyboardEvent) => {
      if (e.key === "Escape") void close();
    };
    window.addEventListener("keydown", escape);
    async function next() {
      try {
        const status = await invoke<{
          phase: string;
          cable_db: number | null;
          sam_local: boolean;
          speaking: boolean;
          generating: boolean;
          warning: string | null;
          captions: string[];
          translations: string[];
          japanese: boolean;
        } | null>("read_captions");
        if (closed) return;
        if (!status || status.phase === "finished") return;
        setMeeting(status.cable_db != null);
        setSamLocal(status.sam_local);
        setListening(status.phase === "listening");
        setSpeaking(status.speaking);
        setGenerating(status.generating);
        setWarning(status.warning || "");
        setLines(status.captions);
        setTranslations(status.translations);
        setJapanese(status.japanese);
        timer = window.setTimeout(next, 115);
      } catch (e) {
        if (!closed) setError(String(e));
      }
    }
    void next();
    return () => {
      closed = true;
      clearTimeout(timer);
      window.removeEventListener("keydown", escape);
    };
  }, []);
  return (
    <main className="preview">
      <header data-tauri-drag-region>
        <DotsSixVertical size={20} />
        {samLocal && listening && !warning && "AWS SAM local · "}
        {warning ||
          (listening
            ? speaking
              ? meeting
                ? "Sending translation to CABLE Output…"
                : "Speaking your translation…"
              : generating
                ? "Generating translated speech…"
                : meeting
                  ? "Meeting mode   ·   CABLE Output   ·   English ↔ 日本語"
                  : "Live translation   ·   English ↔ 日本語"
            : "Loading speech and translation models…")}
        <button onClick={close} aria-label="Stop translation">
          <X size={18} />
        </button>
      </header>
      {error ? (
        <p role="alert">{error}</p>
      ) : (
        lines.map((line, i) => {
          const ja = i === 0 ? japanese : !japanese;
          return (
            <p key={i}>
              <span>
                {i ? "Other" : "You"}
                <small>{ja ? "JA → EN" : "EN → JA"}</small>
              </span>
              {line ? (
                <b aria-live="polite" key={line}>
                  {translations[i] ? (
                    <>
                      <strong lang={ja ? "en" : "ja"}>{translations[i]}</strong>
                      <small lang={ja ? "ja" : "en"}>{line}</small>
                    </>
                  ) : (
                    <strong lang={ja ? "ja" : "en"}>{line}</strong>
                  )}
                </b>
              ) : (
                <b className="waiting">
                  {!listening
                    ? "…"
                    : i
                      ? "Waiting for meeting audio…"
                      : "Speak naturally. Captions appear as you talk."}
                </b>
              )}
            </p>
          );
        })
      )}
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

type Mode = "cable" | "translated" | "original" | "captions";
type Status = {
  phase:
    | "loading"
    | "recording"
    | "translating"
    | "playing"
    | "listening"
    | "finished";
  levels: Levels;
  cable_db: number | null;
  seconds: number;
  speaking: boolean;
  generating: boolean;
  warning: string | null;
  captions: string[];
  translations: string[];
};
const starting: Status = {
  phase: "loading",
  levels: silent,
  cable_db: null,
  seconds: 4,
  speaking: false,
  generating: false,
  warning: null,
  captions: [],
  translations: [],
};

function App() {
  const [devices, setDevices] = useState<Devices>({
    microphones: [],
    outputs: [],
  });
  const [mic, setMic] = useState("");
  const [output, setOutput] = useState("");
  const [model, setModel] = useState(
    localStorage.getItem("voiceModel") === "openvoice" ? "openvoice" : "qwen",
  );
  const cloud = model === "qwenaws";
  const sam = model === "qwensam";
  const [route, setRoute] = useState("preview");
  const [verified, setVerified] = useState(false);
  const meeting = route === "meeting";
  const microphones = devices.microphones.filter((d) => !d.cable);
  const outputs = devices.outputs.filter((d) => !d.cable);
  const send = devices.outputs.find((d) => d.standard);
  const receive = devices.microphones.find((d) => d.standard);
  const playback = outputs.find((d) => d.id === output);
  const cableDefault = devices.outputs.some((d) => d.cable && d.default);
  const separate = !meeting && route !== "preview" && route !== "off";
  const destinationMissing =
    separate && (route === output || !outputs.some((d) => d.id === route));
  const [japanese, setJapanese] = useState(
    localStorage.getItem("speak") === "ja",
  );
  const [mode, setMode] = useState<Mode | null>(null);
  const [busy, setBusy] = useState(true);
  const [status, setStatus] = useState<Status>(starting);
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");
  const [result, setResult] = useState<Status | null>(null);
  const targetLanguage = languages[japanese ? 0 : 1];
  const testing = mode === "translated" || mode === "original";
  const live = !!mode;
  const locked = live || busy;

  async function refresh() {
    setBusy(true);
    setVerified(false);
    setError("");
    setMessage("");
    setResult(null);
    try {
      await invoke("stop_session");
      const found = await invoke<Devices>("list_devices");
      const choose = (list: Device[], existing: string) =>
        (
          list.find((d) => d.id === existing) ??
          list.find((d) => d.default) ??
          list[0]
        )?.id ?? "";
      setDevices(found);
      setMic(
        choose(
          found.microphones.filter((d) => !d.cable),
          mic,
        ),
      );
      setOutput(
        choose(
          found.outputs.filter((d) => !d.cable),
          output,
        ),
      );
      if (
        !found.microphones.some((d) => !d.cable) ||
        !found.outputs.some((d) => !d.cable)
      )
        setError("Connect a microphone and a playback device, then refresh.");
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  }
  useEffect(() => {
    void refresh();
  }, []);

  async function stop() {
    setBusy(true);
    setMode(null);
    setStatus(starting);
    try {
      await invoke("stop_session");
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  }
  useEffect(() => {
    if (!mode) return;
    let closed = false;
    let timer: number;
    async function poll() {
      try {
        const next = await invoke<Status | null>("read_status");
        if (closed) return;
        if (!next || next.phase === "finished") {
          if (next && mode === "cable") {
            setVerified(true);
            setMessage(
              "Cable verified. Select CABLE Output as the microphone in your call.",
            );
          }
          if (next && mode === "translated") {
            setResult(next);
            setMessage(targetLanguage + " replay finished.");
          }
          if (next && mode === "original")
            setMessage(
              "Playback finished. If you heard nothing, check your output device and volume.",
            );
          await stop();
          return;
        }
        setStatus(next);
        timer = window.setTimeout(poll, 80);
      } catch (e) {
        if (closed) return;
        setError(String(e));
        await stop();
      }
    }
    void poll();
    return () => {
      closed = true;
      clearTimeout(timer);
    };
  }, [mode]);

  async function start(target: Mode) {
    setBusy(true);
    setError("");
    setMessage("");
    setResult(null);
    setStatus(starting);
    if (target === "cable") setVerified(false);
    try {
      const useCable = meeting && (target === "captions" || target === "cable");
      if (useCable && (!send || !receive))
        throw "Refresh to find both ends of VB-CABLE.";
      await invoke("start_session", {
        mic,
        output,
        japanese,
        mode: target,
        model: target === "captions" && route === "off" && !cloud && !sam ? "openvoice" : model,
        voice: useCable
          ? { kind: "meeting", device: send!.id, microphone: receive!.id }
          : target !== "captions"
            ? { kind: "off" }
            : separate
              ? { kind: "output", device: route }
              : { kind: route },
      });
      setMode(target);
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  }

  const levels = status.levels;
  const ready = !!mic && !!output && !busy;
  const guidance = meeting
    ? "Check the cable before joining. The test plays two tones into the virtual mic."
    : route === "preview"
      ? model !== "openvoice"
        ? "Use headphones. Qwen reads your translation as captions appear."
        : "Use headphones. Your translated voice plays in phrases."
      : route === "off"
        ? "Live captions only. The mic test still plays a voice preview."
        : "Custom output sends translated speech to the selected device only.";
  const idleHint = cloud
    ? "Live mode sends both transcripts to AWS Lambda. Get consent first. Mic tests stay local."
    : message || guidance;
  const hint = !mode
    ? idleHint
    : {
        loading:
          mode === "cable"
            ? "Checking the signal from CABLE Input to CABLE Output…"
            : testing
              ? "Opening your microphone…"
              : "Loading English and Japanese speech and translation models…",
        recording:
          "Speak now. Recording for " +
          status.seconds +
          (status.seconds === 1 ? " more second." : " more seconds."),
        translating:
          "Translating into " +
          targetLanguage +
          (model !== "openvoice"
            ? " and generating speech with Qwen3-TTS…"
            : " and preparing the voice locally…"),
        playing:
          mode === "translated"
            ? "Playing the " + targetLanguage + " translation…"
            : "Playing your original microphone recording…",
        listening:
          status.warning ||
          (status.speaking
            ? meeting
              ? "Sending your translation to the meeting microphone…"
              : separate
                ? "Sending translated speech to the selected output only…"
                : "Playing your translation. Incoming captions pause during preview."
            : status.generating
              ? "Generating translated speech with " +
                (model !== "openvoice" ? "Qwen3-TTS…" : "OpenVoice…")
              : route === "off"
                ? "Listening to both sources. Captions only."
                : meeting
                  ? "Live · Your translated voice goes only to CABLE Output."
                  : "Listening to both sources. You can keep speaking."),
        finished: "Finishing…",
      }[status.phase];
  const replay =
    mode === "translated" && status.phase === "playing" ? status : result;
  function swap() {
    setMessage("");
    setResult(null);
    localStorage.setItem("speak", japanese ? "en" : "ja");
    setJapanese(!japanese);
  }

  function changeRoute(value: string) {
    setRoute(value);
    setMessage("");
    setResult(null);
    setError("");
  }
  const checking = mode === "cable";
  const missingCable = meeting && (!send || !receive);
  const blocked =
    destinationMissing || missingCable || (meeting && cableDefault);
  return (
    <main className={meeting ? "setup meeting" : "setup"}>
      <header className="brand">
        <Waveform weight="bold" size={28} />
        Relay
        <span>
          <ShieldCheck size={17} />
          {sam ? "AWS SAM local" : cloud && !testing ? "AWS text · Local audio" : "Local processing"}
        </span>
      </header>
      <div className="mode-row">
        <h1>Meeting setup</h1>
        <div
          className="modes"
          role="group"
          aria-label="Translation destination"
        >
          <button
            disabled={locked}
            aria-pressed={route === "preview"}
            onClick={() => changeRoute("preview")}
          >
            Local preview
          </button>
          <button
            disabled={locked}
            aria-pressed={meeting}
            onClick={() => changeRoute("meeting")}
          >
            Meeting
          </button>
        </div>
      </div>
      <div className="languages">
        {["I speak", "They speak"].map((label, i) => (
          <label key={label}>
            {label}
            <div className="select">
              <select
                disabled={locked}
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
          disabled={locked}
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
          options={microphones}
          value={mic}
          set={setMic}
          disabled={locked}
          live={live}
          db={levels[0]}
        />
        <DeviceRow
          options={outputs}
          value={output}
          set={setOutput}
          disabled={locked}
          live={live}
          db={levels[1]}
        />
        <section className="row voice-row">
          <label htmlFor="voice-model">
            <Waveform size={21} />
            Voice model
          </label>
          <div className="voice-options">
            <div className="select">
              <select
                id="voice-model"
                disabled={locked}
                value={model}
                onChange={(e) => {
                  setModel(e.target.value);
                  if (["qwen", "openvoice"].includes(e.target.value))
                    localStorage.setItem("voiceModel", e.target.value);
                  setMessage("");
                  setError("");
                  setResult(null);
                }}
              >
                <option value="qwen">Qwen3-TTS</option>
                <option value="openvoice">OpenVoice</option>
                <option value="qwensam">Qwen3 + SAM local</option>
                <option value="qwenaws">Qwen3 + AWS text</option>
              </select>
              <CaretDown size={15} />
            </div>
            <div className="select">
              <select
                id="live-voice"
                aria-label="My live voice"
                disabled={locked}
                value={route}
                onChange={(e) => changeRoute(e.target.value)}
              >
                <option value="preview">Preview in {targetLanguage}</option>
                <option value="meeting">{targetLanguage} → VB-CABLE</option>
                <option value="off">Captions only</option>
                {destinationMissing && (
                  <option value={route} disabled>
                    Choose a separate output
                  </option>
                )}
                <optgroup label="Send translated voice only to">
                  {outputs
                    .filter((d) => d.id !== output)
                    .map((d) => (
                      <option key={d.id} value={d.id}>
                        Only to {d.name}
                      </option>
                    ))}
                </optgroup>
              </select>
              <CaretDown size={15} />
            </div>
          </div>
        </section>
      </div>
      {meeting && (
        <section className="call" aria-label="Meeting app audio settings">
          <div className="call-head">
            <h2>In Meet, Zoom or Teams</h2>
            {mode === "captions" ? (
              <span>Virtual mic</span>
            ) : (
              <button
                className="check"
                disabled={locked || !!blocked}
                onClick={() => start("cable")}
              >
                {verified && <ShieldCheck size={16} />}
                {checking
                  ? "Checking…"
                  : verified
                    ? "Verified · Retest"
                    : "Check cable"}
              </button>
            )}
          </div>
          <div className="call-devices">
            <div>
              <span>Microphone</span>
              <strong title={receive?.name}>
                {receive?.name || "CABLE Output"}
              </strong>
            </div>
            <div>
              <span>Speakers</span>
              <strong title={playback?.name}>
                {playback?.name || "Your headphones"}
              </strong>
            </div>
          </div>
          {mode === "captions" && (
            <Meter
              db={status.cable_db ?? -80}
              live={status.phase === "listening"}
              name="Virtual microphone"
            />
          )}
        </section>
      )}
      {error || blocked ? (
        <p role="alert">
          {error ||
            (missingCable
              ? "Install VB-CABLE, then refresh to find CABLE Input and CABLE Output."
              : meeting && cableDefault
                ? "Windows is sending system audio to the cable. Set headphones as the default output and refresh."
                : "Voice destination unavailable. Choose a separate voice output or preview.")}
        </p>
      ) : (
        <p className="hint" role="status">
          <Headphones size={18} />
          {hint}
        </p>
      )}
      <footer>
        <button
          className="secondary"
          disabled={!ready || mode === "captions" || checking}
          onClick={() => (testing ? stop() : start("translated"))}
        >
          {testing ? (
            <Square weight="fill" size={15} />
          ) : (
            <Waveform size={21} />
          )}
          {testing ? "Stop test" : "Test mic → " + targetLanguage}
        </button>
        <button
          className="primary"
          disabled={
            busy ||
            (mode !== "captions" &&
              (!ready || testing || checking || !!blocked))
          }
          onClick={() => (mode === "captions" ? stop() : start("captions"))}
        >
          {mode === "captions" ? (
            <Square weight="fill" size={15} />
          ) : (
            <ClosedCaptioning size={21} />
          )}
          {mode === "captions"
            ? "Stop translation"
            : meeting
              ? "Start meeting mode"
              : "Start live translation"}
        </button>
      </footer>
      {replay && (
        <div className="replay" aria-live="polite">
          <strong lang={japanese ? "en" : "ja"}>
            {replay.translations[0]}
          </strong>
          <span lang={japanese ? "ja" : "en"}>{replay.captions[0]}</span>
        </div>
      )}
      <aside>
        {meeting && !testing ? (
          "Use headphones. Tell participants your voice is translated. The mic test plays locally."
        ) : mode === "captions" ? (
          "Voice matching uses only your microphone and resets when you stop."
        ) : testing ? (
          mode === "original" ? (
            "Original mic check"
          ) : (
            "Translated mic test · " +
            (japanese ? "Japanese → English" : "English → Japanese")
          )
        ) : (
          <>
            The mic test previews your matched voice.{" "}
            <button disabled={!ready} onClick={() => start("original")}>
              Test original voice instead
            </button>
          </>
        )}
      </aside>
    </main>
  );
}
createRoot(document.getElementById("root")!).render(
  location.hash === "#captions" ? <Captions /> : <App />,
);
