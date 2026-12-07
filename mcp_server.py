"""Applio MCP server.

Runs in the same Python environment and process space as Applio so MCP tools
reuse the project's real inference/training pipelines and its on-disk models.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import threading
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("APPLIO_ROOT", str(ROOT))
# Match app.py's default config location so UI and MCP mutate the same file.
os.environ.setdefault("APPLIO_CONFIG_FILE", str(ROOT / "assets" / "config.json"))
from rvc.lib.user_config import config_path, get_logs_dir

CONFIG_PATH = config_path()
AUDIO_DIR = ROOT / "assets" / "audios"
LOGS_DIR = Path(get_logs_dir()).resolve()
WEIGHTS_DIR = LOGS_DIR
_lock = threading.RLock()

mcp = FastMCP(
    "Applio",
    instructions=(
        "Control the local Applio voice conversion and model-training backend. "
        "Use list_models/list_audio_files to discover local assets before running "
        "inference. Audio and model paths must be readable by the Applio host."
    ),
)


def _core():
    # Import lazily: MCP discovery should not initialize the GPU until a tool runs.
    import core
    return core


def _path(value: str | os.PathLike[str], *, must_exist: bool = True) -> Path:
    if not value:
        raise ValueError("A non-empty filesystem path is required.")
    path = Path(value).expanduser().resolve()
    allowed = [ROOT.resolve()]
    if "LOGS_DIR" in globals():
        allowed.append(Path(LOGS_DIR).resolve())
    extra = os.getenv("APPLIO_ALLOWED_PATHS", "")
    allowed.extend(Path(p).expanduser().resolve() for p in extra.split(os.pathsep) if p)
    if not any(path == base or base in path.parents for base in allowed):
        raise ValueError(
            f"Path is outside Applio workspace and APPLIO_ALLOWED_PATHS: {path}"
        )
    if must_exist and not path.exists():
        raise FileNotFoundError(str(path))
    return path


def _safe_name(name: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._ -]{0,79}", name or ""):
        raise ValueError("Invalid model name. Use up to 80 letters, digits, spaces, dots, _ or -.")
    return name


def _model_files() -> list[dict[str, Any]]:
    roots = [LOGS_DIR, ROOT / "assets" / "weights"]
    found: list[dict[str, Any]] = []
    for base in roots:
        if not base.exists():
            continue
        for p in base.rglob("*"):
            if p.is_file() and p.suffix.lower() in {".pth", ".onnx", ".index"}:
                try:
                    found.append({
                        "name": p.name,
                        "path": str(p.resolve()),
                        "type": p.suffix.lower().lstrip("."),
                        "size_bytes": p.stat().st_size,
                    })
                except OSError:
                    continue
    return sorted(found, key=lambda x: (x["type"], x["name"].lower()))


@mcp.tool()
def applio_status() -> dict[str, Any]:
    """Return Applio version, runtime paths, and basic GPU availability."""
    core = _core()
    result: dict[str, Any] = {
        "version": getattr(core, "VERSION", "unknown"),
        "root": str(ROOT),
        "config_exists": CONFIG_PATH.exists(),
        "logs_dir": str(LOGS_DIR),
        "models_found": len(_model_files()),
    }
    try:
        import torch
        result["torch_version"] = torch.__version__
        result["cuda_available"] = torch.cuda.is_available()
        result["gpu_devices"] = [
            torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
        ] if torch.cuda.is_available() else []
        result["mps_available"] = bool(
            getattr(torch.backends, "mps", None)
            and torch.backends.mps.is_available()
        )
    except Exception as exc:
        result["hardware_error"] = str(exc)
    return result


@mcp.tool()
def list_models(model_type: str = "all") -> list[dict[str, Any]]:
    """List installed .pth/.onnx voice models and .index retrieval files."""
    if model_type not in {"all", "pth", "onnx", "index"}:
        raise ValueError("model_type must be all, pth, onnx, or index.")
    return [m for m in _model_files() if model_type == "all" or m["type"] == model_type]


@mcp.tool()
def list_audio_files(directory: str = "assets/audios", recursive: bool = True) -> list[dict[str, Any]]:
    """List audio assets in a workspace directory (WAV, MP3, FLAC, OGG, M4A)."""
    base = _path(directory)
    if not base.is_dir():
        raise NotADirectoryError(str(base))
    extensions = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"}
    iterator = base.rglob("*") if recursive else base.iterdir()
    items = []
    for p in iterator:
        if p.is_file() and p.suffix.lower() in extensions:
            items.append({"name": p.name, "path": str(p.resolve()), "size_bytes": p.stat().st_size})
    return sorted(items, key=lambda x: x["name"].lower())


@mcp.tool()
def convert_voice(
    input_path: str,
    model_path: str,
    output_path: str,
    index_path: str = "",
    pitch: int = 0,
    index_rate: float = 0.3,
    volume_envelope: float = 1.0,
    protect: float = 0.33,
    f0_method: str = "rmvpe",
    f0_autotune: bool = False,
    f0_autotune_strength: float = 1.0,
    proposed_pitch: bool = False,
    proposed_pitch_threshold: float = 155.0,
    export_format: str = "WAV",
    embedder_model: str = "contentvec",
    embedder_model_custom: str = "",
    formant_shifting: bool = False,
    formant_qfrency: float = 1.0,
    formant_timbre: float = 1.0,
    sid: int = 0,
    inference_engine: str = "",
    onnx_precision: str = "auto",
    cleanup_mode: str = "off",
    cleanup_strength: float = 12,
) -> dict[str, str]:
    """Convert one audio file with an installed RVC .pth/.onnx model."""
    src, model, out = _path(input_path), _path(model_path), _path(output_path, must_exist=False)
    idx = _path(index_path) if index_path else ""
    custom = _path(embedder_model_custom) if embedder_model_custom else None
    if model.suffix.lower() not in {".pth", ".onnx"}:
        raise ValueError("model_path must point to a .pth or .onnx model.")
    if idx and Path(idx).suffix.lower() != ".index":
        raise ValueError("index_path must point to a .index file.")
    if not -24 <= pitch <= 24 or not 0 <= index_rate <= 1 or not 0 <= protect <= 0.5:
        raise ValueError("pitch/index_rate/protect are outside Applio's supported ranges.")
    out.parent.mkdir(parents=True, exist_ok=True)
    with _lock:
        message, generated = _core().run_infer_script(
            pitch, index_rate, volume_envelope, protect, f0_method,
            str(src), str(out), str(model), str(idx), f0_autotune,
            f0_autotune_strength, proposed_pitch, proposed_pitch_threshold,
            export_format, embedder_model, str(custom) if custom else None,
            formant_shifting, formant_qfrency, formant_timbre, sid,
            inference_engine or None, onnx_precision, cleanup_mode, cleanup_strength,
        )
    return {"message": message, "output_path": str(Path(generated).resolve())}


@mcp.tool()
def batch_convert(
    input_directory: str,
    model_path: str,
    output_directory: str,
    index_path: str = "",
    pitch: int = 0,
    index_rate: float = 0.3,
    volume_envelope: float = 1.0,
    protect: float = 0.33,
    f0_method: str = "rmvpe",
    f0_autotune: bool = False,
    f0_autotune_strength: float = 1.0,
    proposed_pitch: bool = False,
    proposed_pitch_threshold: float = 155.0,
    export_format: str = "WAV",
    embedder_model: str = "contentvec",
    embedder_model_custom: str = "",
    formant_shifting: bool = False,
    formant_qfrency: float = 1.0,
    formant_timbre: float = 1.0,
    sid: int = 0,
    inference_engine: str = "",
    onnx_precision: str = "auto",
    cleanup_mode: str = "off",
    cleanup_strength: float = 12,
) -> str:
    """Batch-convert all supported audio files in a directory."""
    src, model, out = _path(input_directory), _path(model_path), _path(output_directory, must_exist=False)
    if not src.is_dir():
        raise NotADirectoryError(str(src))
    if model.suffix.lower() not in {".pth", ".onnx"}:
        raise ValueError("model_path must point to a .pth or .onnx model.")
    idx = _path(index_path) if index_path else ""
    custom = _path(embedder_model_custom) if embedder_model_custom else None
    out.mkdir(parents=True, exist_ok=True)
    with _lock:
        return _core().run_batch_infer_script(
            pitch, index_rate, volume_envelope, protect, f0_method,
            str(src), str(out), str(model), str(idx), f0_autotune,
            f0_autotune_strength, proposed_pitch, proposed_pitch_threshold,
            export_format, embedder_model, str(custom) if custom else None,
            formant_shifting, formant_qfrency, formant_timbre, sid,
            inference_engine or None, onnx_precision, cleanup_mode, cleanup_strength,
        )


@mcp.tool()
def synthesize_speech(
    text: str,
    output_path: str,
    voice: str = "en-US-AnaNeural",
    rate: int = 0,
    model_path: str = "",
    index_path: str = "",
    input_text_file: str = "",
    export_format: str = "WAV",
    pitch: int = 0,
    index_rate: float = 0.3,
    volume_envelope: float = 1.0,
    protect: float = 0.33,
    f0_method: str = "rmvpe",
    f0_autotune: bool = False,
    f0_autotune_strength: float = 1.0,
    proposed_pitch: bool = False,
    proposed_pitch_threshold: float = 155.0,
    embedder_model: str = "contentvec",
    embedder_model_custom: str = "",
    sid: int = 0,
    formant_shifting: bool = False,
    formant_qfrency: float = 1.0,
    formant_timbre: float = 1.0,
    cleanup_mode: str = "off",
    cleanup_strength: float = 12,
) -> dict[str, str]:
    """Generate speech using Applio TTS and optionally convert it with an RVC model."""
    if not text and not input_text_file:
        raise ValueError("Provide text or input_text_file.")
    if not -100 <= rate <= 100:
        raise ValueError("rate must be between -100 and 100.")
    text_file = _path(input_text_file) if input_text_file else ""
    model = _path(model_path) if model_path else ""
    index = _path(index_path) if index_path else ""
    out = _path(output_path, must_exist=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    tts_out = out.with_name(out.stem + ".tts.wav")
    with _lock:
        message, generated = _core().run_tts_script(
            str(text_file), text, voice, rate, pitch, index_rate, volume_envelope,
            protect, f0_method, str(tts_out), str(out), str(model), str(index),
            f0_autotune, f0_autotune_strength, proposed_pitch,
            proposed_pitch_threshold, export_format, embedder_model,
            embedder_model_custom or None, sid, formant_shifting,
            formant_qfrency, formant_timbre, cleanup_mode, cleanup_strength,
        )
    return {"message": message, "output_path": str(Path(generated).resolve())}


@mcp.tool()
def preprocess_dataset(
    model_name: str,
    dataset_path: str,
    sample_rate: int = 40000,
    cpu_cores: int = 4,
    cut_preprocess: str = "Automatic",
    process_effects: bool = False,
    chunk_len: float = 3.0,
    overlap_len: float = 0.3,
    normalization_mode: str = "none",
) -> str:
    """Run Applio's dataset preprocessing stage for a training project."""
    name, dataset = _safe_name(model_name), _path(dataset_path)
    if not dataset.is_dir():
        raise NotADirectoryError(str(dataset))
    if sample_rate not in {32000, 40000, 48000}:
        raise ValueError("sample_rate must be 32000, 40000, or 48000.")
    if cpu_cores < 1 or cpu_cores > 64:
        raise ValueError("cpu_cores must be between 1 and 64.")
    with _lock:
        return _core().run_preprocess_script(
            name, str(dataset), sample_rate, cpu_cores, cut_preprocess,
            process_effects, chunk_len, overlap_len, normalization_mode,
        )


@mcp.tool()
def extract_features(
    model_name: str,
    f0_method: str = "rmvpe",
    cpu_cores: int = 4,
    gpu: int = 0,
    sample_rate: int = 40000,
    embedder_model: str = "contentvec",
    embedder_model_custom: str = "",
    include_mutes: int = 2,
) -> str:
    """Extract pitch and speaker features after dataset preprocessing."""
    name = _safe_name(model_name)
    custom = _path(embedder_model_custom) if embedder_model_custom else None
    with _lock:
        return _core().run_extract_script(
            name, f0_method, cpu_cores, gpu, sample_rate,
            embedder_model, str(custom) if custom else None, include_mutes,
        )


@mcp.tool()
def train_voice_model(
    model_name: str,
    total_epoch: int = 200,
    save_every_epoch: int = 10,
    sample_rate: int = 40000,
    batch_size: int = 8,
    gpu: int = 0,
    pretrained: bool = True,
    save_only_latest: bool = False,
    save_every_weights: bool = True,
    cleanup: bool = True,
    index_algorithm: str = "Auto",
    cache_data_in_gpu: bool = False,
    custom_pretrained: bool = False,
    g_pretrained_path: str = "",
    d_pretrained_path: str = "",
    vocoder: str = "HiFi-GAN",
    checkpointing: bool = False,
) -> str:
    """Train an RVC voice model from a preprocessed and feature-extracted dataset."""
    name = _safe_name(model_name)
    if total_epoch < 1 or save_every_epoch < 1 or batch_size < 1:
        raise ValueError("Epoch and batch settings must be positive.")
    g = _path(g_pretrained_path) if g_pretrained_path else None
    d = _path(d_pretrained_path) if d_pretrained_path else None
    with _lock:
        return _core().run_train_script(
            name, save_every_epoch, save_only_latest, save_every_weights,
            total_epoch, sample_rate, batch_size, gpu, pretrained, cleanup,
            index_algorithm, cache_data_in_gpu, custom_pretrained,
            str(g) if g else None, str(d) if d else None, vocoder,
            checkpointing, False,
        )


@mcp.tool()
def build_model_index(model_name: str, algorithm: str = "Auto") -> str:
    """Build/rebuild the retrieval index for a trained model."""
    with _lock:
        return _core().run_index_script(_safe_name(model_name), algorithm)


@mcp.tool()
def download_voice_model(url: str) -> str:
    """Download a model from a URL supported by Applio's model downloader."""
    if not url.startswith(("https://", "http://")):
        raise ValueError("Only HTTP(S) model URLs are accepted.")
    with _lock:
        return _core().run_download_script(url)


@mcp.tool()
def inspect_model(model_path: str) -> dict[str, Any]:
    """Read metadata from an installed .pth voice model."""
    path = _path(model_path)
    if path.suffix.lower() != ".pth":
        raise ValueError("Model information is available for .pth files.")
    return _core().run_model_information_script(str(path))


@mcp.tool()
def export_model_onnx(
    model_path: str, output_path: str = "", half_precision: bool = False, device: str = "cpu"
) -> Any:
    """Export a .pth model to ONNX using Applio's exporter."""
    source = _path(model_path)
    output = _path(output_path, must_exist=False) if output_path else ""
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
    with _lock:
        return _core().run_model_onnx_export_script(
            str(source), str(output), half_precision, device
        )


@mcp.tool()
def blend_voice_models(
    model_name: str, first_model_path: str, second_model_path: str, first_model_ratio: float = 0.5
) -> dict[str, str]:
    """Blend two compatible .pth voice models; ratio 1 uses model one, 0 uses model two."""
    if not 0 <= first_model_ratio <= 1:
        raise ValueError("first_model_ratio must be between 0 and 1.")
    a, b = _path(first_model_path), _path(second_model_path)
    if a.suffix.lower() != ".pth" or b.suffix.lower() != ".pth":
        raise ValueError("Both source models must be .pth files.")
    with _lock:
        message, result = _core().run_model_blender_script(
            _safe_name(model_name), str(a), str(b), first_model_ratio
        )
    return {"message": message, "model_path": str(Path(result).resolve()) if result else ""}


@mcp.tool()
def analyze_audio(input_path: str, plot_path: str = "") -> dict[str, Any]:
    """Analyze an audio file and save the analysis plot."""
    source = _path(input_path)
    plot = _path(plot_path, must_exist=False) if plot_path else LOGS_DIR / "audio_analysis.png"
    plot.parent.mkdir(parents=True, exist_ok=True)
    with _lock:
        info, generated_plot = _core().run_audio_analyzer_script(str(source), str(plot))
    return {"analysis": info, "plot_path": str(Path(generated_plot).resolve())}


@mcp.tool()
def get_applio_settings() -> dict[str, Any]:
    """Read the active Applio config.json shared with the web frontend."""
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"Applio config not initialized: {CONFIG_PATH}")
    with _lock:
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


@mcp.tool()
def update_applio_settings(updates: dict[str, Any]) -> dict[str, Any]:
    """Patch config.json without discarding existing frontend settings."""
    if not isinstance(updates, dict) or not updates:
        raise ValueError("updates must be a non-empty JSON object.")
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"Applio config not initialized: {CONFIG_PATH}")
    with _lock:
        config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        config.update(updates)
        temp = CONFIG_PATH.with_suffix(".json.tmp")
        temp.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temp.replace(CONFIG_PATH)
        return config


@mcp.tool()
def list_training_projects() -> list[dict[str, Any]]:
    """List Applio training folders and their current preprocessing artifacts."""
    if not LOGS_DIR.exists():
        return []
    result = []
    for folder in sorted((p for p in LOGS_DIR.iterdir() if p.is_dir()), key=lambda p: p.name.lower()):
        result.append({
            "name": folder.name,
            "path": str(folder.resolve()),
            "preprocessed": (folder / "sliced_audios").exists() or (folder / "0_gt_wavs").exists(),
            "features_extracted": (folder / "3_feature256").exists() or (folder / "3_feature768").exists(),
            "checkpoints": len(list(folder.glob("*.pth"))),
            "indexes": len(list(folder.glob("*.index"))),
        })
    return result


@mcp.tool()
def start_tensorboard() -> str:
    """Start Applio's TensorBoard service using its native launcher."""
    with _lock:
        return str(_core().run_tensorboard_script() or "TensorBoard launch requested.")


@mcp.tool()
def read_training_log(model_name: str, max_lines: int = 100) -> dict[str, Any]:
    """Read the latest text log files for a training project."""
    name = _safe_name(model_name)
    if not 1 <= max_lines <= 1000:
        raise ValueError("max_lines must be between 1 and 1000.")
    folder = _path(LOGS_DIR / name)
    files = sorted(
        (p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in {".log", ".txt"}),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return {
        "files": [
            {"path": str(p.resolve()), "content": p.read_text(encoding="utf-8", errors="replace").splitlines()[-max_lines:]}
            for p in files[:10]
        ]
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Applio MCP server")
    parser.add_argument("--transport", choices=("stdio", "streamable-http"), default=os.getenv("APPLIO_MCP_TRANSPORT", "stdio"))
    parser.add_argument("--host", default=os.getenv("APPLIO_MCP_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("APPLIO_MCP_PORT", "8000")))
    args = parser.parse_args()
    if args.transport == "streamable-http":
        mcp.settings.host = args.host
        mcp.settings.port = args.port
    mcp.run(transport=args.transport)


if __name__ == "__main__":
    main()
