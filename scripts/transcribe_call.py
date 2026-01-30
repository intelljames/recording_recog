#!/usr/bin/env python3
import argparse
import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


_AUTOMODEL_CACHE: Dict[str, Any] = {}


@dataclass
class AudioInfo:
    channels: int
    sample_rate: int


SUPPORTED_EXTS = {".wav", ".mp3", ".aac", ".m4a", ".flac", ".ogg", ".opus"}


def run(cmd: List[str]) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(
            cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
    except subprocess.CalledProcessError as e:
        stderr = (e.stderr or "").strip()
        stdout = (e.stdout or "").strip()
        msg = f"Command failed ({e.returncode}): {' '.join(cmd)}"
        if stdout:
            msg += f"\n--- stdout ---\n{stdout}"
        if stderr:
            msg += f"\n--- stderr ---\n{stderr}"
        raise RuntimeError(msg) from e


def ffprobe_audio_info(input_path: Path) -> AudioInfo:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=channels,sample_rate",
        "-of",
        "json",
        str(input_path),
    ]
    p = run(cmd)
    data = json.loads(p.stdout)
    streams = data.get("streams") or []
    if not streams:
        raise RuntimeError(f"No audio streams found: {input_path}")
    s0 = streams[0]
    channels = int(s0.get("channels") or 0)
    sample_rate = int(s0.get("sample_rate") or 0)
    if channels <= 0 or sample_rate <= 0:
        raise RuntimeError(f"Bad ffprobe audio info: {data}")
    return AudioInfo(channels=channels, sample_rate=sample_rate)


def ffmpeg_to_wav_mono_16k(input_path: Path, out_wav: Path) -> None:
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-ar",
        "16000",
        "-ac",
        "1",
        "-vn",
        str(out_wav),
    ]
    run(cmd)


def ffmpeg_split_stereo_to_mono_16k(
    input_path: Path, out_wav_ch0: Path, out_wav_ch1: Path
) -> None:
    out_wav_ch0.parent.mkdir(parents=True, exist_ok=True)

    # Some ffmpeg builds (e.g. homebrew) don't support -map_channel.
    # Use pan filter to extract each channel.
    cmd0 = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-map",
        "0:a:0",
        "-af",
        "pan=mono|c0=c0",
        "-ar",
        "16000",
        "-ac",
        "1",
        "-vn",
        str(out_wav_ch0),
    ]
    cmd1 = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-map",
        "0:a:0",
        "-af",
        "pan=mono|c0=c1",
        "-ar",
        "16000",
        "-ac",
        "1",
        "-vn",
        str(out_wav_ch1),
    ]
    run(cmd0)
    run(cmd1)


def ms_to_ts(ms: int) -> str:
    if ms < 0:
        ms = 0
    s = ms / 1000.0
    m = int(s // 60)
    ss = s - m * 60
    return f"{m:02d}:{ss:06.3f}"


def ms_to_vtt(ms: int) -> str:
    if ms < 0:
        ms = 0
    total_s, msec = divmod(ms, 1000)
    h, rem = divmod(total_s, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}.{msec:03d}"


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def safe_stem(name: str) -> str:
    # Keep most characters (including CJK), just normalize whitespace and separators.
    s = name.strip().replace(" ", "_")
    s = s.replace(os.sep, "_")
    if os.altsep:
        s = s.replace(os.altsep, "_")
    s = re.sub(r"[_]{2,}", "_", s)
    return s or "input"


def iter_input_files(input_path: Path, recursive: bool) -> List[Path]:
    if input_path.is_file():
        return [input_path]
    if not input_path.is_dir():
        raise RuntimeError(f"Input path not found: {input_path}")

    files: List[Path] = []
    it = input_path.rglob("*") if recursive else input_path.glob("*")
    for p in it:
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS:
            files.append(p)
    files.sort(key=lambda x: x.name)
    return files


def ensure_out_subdir(out_root: Path, input_file: Path, overwrite: bool) -> Path:
    base = safe_stem(input_file.stem)
    d = out_root / base
    if overwrite:
        d.mkdir(parents=True, exist_ok=True)
        return d

    if not d.exists():
        d.mkdir(parents=True, exist_ok=True)
        return d

    i = 1
    while True:
        cand = out_root / f"{base}__{i}"
        if not cand.exists():
            cand.mkdir(parents=True, exist_ok=True)
            return cand
        i += 1


def format_transcript_from_result(
    result0: Dict[str, Any], default_speaker: str = ""
) -> str:
    if (
        isinstance(result0.get("text"), str)
        and result0.get("text")
        and not result0.get("sentence_info")
    ):
        return result0["text"].strip() + "\n"

    sent = result0.get("sentence_info")
    if not isinstance(sent, list) or not sent:
        text = result0.get("text")
        if isinstance(text, str) and text.strip():
            return text.strip() + "\n"
        return ""

    lines: List[str] = []
    for seg in sent:
        if not isinstance(seg, dict):
            continue
        text = seg.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        spk = seg.get("spk")
        if isinstance(spk, str) and spk.strip():
            speaker = spk.strip()
        else:
            speaker = default_speaker
        start = seg.get("start")
        end = seg.get("end")
        start_ms = (
            int(start)
            if isinstance(start, (int, float, str)) and str(start).isdigit()
            else -1
        )
        end_ms = (
            int(end)
            if isinstance(end, (int, float, str)) and str(end).isdigit()
            else -1
        )

        if start_ms >= 0:
            if speaker:
                lines.append(f"[{ms_to_ts(start_ms)}] {speaker}: {text.strip()}")
            else:
                lines.append(f"[{ms_to_ts(start_ms)}] {text.strip()}")
        else:
            if speaker:
                lines.append(f"{speaker}: {text.strip()}")
            else:
                lines.append(text.strip())

    return "\n".join(lines).strip() + "\n"


def extract_segments(
    result0: Dict[str, Any], speaker: str
) -> List[Tuple[int, str, str]]:
    # Some FunASR models return sentence-level info; others return token-level timestamps only.
    sent = result0.get("sentence_info")
    if isinstance(sent, list) and sent:
        out: List[Tuple[int, str, str]] = []
        for seg in sent:
            if not isinstance(seg, dict):
                continue
            text = seg.get("text")
            if not isinstance(text, str) or not text.strip():
                continue
            start = seg.get("start")
            start_ms = (
                int(start)
                if isinstance(start, (int, float, str)) and str(start).isdigit()
                else -1
            )
            if start_ms < 0:
                continue
            out.append((start_ms, speaker, text.strip()))
        return out

    # Fallback: no sentence segments; can't reliably align text to timestamps.
    return []


def transcribe(
    wav_path: Path,
    out_prefix: Path,
    device: str,
    use_spk: bool,
    model_name: str,
    disable_update: bool,
) -> Tuple[Dict[str, Any], str]:
    from funasr import AutoModel

    cache_key = f"asr|{model_name}|{device}|vad=fsmn-vad|punc=ct-punc|spk={'cam++' if use_spk else 'none'}|disable_update={disable_update}"
    model = _AUTOMODEL_CACHE.get(cache_key)
    if model is None:
        model = AutoModel(
            model=model_name,
            vad_model="fsmn-vad",
            vad_kwargs={"max_single_segment_time": 30000},
            punc_model="ct-punc",
            spk_model=("cam++" if use_spk else None),
            device=device,
            disable_update=disable_update,
        )
        _AUTOMODEL_CACHE[cache_key] = model

    res = model.generate(input=str(wav_path), batch_size_s=300)
    result0 = res[0] if isinstance(res, list) and res else {"raw": res}

    if (
        isinstance(result0, dict)
        and isinstance(result0.get("text"), str)
        and "SenseVoice" in str(model_name)
    ):
        try:
            from funasr.utils.postprocess_utils import rich_transcription_postprocess

            result0["text"] = rich_transcription_postprocess(result0["text"])
        except Exception:
            pass

    write_json(Path(str(out_prefix) + ".json"), result0)
    txt = format_transcript_from_result(result0)
    write_text(Path(str(out_prefix) + ".txt"), txt)
    return result0, txt


def get_vad_segments(
    wav_path: Path, device: str, disable_update: bool
) -> List[Tuple[int, int]]:
    from funasr import AutoModel

    cache_key = f"vad|fsmn-vad|{device}|disable_update={disable_update}"
    vad = _AUTOMODEL_CACHE.get(cache_key)
    if vad is None:
        vad = AutoModel(model="fsmn-vad", device=device, disable_update=disable_update)
        _AUTOMODEL_CACHE[cache_key] = vad
    res = vad.generate(input=str(wav_path))

    segs: Any = None
    if isinstance(res, list) and res:
        if isinstance(res[0], dict):
            if isinstance(res[0].get("value"), list):
                segs = res[0]["value"]
            elif isinstance(res[0].get("segments"), list):
                segs = res[0]["segments"]
        elif isinstance(res[0], list):
            segs = res[0]
    elif isinstance(res, list):
        segs = res

    out: List[Tuple[int, int]] = []
    if isinstance(segs, list):
        for it in segs:
            if not (isinstance(it, list) or isinstance(it, tuple)) or len(it) != 2:
                continue
            try:
                beg = int(it[0])
                end = int(it[1])
            except Exception:
                continue
            if beg >= 0 and end > beg:
                out.append((beg, end))
    return out


def split_long_segments(
    segments_ms: List[Tuple[int, int]], max_seg_ms: int
) -> List[Tuple[int, int]]:
    if max_seg_ms <= 0:
        return segments_ms
    out: List[Tuple[int, int]] = []
    for b, e in segments_ms:
        if e - b <= max_seg_ms:
            out.append((b, e))
            continue
        cur = b
        while cur < e:
            nxt = min(e, cur + max_seg_ms)
            out.append((cur, nxt))
            cur = nxt
    return out


def drop_short_segments(
    segments_ms: List[Tuple[int, int]], min_seg_ms: int
) -> List[Tuple[int, int]]:
    if min_seg_ms <= 0:
        return segments_ms
    return [(b, e) for (b, e) in segments_ms if (e - b) >= min_seg_ms]


def asr_on_segments(
    wav_path: Path,
    segments_ms: List[Tuple[int, int]],
    speaker: str,
    device: str,
    model_name: str,
    disable_update: bool,
) -> List[Tuple[int, int, str, str]]:
    import soundfile as sf
    from funasr import AutoModel

    speech, sr = sf.read(str(wav_path))
    if sr != 16000:
        raise RuntimeError(f"Expected 16k wav, got sr={sr}: {wav_path}")

    cache_key = f"seg_asr|{model_name}|{device}|punc={'none' if 'SenseVoice' in str(model_name) else 'ct-punc'}|disable_update={disable_update}"
    model = _AUTOMODEL_CACHE.get(cache_key)
    if model is None:
        model = AutoModel(
            model=model_name,
            punc_model=(None if "SenseVoice" in str(model_name) else "ct-punc"),
            device=device,
            disable_update=disable_update,
        )
        _AUTOMODEL_CACHE[cache_key] = model

    use_sensevoice = "SenseVoice" in str(model_name)
    out: List[Tuple[int, int, str, str]] = []

    batch_audio: List[Any] = []
    batch_meta: List[Tuple[int, int]] = []

    def flush() -> None:
        nonlocal batch_audio, batch_meta, out
        if not batch_audio:
            return
        kwargs: Dict[str, Any] = {}
        if use_sensevoice:
            kwargs.update({"language": "auto", "use_itn": True})
        res = model.generate(input=batch_audio, cache={}, batch_size_s=0, **kwargs)
        if not isinstance(res, list):
            res = [res]
        for (beg_ms, end_ms), r0 in zip(batch_meta, res):
            text = r0.get("text") if isinstance(r0, dict) else None
            if not isinstance(text, str) or not text.strip():
                continue
            text = _fix_cjk_spacing(text)
            if use_sensevoice:
                try:
                    from funasr.utils.postprocess_utils import (
                        rich_transcription_postprocess,
                    )

                    text = rich_transcription_postprocess(text)
                except Exception:
                    pass
            out.append((beg_ms, end_ms, speaker, text.strip()))
        batch_audio = []
        batch_meta = []

    for beg_ms, end_ms in segments_ms:
        b = max(0, int(beg_ms * sr / 1000))
        e = min(len(speech), int(end_ms * sr / 1000))
        if e - b < int(0.2 * sr):
            continue
        batch_audio.append(speech[b:e])
        batch_meta.append((beg_ms, end_ms))
        if len(batch_audio) >= 16:
            flush()

    flush()
    return out


def estimate_vad_segments_per_channel(
    wav_path: Path, device: str, disable_update: bool
) -> int:
    segs = get_vad_segments(wav_path, device=device, disable_update=disable_update)
    return len(segs)


def merge_turns(
    turns: List[Tuple[int, int, str, str]], merge_gap_ms: int
) -> List[Tuple[int, int, str, str]]:
    if not turns:
        return []
    turns = sorted(turns, key=lambda x: (x[0], x[1]))
    merged: List[Tuple[int, int, str, str]] = []
    cur_b, cur_e, cur_spk, cur_txt = turns[0]
    for b, e, spk, txt in turns[1:]:
        if spk == cur_spk and b <= cur_e + merge_gap_ms:
            cur_e = max(cur_e, e)
            cur_txt = (cur_txt.rstrip() + " " + txt.lstrip()).strip()
        else:
            merged.append((cur_b, cur_e, cur_spk, cur_txt))
            cur_b, cur_e, cur_spk, cur_txt = b, e, spk, txt
    merged.append((cur_b, cur_e, cur_spk, cur_txt))
    return merged


def _fix_cjk_spacing(text: str) -> str:
    # Some segment-based decoding may return space-delimited CJK characters.
    # Collapse spaces for CJK while keeping word boundaries for Latin text.
    parts = text.split()
    if len(parts) <= 1:
        return text.strip()
    cjk = 0
    for p in parts[: min(len(parts), 60)]:
        if len(p) == 1:
            o = ord(p)
            if 0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF:
                cjk += 1
    if cjk >= max(3, int(0.6 * min(len(parts), 60))):
        return "".join(parts)
    return " ".join(parts)


def generate_dialogue_txt_mono(
    wav: Path,
    out_path: Path,
    device: str,
    model_name: str,
    disable_update: bool,
    merge_gap_ms: int,
    max_seg_ms: int,
    min_seg_ms: int,
    max_turns: int,
    num_speakers: int,
    spk_device: str,
) -> None:
    import numpy as np
    import soundfile as sf
    from funasr import AutoModel

    segs = get_vad_segments(wav, device=device, disable_update=disable_update)
    segs = drop_short_segments(
        split_long_segments(segs, max_seg_ms=max_seg_ms), min_seg_ms=min_seg_ms
    )
    if max_turns and max_turns > 0:
        segs = segs[:max_turns]

    audio, sr = sf.read(str(wav))
    if sr != 16000:
        raise RuntimeError(f"Expected 16k wav, got sr={sr}: {wav}")

    if isinstance(audio, np.ndarray) and audio.ndim == 2:
        audio = audio[:, 0]
    audio = np.asarray(audio)
    if audio.dtype != np.float32:
        audio = audio.astype(np.float32, copy=False)

    def diarize_with_campp(segs_in: List[Tuple[int, int]]) -> List[str]:
        if not num_speakers or num_speakers <= 1 or len(segs_in) < num_speakers:
            return ["SPK0"] * len(segs_in)

        try:
            from sklearn.cluster import AgglomerativeClustering
        except Exception:
            return ["SPK0"] * len(segs_in)

        cam_key = f"cam++|{spk_device}|disable_update={disable_update}"
        cam = _AUTOMODEL_CACHE.get(cam_key)
        if cam is None:
            cam = AutoModel(
                model="cam++", device=spk_device, disable_update=disable_update
            )
            _AUTOMODEL_CACHE[cam_key] = cam

        max_embed_ms = 6000
        chunks: List[np.ndarray] = []
        for b_ms, e_ms in segs_in:
            b = max(0, int(b_ms * sr / 1000))
            e = min(len(audio), int(e_ms * sr / 1000))
            if e <= b:
                chunks.append(audio[0:0])
                continue
            max_len = int(max_embed_ms * sr / 1000)
            if e - b > max_len:
                mid = (b + e) // 2
                b2 = max(b, mid - max_len // 2)
                e2 = min(e, b2 + max_len)
                chunks.append(audio[b2:e2])
            else:
                chunks.append(audio[b:e])

        embeddings: List[np.ndarray] = []
        i = 0
        while i < len(chunks):
            batch = chunks[i : i + 32]
            res = cam.generate(input=batch)
            if not isinstance(res, list):
                res = [res]
            for item in res:
                emb = item.get("spk_embedding") if isinstance(item, dict) else None
                if emb is None:
                    embeddings.append(np.zeros((1,), dtype=np.float32))
                    continue
                try:
                    import torch

                    if isinstance(emb, torch.Tensor):
                        vec = emb.detach().cpu().numpy().reshape(-1)
                    else:
                        vec = np.asarray(emb).reshape(-1)
                except Exception:
                    vec = np.asarray(emb).reshape(-1)
                embeddings.append(vec.astype(np.float32, copy=False))
            i += len(batch)

        if len(embeddings) != len(segs_in):
            return ["SPK0"] * len(segs_in)

        X = np.stack(embeddings, axis=0)
        try:
            labels = AgglomerativeClustering(n_clusters=num_speakers).fit_predict(X)
        except Exception:
            return ["SPK0"] * len(segs_in)

        remap: Dict[int, int] = {}
        next_id = 0
        out_ids: List[int] = []
        for lab in labels.tolist():
            if lab not in remap:
                remap[lab] = next_id
                next_id += 1
            out_ids.append(remap[lab])
        return [f"SPK{sid}" for sid in out_ids]

    use_sensevoice = "SenseVoice" in str(model_name)
    cache_key = f"seg_asr|{model_name}|{device}|punc={'none' if use_sensevoice else 'ct-punc'}|disable_update={disable_update}"
    model = _AUTOMODEL_CACHE.get(cache_key)
    if model is None:
        model = AutoModel(
            model=model_name,
            punc_model=(None if use_sensevoice else "ct-punc"),
            device=device,
            disable_update=disable_update,
        )
        _AUTOMODEL_CACHE[cache_key] = model

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        pending: Optional[Tuple[int, int, str, str]] = None

        speaker_labels = diarize_with_campp(segs)

        def flush_text_turn(turn: Tuple[int, int, str, str]) -> None:
            b, e, spk, txt = turn
            f.write(f"[{ms_to_vtt(b)}-{ms_to_vtt(e)}][{spk}] {txt}\n")

        def merge_or_flush(new_turn: Tuple[int, int, str, str]) -> None:
            nonlocal pending
            if pending is None:
                pending = new_turn
                return
            pb, pe, pspk, ptxt = pending
            b, e, spk, txt = new_turn
            if spk == pspk and b <= pe + merge_gap_ms:
                pending = (
                    pb,
                    max(pe, e),
                    pspk,
                    (ptxt.rstrip() + " " + txt.lstrip()).strip(),
                )
                return
            flush_text_turn(pending)
            pending = new_turn

        batch_audio: List[Any] = []
        batch_meta: List[Tuple[int, int, int]] = []

        def flush_batch() -> None:
            nonlocal batch_audio, batch_meta
            if not batch_audio:
                return
            kwargs: Dict[str, Any] = {}
            if use_sensevoice:
                kwargs.update({"language": "auto", "use_itn": True})
            res = model.generate(input=batch_audio, cache={}, batch_size_s=0, **kwargs)
            if not isinstance(res, list):
                res = [res]
            for (b, e, seg_idx), r0 in zip(batch_meta, res):
                text = r0.get("text") if isinstance(r0, dict) else None
                if not isinstance(text, str) or not text.strip():
                    continue
                text = _fix_cjk_spacing(text)
                if use_sensevoice:
                    try:
                        from funasr.utils.postprocess_utils import (
                            rich_transcription_postprocess,
                        )

                        text = rich_transcription_postprocess(text)
                    except Exception:
                        pass
                spk = (
                    speaker_labels[seg_idx]
                    if 0 <= seg_idx < len(speaker_labels)
                    else "SPK0"
                )
                merge_or_flush((b, e, spk, text.strip()))
            batch_audio = []
            batch_meta = []

        for seg_idx, (b_ms, e_ms) in enumerate(segs):
            b = max(0, int(b_ms * sr / 1000))
            e = min(len(audio), int(e_ms * sr / 1000))
            if e - b < int(0.2 * sr):
                continue
            batch_audio.append(audio[b:e])
            batch_meta.append((b_ms, e_ms, seg_idx))
            if len(batch_audio) >= 16:
                flush_batch()

        flush_batch()
        if pending is not None:
            flush_text_turn(pending)


def generate_dialogue_txt_stereo(
    wav0: Path,
    wav1: Path,
    out_path: Path,
    device: str,
    model_name: str,
    disable_update: bool,
    merge_gap_ms: int,
    max_seg_ms: int,
    min_seg_ms: int,
    max_turns: int,
) -> None:
    import soundfile as sf
    from funasr import AutoModel

    segs0 = get_vad_segments(wav0, device=device, disable_update=disable_update)
    segs1 = get_vad_segments(wav1, device=device, disable_update=disable_update)

    segs0 = drop_short_segments(
        split_long_segments(segs0, max_seg_ms=max_seg_ms), min_seg_ms=min_seg_ms
    )
    segs1 = drop_short_segments(
        split_long_segments(segs1, max_seg_ms=max_seg_ms), min_seg_ms=min_seg_ms
    )

    if max_turns and max_turns > 0:
        segs0 = segs0[:max_turns]
        segs1 = segs1[:max_turns]

    audio0, sr0 = sf.read(str(wav0))
    audio1, sr1 = sf.read(str(wav1))
    if sr0 != 16000 or sr1 != 16000:
        raise RuntimeError(f"Expected 16k wav, got sr0={sr0}, sr1={sr1}")

    combined: List[Tuple[int, int, str, int]] = []
    combined += [(b, e, "CH0", 0) for (b, e) in segs0]
    combined += [(b, e, "CH1", 1) for (b, e) in segs1]
    combined.sort(key=lambda x: (x[0], x[1], x[3]))

    use_sensevoice = "SenseVoice" in str(model_name)
    cache_key = f"seg_asr|{model_name}|{device}|punc={'none' if use_sensevoice else 'ct-punc'}|disable_update={disable_update}"
    model = _AUTOMODEL_CACHE.get(cache_key)
    if model is None:
        model = AutoModel(
            model=model_name,
            punc_model=(None if use_sensevoice else "ct-punc"),
            device=device,
            disable_update=disable_update,
        )
        _AUTOMODEL_CACHE[cache_key] = model

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        pending: Optional[Tuple[int, int, str, str]] = None

        batch_audio: List[Any] = []
        batch_meta: List[Tuple[int, int, str]] = []

        def flush_text_turn(turn: Tuple[int, int, str, str]) -> None:
            b, e, spk, txt = turn
            f.write(f"[{ms_to_vtt(b)}-{ms_to_vtt(e)}][{spk}] {txt}\n")

        def merge_or_flush(new_turn: Tuple[int, int, str, str]) -> None:
            nonlocal pending
            if pending is None:
                pending = new_turn
                return
            pb, pe, pspk, ptxt = pending
            b, e, spk, txt = new_turn
            if spk == pspk and b <= pe + merge_gap_ms:
                pending = (
                    pb,
                    max(pe, e),
                    pspk,
                    (ptxt.rstrip() + " " + txt.lstrip()).strip(),
                )
                return
            flush_text_turn(pending)
            pending = new_turn

        def flush_batch() -> None:
            nonlocal batch_audio, batch_meta
            if not batch_audio:
                return
            kwargs: Dict[str, Any] = {}
            if use_sensevoice:
                kwargs.update({"language": "auto", "use_itn": True})
            res = model.generate(input=batch_audio, cache={}, batch_size_s=0, **kwargs)
            if not isinstance(res, list):
                res = [res]
            for (b, e, spk), r0 in zip(batch_meta, res):
                text = r0.get("text") if isinstance(r0, dict) else None
                if not isinstance(text, str) or not text.strip():
                    continue
                text = _fix_cjk_spacing(text)
                if use_sensevoice:
                    try:
                        from funasr.utils.postprocess_utils import (
                            rich_transcription_postprocess,
                        )

                        text = rich_transcription_postprocess(text)
                    except Exception:
                        pass
                merge_or_flush((b, e, spk, text.strip()))
            batch_audio = []
            batch_meta = []

        for b_ms, e_ms, spk, ch in combined:
            audio = audio0 if ch == 0 else audio1
            sr = sr0 if ch == 0 else sr1
            b = max(0, int(b_ms * sr / 1000))
            e = min(len(audio), int(e_ms * sr / 1000))
            if e - b < int(0.2 * sr):
                continue
            batch_audio.append(audio[b:e])
            batch_meta.append((b_ms, e_ms, spk))
            if len(batch_audio) >= 16:
                flush_batch()

        flush_batch()
        if pending is not None:
            flush_text_turn(pending)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Transcribe a phone call audio with FunASR"
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to input audio file, or a directory of audio files",
    )
    parser.add_argument("--out_dir", default="outputs", help="Output directory")
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="When --input is a directory, scan recursively",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output folder if name conflicts",
    )
    parser.add_argument(
        "--mode",
        default="auto",
        choices=["auto", "diarize", "split_channels"],
        help="auto: split if stereo else diarize",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help='FunASR device, e.g. "cpu" or "cuda:0"',
    )
    parser.add_argument(
        "--model",
        default="paraformer-zh",
        help='ASR model name/path, e.g. "paraformer-zh" or "iic/SenseVoiceSmall"',
    )
    parser.add_argument(
        "--dialogue",
        action="store_true",
        help="Generate dialogue txt ([start-end][speaker] content)",
    )
    parser.add_argument(
        "--no_dialogue",
        action="store_true",
        help="Disable dialogue txt generation",
    )
    parser.add_argument(
        "--merge_gap_ms",
        type=int,
        default=300,
        help="Merge adjacent turns of same speaker if gap <= this (ms)",
    )
    parser.add_argument(
        "--max_seg_ms",
        type=int,
        default=15000,
        help="Max duration of each segment (ms); long segments will be split",
    )
    parser.add_argument(
        "--min_seg_ms",
        type=int,
        default=200,
        help="Drop very short VAD segments (ms)",
    )
    parser.add_argument(
        "--max_turns",
        type=int,
        default=0,
        help="Limit number of VAD segments per channel for --dialogue (0 = no limit)",
    )
    parser.add_argument(
        "--num_speakers",
        type=int,
        default=0,
        help="For mono recordings: cluster into N speakers (e.g. 2). 0 disables diarization",
    )
    parser.add_argument(
        "--spk_device",
        default="cpu",
        help="Device for speaker embeddings (cam++). Default cpu",
    )
    parser.add_argument(
        "--skip_full_asr",
        action="store_true",
        help="Skip full-file ASR per channel; only generate dialogue txt",
    )
    parser.add_argument(
        "--disable_update",
        action="store_true",
        help="Disable funasr update check",
    )
    args = parser.parse_args()

    if args.no_dialogue:
        args.dialogue = False
    else:
        args.dialogue = True

    input_path = Path(args.input).expanduser().resolve()
    out_root = Path(args.out_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    input_files = iter_input_files(input_path, recursive=args.recursive)
    if not input_files:
        raise RuntimeError(f"No supported audio files found under: {input_path}")

    for in_file in input_files:
        out_dir = ensure_out_subdir(out_root, in_file, overwrite=args.overwrite)
        info = ffprobe_audio_info(in_file)
        base = safe_stem(in_file.stem)

        mode = args.mode
        if mode == "auto":
            mode = "split_channels" if info.channels == 2 else "diarize"

        if mode == "split_channels":
            if info.channels != 2:
                raise RuntimeError(
                    f"split_channels requires stereo input, got channels={info.channels}: {in_file}"
                )
            wav0 = out_dir / f"{base}.ch0.wav"
            wav1 = out_dir / f"{base}.ch1.wav"
            ffmpeg_split_stereo_to_mono_16k(in_file, wav0, wav1)

            if not args.skip_full_asr:
                result0, _ = transcribe(
                    wav0,
                    out_dir / f"{base}.ch0",
                    device=args.device,
                    use_spk=False,
                    model_name=args.model,
                    disable_update=args.disable_update,
                )
                result1, _ = transcribe(
                    wav1,
                    out_dir / f"{base}.ch1",
                    device=args.device,
                    use_spk=False,
                    model_name=args.model,
                    disable_update=args.disable_update,
                )

                combined = []
                combined.append("=== Channel 0 ===")
                combined.append(
                    format_transcript_from_result(
                        result0, default_speaker="CH0"
                    ).strip()
                )
                combined.append("")
                combined.append("=== Channel 1 ===")
                combined.append(
                    format_transcript_from_result(
                        result1, default_speaker="CH1"
                    ).strip()
                )
                combined_txt = (
                    "\n".join([x for x in combined if x is not None]).strip() + "\n"
                )
                write_text(out_dir / f"{base}.combined.txt", combined_txt)

            if args.dialogue:
                generate_dialogue_txt_stereo(
                    wav0=wav0,
                    wav1=wav1,
                    out_path=out_dir / f"{base}.dialogue.txt",
                    device=args.device,
                    model_name=args.model,
                    disable_update=args.disable_update,
                    merge_gap_ms=args.merge_gap_ms,
                    max_seg_ms=args.max_seg_ms,
                    min_seg_ms=args.min_seg_ms,
                    max_turns=args.max_turns,
                )
            continue

        if mode == "diarize":
            wav = out_dir / f"{base}.mono16k.wav"
            ffmpeg_to_wav_mono_16k(in_file, wav)

            if args.dialogue:
                generate_dialogue_txt_mono(
                    wav=wav,
                    out_path=out_dir / f"{base}.dialogue.txt",
                    device=args.device,
                    model_name=args.model,
                    disable_update=args.disable_update,
                    merge_gap_ms=args.merge_gap_ms,
                    max_seg_ms=args.max_seg_ms,
                    min_seg_ms=args.min_seg_ms,
                    max_turns=args.max_turns,
                    num_speakers=args.num_speakers,
                    spk_device=args.spk_device,
                )
                continue

            transcribe(
                wav,
                out_dir / f"{base}.diarize",
                device=args.device,
                use_spk=True,
                model_name=args.model,
                disable_update=args.disable_update,
            )
            continue

        raise RuntimeError(f"Unknown mode: {mode}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
