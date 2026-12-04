"""Laughter-cut pipeline: audio extract, whisper, laughter (zencastr onnx), deepseek, cut."""
import json, subprocess, urllib.request, os, re
from pathlib import Path

MODEL_URLS = [
 "https://huggingface.co/zencastr/laughter-detection/resolve/main/model.onnx",
]
MODEL_PATH = Path(__file__).parent / "models" / "model.onnx"

def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"FFmpeg error: {p.stderr[-2000:]}")
    return p

def extract_audio(video, out_wav):
    run(["ffmpeg","-y","-i",str(video),"-ar","16000","-ac","1","-c:a","pcm_s16le",str(out_wav)])

def get_duration(path):
    p = subprocess.run(["ffprobe","-v","error","-show_entries","format=duration","-of","default=noprint_wrappers=1:nokey=1",str(path)],capture_output=True,text=True)
    return float(p.stdout.strip())

def transcribe(video_or_wav, job_dir, lang, progress_cb, log):
    from faster_whisper import WhisperModel
    model = WhisperModel("large-v3-turbo", device="cpu", compute_type="int8")
    l = None if lang=="auto" else lang
    import soundfile as sf
    audio, _sr = sf.read(str(video_or_wav))
    if getattr(audio, "ndim", 1) > 1: audio = audio.mean(axis=1)
    import numpy as np; audio = np.asarray(audio, dtype=np.float32)
    segments, _info = model.transcribe(audio, language=l, word_timestamps=True, vad_filter=True)
    segs=[]; dur = get_duration(video_or_wav)
    for s in segments:
        words=[{"start":w.start,"end":w.end,"word":w.word} for w in (s.words or [])]
        segs.append({"start":s.start,"end":s.end,"text":s.text.strip(),"words":words})
        if progress_cb: progress_cb(min(99,int(s.end/max(dur,1)*100)), f"Transcribed {fmt(s.end)} of {fmt(dur)}")
    return segs

def fmt(t):
    t=max(0,float(t)); m=int(t//60); s=t-m*60
    return f"{m:02d}:{s:05.2f}"

def to_srt(segs):
    def ts(t):
        ms=int(t*1000); h=ms//3600000; m=(ms%3600000)//60000; s=(ms%60000)//1000; mm=ms%1000
        return f"{h:02d}:{m:02d}:{s:02d},{mm:03d}"
    out=[]
    for i,g in enumerate(segs,1):
        out.append(f"{i}\n{ts(g['start'])} --> {ts(g['end'])}\n{g['text']}\n")
    return "\n".join(out)

def ensure_model(logfn):
    if MODEL_PATH.exists(): return MODEL_PATH
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    for u in MODEL_URLS:
        try:
            logfn(f"Downloading laughter model: {u}")
            urllib.request.urlretrieve(u, MODEL_PATH)
            return MODEL_PATH
        except Exception as e:
            logfn(f"model download failed: {e}")
    return None

def detect_laughter(wav_path, progress_cb, logfn, operating_point="high_recall"):
    """Official Zencastr laughter-detection ONNX graph (HF zencastr/laughter-detection model.onnx).
    Raw waveform in, frame probs out, decoded with the model's calibrated operating point.
    Falls back to the spectral detector only if the model file is missing/broken."""
    import numpy as np, soundfile as sf
    audio, sr = sf.read(str(wav_path))
    if audio.ndim>1: audio=audio.mean(axis=1)
    if sr!=16000:
        import librosa
        audio=librosa.resample(audio,orig_sr=sr,target_sr=16000); sr=16000
    audio=np.asarray(audio,dtype=np.float32)
    dur=len(audio)/sr
    mp = ensure_model(logfn)
    if mp and mp.exists():
        try:
            import onnxruntime as ort, json, sys
            sys.path.insert(0, str(Path(__file__).parent/"models"))
            from laughter_core import decode, resolve_operating_point, stitch, window_audio
            cfg=json.loads((Path(__file__).parent/"models"/"config.json").read_text())
            so=ort.SessionOptions(); so.log_severity_level=3
            sess=ort.InferenceSession(str(mp),so,providers=["CPUExecutionProvider"])
            logfn(f"zencastr onnx loaded: {sess.get_inputs()[0].name}")
            windows, valid, starts = window_audio(audio, 16000, cfg["window_s"], cfg["window_hop_s"])
            probs=[]
            bs=8
            for i in range(0,len(windows),bs):
                _, fp, mask = sess.run(None, {"waveform": windows[i:i+bs].astype(np.float32),
                                              "n_valid": valid[i:i+bs].astype(np.int64)})
                fp=fp.astype(np.float64); fp[~mask]=np.nan; probs.append(fp)
                if progress_cb: progress_cb(min(99,int((i+bs)/max(len(windows),1)*100)), f"Zencastr ONNX scanning ({i+bs}/{len(windows)} windows)")
            frame_s=cfg["patch_size"]*cfg["mel_frame_shift_s"]
            grid=stitch(np.concatenate(probs), starts, dur, frame_s)
            point=resolve_operating_point(cfg["operating_points"], cfg["default_operating_point"], operating_point)
            events=decode(grid, point, frame_s, dur)
            logfn(f"zencastr onnx: {len(events)} events @ {operating_point}")
            return events
        except Exception as e:
            logfn(f"ONNX inference failed ({e}); using fallback detector")
    probs=_fallback_probs(audio,sr,progress_cb,dur)
    thr_hi,thr_lo=0.55,0.35
    segs=[]; cur=None
    n=len(probs); win=1.0  # 1s steps
    for i,p in enumerate(probs):
        t=i*win
        if cur is None and p>=thr_hi: cur=[t,t+win]
        elif cur is not None:
            if p>=thr_lo: cur[1]=t+win
            else:
                if cur[1]-cur[0]>=0.4: segs.append(cur)
                cur=None
    if cur is not None and cur[1]-cur[0]>=0.4: segs.append(cur)
    # merge gaps <1.5s
    merged=[]
    for s,e in segs:
        if merged and s-merged[-1][1]<1.5: merged[-1][1]=e
        else: merged.append([s,e])
    return [{"start":round(s,2),"end":round(e,2),"score":round(float(max(probs[int(s):int(e)+1])),3)} for s,e in merged]

def _fallback_probs(audio,sr,progress_cb,dur):
    """General energy+spectral detector: laughter = bursts of high energy with strong 1-4kHz + modulation."""
    import numpy as np, librosa
    hop=int(sr*0.1)
    rms=librosa.feature.rms(y=audio,hop_length=hop)[0]
    zcr=librosa.feature.zero_crossing_rate(audio,hop_length=hop)[0]
    spec=np.abs(librosa.stft(audio,n_fft=2048,hop_length=hop))
    freqs=librosa.fft_frequencies(sr=sr,n_fft=2048)
    band=((freqs>=1000)&(freqs<=4000))
    band_e=spec[band].mean(axis=0); tot=spec.mean(axis=0)+1e-9
    ratio=band_e/tot
    rn=(rms-rms.min())/(rms.max()-rms.min()+1e-9)
    zn=(zcr-zcr.min())/(zcr.max()-zcr.min()+1e-9)
    score=np.clip(0.55*rn+0.3*np.clip((ratio-ratio.min())/(ratio.max()-ratio.min()+1e-9),0,1)+0.15*zn,0,1)
    # smooth + per-second max
    import math
    n_sec=int(math.ceil(dur)); probs=[]
    per_sec=len(score)/max(dur,1e-6)
    for s in range(n_sec):
        a=int(s*per_sec); b=int((s+1)*per_sec)
        probs.append(float(np.mean(sorted(score[a:b])[-max(1,(b-a)//3):])) if b>a else 0.0)
        if progress_cb: progress_cb(min(99,int((s+1)/max(n_sec,1)*100)), f"Scanning audio for laughter ({s+1}s of {n_sec}s)")
    # boost: require rhythmic modulation (laughter pulses) - compute via onset density
    onset=librosa.onset.onset_strength(y=audio,sr=sr,hop_length=hop)
    return probs

def group_laughs(laughs, gap=8.0):
    groups=[]; cur=[]
    for l in laughs:
        if not cur or l["start"]-cur[-1]["end"]<=gap: cur.append(l)
        else: groups.append(cur); cur=[l]
    if cur: groups.append(cur)
    return groups

def extract_frames(video, t, out, fps=1, n=4):
    os.makedirs(out,exist_ok=True)
    run(["ffmpeg","-y","-ss",str(max(0,t)),"-i",str(video),"-frames:v",str(n),"-vf",f"fps={fps},scale=320:-1",f"{out}/f%03d.jpg"])
    return sorted(str(p) for p in Path(out).glob("*.jpg"))
