import os, json, time, uuid, shutil, threading
from pathlib import Path
from fastapi import FastAPI, UploadFile, BackgroundTasks, HTTPException
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import pipeline as P
import deepseekx as D

ROOT=Path(__file__).parent; JOBS=ROOT/"jobs"; LOGS=ROOT/"logs"
JOBS.mkdir(exist_ok=True); LOGS.mkdir(exist_ok=True)
app=FastAPI()
state={}  # job_id -> dict

def log(job, stage, status, detail=""):
    line={"t":time.time(),"job":job,"stage":stage,"status":status,"detail":detail[:2000]}
    with open(LOGS/f"{job}.jsonl","a",encoding="utf-8") as f: f.write(json.dumps(line,ensure_ascii=False)+"\n")
    j=state.get(job)
    if j: j["log"].append(line); j["stage"]=stage; j["status"]=status; j["msg"]=detail

def progress(job, pct, msg, stage=None):
    j=state.get(job)
    if j: j["pct"]=pct; j["msg"]=msg
    if stage: log(job,stage,"progress",f"{pct}% {msg}")
    else:
        with open(LOGS/f"{job}.jsonl","a",encoding="utf-8") as f:
            f.write(json.dumps({"t":time.time(),"job":job,"stage":j.get("stage","-") if j else "-","status":"progress","detail":f"{pct}% {msg}"})+"\n")

def save(job, name, obj):
    (JOBS/job/f"{name}.json").write_text(json.dumps(obj,ensure_ascii=False,indent=1),encoding="utf-8")

def process(job, lang):
    try:
        jd=JOBS/job; vid=jd/"input.mp4"; wav=jd/"audio.wav"
        log(job,"init","ok",f"lang={lang}")
        log(job,"audio","start","extracting wav"); P.extract_audio(vid,wav)
        dur=P.get_duration(vid); state[job]["duration"]=dur
        log(job,"audio","ok",f"duration={dur:.1f}s")
        state[job]["stage"]="transcribe"
        segs=P.transcribe(wav,jd,lang,lambda p,m:progress(job,p,m),lambda m: log(job,"transcribe","info",m))
        save(job,"transcript",segs); (jd/"subs.srt").write_text(P.to_srt(segs),encoding="utf-8")
        log(job,"transcribe","ok",f"{len(segs)} segments")
        state[job]["stage"]="laughter"
        laughs=P.detect_laughter(wav,lambda p,m:progress(job,p,m),lambda m: log(job,"laughter","info",m))
        save(job,"laughs",laughs); log(job,"laughter","ok",f"{len(laughs)} laughs")
        groups=P.group_laughs(laughs); state[job]["stage"]="analysis"
        api=os.environ.get("DEEPSEEK_API_KEY","")
        clips=[]
        for i,g in enumerate(groups,1):
            progress(job,int(i/len(groups)*100),f"Analyzing laughter group {i} of {len(groups)}")
            log(job,"analysis","start",f"group {i}/{len(groups)} laughs={len(g)}")
            ws=max(0,g[0]["start"]-20); we=min(dur,g[-1]["end"]+5)
            # widen if setup line starts earlier
            for s in segs:
                if s["end"]<=g[0]["start"] and g[0]["start"]-s["end"]<30 and any(k in s["text"].lower() for k in ["amikor","hogy","tegnap","egyszer","figyelj","na "]):
                    ws=min(ws,s["start"]); break
            excerpt="\n".join(f"[{s['start']:.1f}-{s['end']:.1f}] {s['text']}" for s in segs if s["end"]>=ws and s["start"]<=we)[:4000]
            fr=P.extract_frames(vid,ws,str(jd/f"frames_{i}"),fps=1,n=min(6,max(2,int(we-ws)//4)))
            if api:
                res=D.analyze_group(api,i,g,excerpt,fr,dur)
                if "_error" in res: log(job,"analysis","error",res["_error"])
            else:
                res=D.heuristic_clip(g,segs,dur)
            # validate + snap clip end to sentence boundary (end of subtitle line
            # overlapping/following the last laugh, +0.5s) so we never cut mid-sentence
            cs=max(0,min(float(res["clip_start"]),dur-1)); ce=max(cs+2,min(float(res["clip_end"]),dur))
            last_laugh_end=max(float(l["end"]) for l in g)
            for s in segs:
                if s["end"]>=last_laugh_end-1.0 and s["start"]<=ce+6.0:
                    if s["end"]>=last_laugh_end:
                        ce=min(dur,s["end"]+0.5); break
            else:
                for s in segs:
                    if s["start"]>=last_laugh_end: ce=min(dur,s["end"]+0.5); break
            ce=max(cs+2,ce)
            res.update(clip_start=round(cs,2),clip_end=round(ce,2),group=i,laughs=g,window=[round(ws,2),round(we,2)])
            clips.append(res); save(job,"clips",clips)
            log(job,"analysis","ok",f"group {i} decision={res['decision']} clip={cs:.1f}-{ce:.1f}")
        # merge overlapping + order
        inc=sorted([c for c in clips if c["decision"]=="include"],key=lambda c:c["clip_start"])
        merged=[]
        for c in inc:
            if merged and c["clip_start"]<=merged[-1]["clip_end"]+1:
                merged[-1]["clip_end"]=max(merged[-1]["clip_end"],c["clip_end"])
            else: merged.append(dict(c))
        state[job]["clips"]=clips; state[job]["merged"]=merged
        save(job,"firstcut",merged)
        build_cut(job, merged)
        state[job]["stage"]="done"; state[job]["pct"]=100; state[job]["msg"]="Done"
        log(job,"done","ok",f"laughs={len(laughs)} groups={len(groups)} clips={len(merged)}")
    except Exception as e:
        import traceback; log(job,state.get(job,{}).get("stage","-"),"error",f"{type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}")

def build_cut(job, clips):
    jd=JOBS/job; out=jd/"firstcut.mp4"
    if not clips:
        return None
    lst=jd/"cutlist.txt"
    parts=[]
    for i,c in enumerate(clips):
        p=jd/f"part{i}.mp4"
        P.run(["ffmpeg","-y","-ss",str(c["clip_start"]),"-to",str(c["clip_end"]),"-i",str(jd/"input.mp4"),"-c:v","libx264","-preset","fast","-c:a","aac",str(p)])
        parts.append(f"file '{p.name}'")
    lst.write_text("\n".join(parts),encoding="utf-8")
    P.run(["ffmpeg","-y","-f","concat","-safe","0","-i",str(lst),"-c","copy",str(out)])
    return out

@app.post("/api/reanalyze/{job}")
def reanalyze(job):
    """Retry only the DeepSeek analysis step using saved transcript/laughs."""
    jd=JOBS/job
    if not (jd/"transcript.json").exists() or not (jd/"laughs.json").exists():
        raise HTTPException(400,"missing intermediate results")
    import json as J
    segs=J.loads((jd/"transcript.json").read_text(encoding="utf-8"))
    laughs=J.loads((jd/"laughs.json").read_text(encoding="utf-8"))
    api=os.environ.get("DEEPSEEK_API_KEY","")
    if not api: raise HTTPException(400,"DEEPSEEK_API_KEY not set on server")
    dur=P.get_duration(jd/"input.mp4")
    state.setdefault(job,{"pct":0,"msg":"","stage":"analysis","status":"ok","log":[],"duration":dur,"clips":[],"merged":[],"lang":"hu"})
    groups=P.group_laughs(laughs); clips=[]
    for i,g in enumerate(groups,1):
        progress(job,int(i/len(groups)*100),f"Analyzing laughter group {i} of {len(groups)}")
        log(job,"analysis","start",f"group {i}/{len(groups)} laughs={len(g)}")
        ws=max(0,g[0]["start"]-20); we=min(dur,g[-1]["end"]+5)
        for s in segs:
            if s["end"]<=g[0]["start"] and g[0]["start"]-s["end"]<30 and any(k in s["text"].lower() for k in ["amikor","hogy","tegnap","egyszer","figyelj","na "]):
                ws=min(ws,s["start"]); break
        excerpt="\n".join(f"[{s['start']:.1f}-{s['end']:.1f}] {s['text']}" for s in segs if s["end"]>=ws and s["start"]<=we)[:4000]
        fr=P.extract_frames(jd/"input.mp4",ws,str(jd/f"frames_{i}"),fps=1,n=min(6,max(2,int(we-ws)//4)))
        res=D.analyze_group(api,i,g,excerpt,fr,dur)
        if "_error" in res:
            log(job,"analysis","error",res["_error"]); raise HTTPException(502,res["_error"])
        cs=max(0,min(float(res["clip_start"]),dur-1)); ce=max(cs+2,min(float(res["clip_end"]),dur))
        last_laugh_end=max(float(l["end"]) for l in g)
        for s in segs:
            if s["end"]>=last_laugh_end-1.0 and s["start"]<=ce+6.0:
                if s["end"]>=last_laugh_end:
                    ce=min(dur,s["end"]+0.5); break
        else:
            for s in segs:
                if s["start"]>=last_laugh_end: ce=min(dur,s["end"]+0.5); break
        ce=max(cs+2,ce)
        res.update(clip_start=round(cs,2),clip_end=round(ce,2),group=i,laughs=g,window=[round(ws,2),round(we,2)])
        clips.append(res); save(job,"clips",clips)
        log(job,"analysis","ok",f"group {i} decision={res['decision']} clip={cs:.1f}-{ce:.1f} (reanalyze)")
    inc=sorted([c for c in clips if c["decision"]=="include"],key=lambda c:c["clip_start"])
    merged=[]
    for c in inc:
        if merged and c["clip_start"]<=merged[-1]["clip_end"]+1:
            merged[-1]["clip_end"]=max(merged[-1]["clip_end"],c["clip_end"])
        else: merged.append(dict(c))
    state[job]["clips"]=clips; state[job]["merged"]=merged
    save(job,"firstcut",merged); build_cut(job,merged)
    log(job,"done","ok",f"reanalysis: groups={len(groups)} clips={len(merged)}")
    return {"ok":True,"clips":clips,"merged":merged}

@app.post("/api/start/{job}")
def start_seeded(job, lang: str="hu"):
    """Start processing for a job whose input.mp4 was placed directly (large files)."""
    jd=JOBS/job
    if not (jd/"input.mp4").exists(): raise HTTPException(404,"no input.mp4")
    state[job]={"pct":0,"msg":"queued","stage":"queued","status":"ok","log":[],"duration":0,"clips":[],"merged":[],"lang":lang}
    threading.Thread(target=process,args=(job,lang),daemon=True).start()
    return {"job":job}

@app.post("/api/upload")
def upload(f: UploadFile, lang: str="hu"):
    job=uuid.uuid4().hex[:8]; jd=JOBS/job; jd.mkdir()
    with open(jd/"input.mp4","wb") as o: o.write(f.file.read())
    state[job]={"pct":0,"msg":"queued","stage":"queued","status":"ok","log":[],"duration":0,"clips":[],"merged":[],"lang":lang}
    threading.Thread(target=process,args=(job,lang),daemon=True).start()
    return {"job":job}

@app.get("/api/job/{job}")
def jobinfo(job):
    if job not in state:
        # reconnect: load from disk
        jd=JOBS/job
        if not jd.exists(): raise HTTPException(404)
        def ld(n,d): 
            p=jd/f"{n}.json"
            return json.loads(p.read_text(encoding="utf-8")) if p.exists() else d
        laughs=ld("laughs",[]); clips=ld("clips",[]); cut=ld("firstcut",[])
        tr=ld("transcript",[])
        dur=P.get_duration(jd/"input.mp4") if (jd/"input.mp4").exists() else 0
        done=(jd/"firstcut.mp4").exists() or len(clips)>0
        state[job]={"pct":100 if done else 50,"msg":"reconnected","stage":"done" if done else "working","status":"ok","log":[],"duration":dur,"clips":clips,"merged":cut,"lang":"hu"}
        state[job]["_laughs"]=laughs; state[job]["_transcript"]=tr
        return {"job":job,**state[job],"laughs":laughs,"transcript":tr,"has_cut":(jd/"firstcut.mp4").exists()}
    j=state[job]; jd=JOBS/job
    out=dict(job=job,pct=j["pct"],msg=j["msg"],stage=j["stage"],status=j["status"],duration=j["duration"],clips=j["clips"],merged=j["merged"],has_cut=(jd/"firstcut.mp4").exists(),log=j["log"][-10:])
    if (jd/"laughs.json").exists(): out["laughs"]=json.loads((jd/"laughs.json").read_text(encoding="utf-8"))
    return out

@app.get("/api/transcript/{job}")
def transcript(job, q: str="", limit: int=200):
    """Paged transcript search (keeps /api/job payload small for long videos)."""
    jd=JOBS/job; p=jd/"transcript.json"
    if not p.exists(): raise HTTPException(404)
    tr=json.loads(p.read_text(encoding="utf-8"))
    if q: tr=[s for s in tr if q.lower() in s["text"].lower()]
    return {"total":len(tr),"segments":tr[:limit]}

@app.get("/api/summary/{job}")
def summary(job):
    jd=JOBS/job
    if not jd.exists(): raise HTTPException(404)
    def ld(n,d):
        p=jd/f"{n}.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else d
    laughs=ld("laughs",[]); clips=ld("clips",[]); cut=ld("firstcut",[])
    return {"job":job,"laughs":len(laughs),"groups":len(clips),
      "decisions":{d:sum(1 for c in clips if c.get("decision")==d) for d in ("include","skip","uncertain")},
      "merged_clips":len(cut),
      "total_cut_s":round(sum(c["clip_end"]-c["clip_start"] for c in cut),1),
      "has_cut":(jd/"firstcut.mp4").exists(),"has_final":(jd/"final.mp4").exists(),
      "duration":P.get_duration(jd/"input.mp4") if (jd/"input.mp4").exists() else 0}

@app.get("/api/video/{job}")
def video(job, cut: int=0):
    jd=JOBS/job; f=jd/("firstcut.mp4" if cut else "input.mp4")
    if not f.exists(): raise HTTPException(404)
    return FileResponse(f,media_type="video/mp4")

@app.get("/api/srt/{job}")
def srt(job):
    jd=JOBS/job; f=jd/"subs.srt"
    if not f.exists(): raise HTTPException(404)
    return FileResponse(f,media_type="text/plain",filename="subs.srt",headers={"Content-Type":"text/plain; charset=utf-8"})

@app.post("/api/export/{job}")
def export(job, body: dict):
    clips=body.get("clips",[])
    if not clips: raise HTTPException(400,"no clips")
    clips=sorted(clips,key=lambda c:c["clip_start"])
    out=build_cut(job,clips)
    if out is None: raise HTTPException(400,"no clips")
    log(job,"export","ok",f"{len(clips)} clips -> final.mp4")
    shutil.copy(out,JOBS/job/"final.mp4")
    return {"ok":True,"url":f"/api/final/{job}"}

@app.get("/api/final/{job}")
def final(job):
    f=JOBS/job/"final.mp4"
    if not f.exists(): raise HTTPException(404)
    return FileResponse(f,media_type="video/mp4")

@app.get("/",response_class=HTMLResponse)
def index(): return (ROOT/"ui.html").read_text(encoding="utf-8")
