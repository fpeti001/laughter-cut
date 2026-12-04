import os, json, base64, httpx
SYS="You analyze video laughter. Reply ONLY with valid JSON."

def analyze_group(api_key, group_idx, laughs, transcript_excerpt, frame_paths, duration):
    import re
    frames=[]
    for p in frame_paths[:6]:
        try:
            with open(p,'rb') as f: frames.append({"type":"image_url","image_url":{"url":"data:image/jpeg;base64,"+base64.b64encode(f.read()).decode()}})
        except: pass
    laughs_txt="\n".join(f"- laugh {i+1}: {l['start']:.1f}s–{l['end']:.1f}s (score {l.get('score','?')})" for i,l in enumerate(laughs))
    prompt=f"""Video duration {duration:.1f}s. Detected laughter group {group_idx}:
{laughs_txt}
Transcript excerpt (timestamps in seconds):
{transcript_excerpt}
Attached frames are timestamped samples from this window.
Tasks: identify likely trigger (setup line/action + timestamps), supporting evidence, suggested clip start/end (seconds). The clip must capture the setup + funny moment, then extend past the last laugh until the end of the sentence being spoken at that point (use the transcript: end the clip at the end of the subtitle line that overlaps or immediately follows the last laugh, plus ~0.5s padding — NOT a fixed +2-4s tail). Decision include/skip/uncertain.
Reply ONLY JSON: {{"trigger":str,"evidence":[str],"clip_start":float,"clip_end":float,"decision":"include"|"skip"|"uncertain","confidence":0-1,"rationale":str}}"""
    msgs=[{"role":"system","content":SYS},{"role":"user","content":[{"type":"text","text":prompt},*frames]}]
    try:
        r=httpx.post("https://api.deepseek.com/chat/completions",headers={"Authorization":f"Bearer {api_key}"},
          json={"model":"deepseek-chat","messages":msgs,"temperature":0.3,"response_format":{"type":"json_object"}},timeout=120)
        r.raise_for_status()
        txt=r.json()["choices"][0]["message"]["content"]
        m=re.search(r"\{.*\}",txt,re.S); data=json.loads(m.group(0) if m else txt)
        cs=float(data.get("clip_start",laughs[0]["start"]-15)); ce=float(data.get("clip_end",laughs[-1]["end"]+4))
        cs=max(0,min(cs,duration-1)); ce=max(cs+2,min(ce,duration))
        dec=data.get("decision","uncertain") if data.get("decision") in ("include","skip","uncertain") else "uncertain"
        return {"trigger":str(data.get("trigger","")), "evidence":list(data.get("evidence",[]))[:6],
          "clip_start":round(cs,2),"clip_end":round(ce,2),"decision":dec,
          "confidence":float(data.get("confidence",0.5)),"rationale":str(data.get("rationale",""))}
    except Exception as e:
        return {"_error":f"{type(e).__name__}: {str(e)[:300]}",
          "trigger":"","evidence":[],"clip_start":round(max(0,laughs[0]["start"]-15),2),
          "clip_end":round(min(duration,laughs[-1]["end"]+4),2),"decision":"uncertain","confidence":0,"rationale":"AI request failed; default window."}

def heuristic_clip(laughs, segs, duration):
    """Fallback when no API key: setup = transcript line ~10-15s before laugh."""
    s=max(0,laughs[0]["start"]-15); e=min(duration,laughs[-1]["end"]+4)
    for g in segs:
        if g["end"]<=laughs[0]["start"] and laughs[0]["start"]-g["end"]<18: s=min(s,g["start"])
    trig="Heuristic cut (no DEEPSEEK_API_KEY)"
    return {"trigger":trig,"evidence":[],"clip_start":round(s,2),"clip_end":round(e,2),"decision":"include","confidence":0.4,"rationale":trig}
