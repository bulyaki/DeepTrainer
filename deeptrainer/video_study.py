"""Bounded, local-only video sampling and reference-patch tracking."""
import base64
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

from .common import file_signature, guard


def decoder():
    """Resolve an installed tool pair. Job parameters never select executables."""
    from .store import store_profile
    if store_profile():
        return None
    directories = [os.environ.get("DEEPTRAINER_FFMPEG_DIR"), "/opt/homebrew/bin", "/usr/local/bin", "/usr/bin"]
    if found := shutil.which("ffmpeg"):
        directories.append(str(Path(found).resolve().parent))
    for folder in directories:
        if folder and Path(folder).is_absolute():
            paths = [Path(folder)/(name+(".exe" if os.name=="nt" else "")) for name in ("ffmpeg","ffprobe")]
            if all(p.is_file() and os.access(p,os.X_OK) for p in paths):
                return paths
    return None


def _run(command, stream, work, ctx, maximum, seconds):
    """Feed the selected regular file through descriptor zero, with no file or URL protocol."""
    stream.seek(0)
    with tempfile.TemporaryFile(dir=work) as out, tempfile.TemporaryFile(dir=work) as log:
        with subprocess.Popen(command,stdin=stream,stdout=out,stderr=log,
                              creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0)) as child:
            deadline = time.monotonic()+seconds
            try:
                while child.poll() is None:
                    ctx.check()
                    if time.monotonic()>deadline or os.fstat(log.fileno()).st_size>65536:
                        raise ValueError("Video decoder exceeded its time or diagnostic limit")
                    guard(os.fstat(out.fileno()).st_size,maximum)
                    time.sleep(.04)
            finally:
                if child.poll() is None:
                    child.kill()
            if child.returncode:
                raise ValueError("Video decoding failed. Choose intact local media and FFmpeg 7+ with fd support.")
            guard(os.fstat(out.fileno()).st_size,maximum)
            guard(os.fstat(log.fileno()).st_size,65536)
            out.seek(0)
            log.seek(0)
            return out.read(),log.read().decode("utf-8","replace")


def _decode(video, start, stride, count, ctx):
    import numpy as np
    if (not video or video.startswith(("//","\\","/dev/","/proc/")) or "\0" in video or
            ":" in os.path.splitdrive(video)[1] or Path(video).suffix.lower() not in
            {".mp4",".mov",".m4v",".mkv",".webm",".avi"}):
        raise ValueError("Choose a local MP4, MOV, M4V, MKV, WebM or AVI file")
    path = Path(video).resolve(strict=True)
    if str(path).startswith(("//","\\","/dev/","/proc/")) or not path.is_file():
        raise ValueError("A regular local file is required")
    tools = decoder()
    if not tools:
        raise ValueError("Install FFmpeg 7+ with ffprobe, or clear Video to use the built-in scene")
    ffmpeg,probe = tools
    options = ["-v","error","-max_alloc",str(128<<20),"-threads","1","-protocol_whitelist","fd",
               "-format_whitelist","mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi","-i","fd:"]
    with path.open("rb") as stream:
        source = os.fstat(stream.fileno())
        guard(source.st_size,2<<30)
        ctx.progress(.04,"Checking video stream and geometry")
        payload,_ = _run([probe,"-select_streams","v:0","-show_entries",
                           "stream=width,height,codec_name:stream_side_data=rotation","-of","json",*options],
                         stream,ctx.work,ctx,65536,12)
        streams = json.loads(payload)["streams"]
        if not streams:
            raise ValueError("Video stream missing")
        header = streams[0]
        w,h = header["width"],header["height"]
        turn = next((s["rotation"] for s in header.get("side_data_list",[]) if "rotation" in s),0)
        if turn%90 or min(w,h)<16 or max(w,h)>4096 or w*h>4096*2160:
            raise ValueError("Video must use 16–4096 pixels per side, at most 4K and right-angle rotation")
        if turn%180:
            w,h = h,w
        last = start+stride*(count-1)
        if (last+1)*w*h>3_000_000_000:
            raise ValueError("Decode interval exceeds three billion source pixels. Shorten the interval.")
        scale = min(1.,480/max(w,h))
        width,height = round(w*scale),round(h*scale)
        if min(width,height)<12:
            raise ValueError("Video aspect ratio too extreme to track")
        total = count*width*height*3
        guard(total+65536,ctx.disk)
        guard(total*4+w*h*24+(48<<20),ctx.memory)
        select = f"select=gte(n\\,{start})*not(mod(n-{start}\\,{stride})),scale={width}:{height}:flags=area"
        ctx.progress(.13,f"Sampling frames {start}–{last}, stride {stride}")
        pixels,log = _run([ffmpeg,"-nostdin","-xerror","-filter_threads","1",*options,
                           "-map","0:v:0","-vf",select,"-frames:v",str(count),"-fps_mode","passthrough",
                           "-pix_fmt","rgb24","-threads","1","-stats_mux_pre","pipe:2",
                           "-stats_mux_pre_fmt","sample {n} {t}","-f","rawvideo","pipe:1"],
                          stream,ctx.work,ctx,total,45)
        sig = file_signature(source)
        if file_signature(path.stat())!=sig or file_signature(os.fstat(stream.fileno()))!=sig:
            raise ValueError("Video changed during sampling")
        if len(pixels)!=total:
            raise ValueError("The selected interval extends beyond the clip. Reduce Start, Stride or Count.")
        pts = re.findall(r"^sample (\d+) ([-+0-9.eE]+)\s*$",log,re.M)
        times = [float(t) for i,t in pts]
        if ([int(i) for i,t in pts]!=list(range(count)) or not all(map(math.isfinite,times)) or
                any(a>b for a,b in zip(times,times[1:]))):
            raise ValueError("The decoder did not provide ordered timestamps")
        return np.frombuffer(pixels,np.uint8).reshape(count,height,width,3),times,[w,h],header["codec_name"]


def _demo(indices):
    import numpy as np
    y,x = np.mgrid[:192,:320]
    frames = []
    for i in indices:
        rgb = np.stack([20+x//6,40+y//4,96+x//6],-1).astype("uint8")
        rgb[140:,:] = [34,96,112]
        rgb[156:159,::2] = [69,136,130]
        rgb[30:120,220:260] = [67,132,163]
        # A brief disappearance distinguishes recovery from continuous measurement.
        if i%16!=4:
            a,b = 48+10*(i%16),48+4*(i%16)
            rgb[b:b+36,a:a+36] = [245,156,32]
            rgb[b+8:b+20,a+5:a+22] = [33,32,50]
            rgb[b+8:b+29,a+25:a+30] = [252,222,125]
        frames.append(rgb)
    return np.stack(frames),[i/8 for i in indices],[320,192],"generated"


def rectangle(roi, width, height):
    if (not isinstance(roi,list) or len(roi)!=4 or
            any(type(v) not in (float,int) or not 0<=v<=1 for v in roi) or
            roi[0]+roi[2]>1.0000001 or roi[1]+roi[3]>1.0000001):
        raise ValueError("ROI requires normalized [left, top, width, height] inside frame 0")
    x,y = round(roi[0]*width),round(roi[1]*height)
    w,h = round((roi[0]+roi[2])*width)-x,round((roi[1]+roi[3])*height)-y
    if min(w,h)<4 or w>width*.75 or h>height*.75:
        raise ValueError("Select at least four pixels per side and at most 75% of either dimension")
    return x,y,w,h


def _tracker(rgb, box):
    """Full-frame RGB template match using an FFT and integral-image squared norms."""
    import numpy as np
    x,y,w,h = box
    height,width = rgb.shape[:2]
    shape = (height,width)
    template = rgb[y:y+h,x:x+w].astype(float)
    # Circular FFT correlation is identical to linear correlation on the valid starts.
    target = np.conj(np.fft.rfft2(template,s=shape,axes=(0,1)))
    target_power = (template**2).sum()
    def match(frame):
        f = frame.astype(float)
        ip = np.fft.irfft2((np.fft.rfft2(f,axes=(0,1))*target).sum(-1),s=shape,axes=(0,1))
        integral = np.pad((f**2).sum(-1).cumsum(0).cumsum(1),((1,0),(1,0)))
        power = integral[h:,w:]-integral[:-h,w:]-integral[h:,:-w]+integral[:-h,:-w]
        loss = np.sqrt(np.maximum(0,power-2*ip[:height-h+1,:width-w+1]+target_power)/template.size)
        j,i = np.unravel_index(int(loss.argmin()),loss.shape)
        best = float(loss[j,i])
        loss[max(j-h//2,0):j+h//2+1,max(i-w//2,0):i+w//2+1] = np.inf
        # Confidence is an appearance/uniqueness heuristic, not a probability of identity.
        fit = math.exp(-.5*(best/34)**2)
        unique = min(1.,(float(loss.min())-best)/16)
        status = "lost" if fit<.55 else "ambiguous" if unique<.4 else "tracked"
        return int(i),int(j),status,fit*unique,best/255
    return match


def study(params,ctx):
    import numpy as np
    from PySide6.QtGui import QImage
    if set(params)-set(EXAMPLES["video_study"]):
        raise ValueError("Unknown video option")
    p = {**EXAMPLES["video_study"],**params}
    video,roi = p["video"],p["roi"]
    start,stride,count = p["start"],p["stride"],p["count"]
    if (not isinstance(video,str) or any(type(i)!=int for i in (start,stride,count)) or not 0<=start<=3600 or
            not 1<=stride<=120 or not 2<=count<=16 or count%2):
        raise ValueError("Start 0–3600, stride 1–120 and an even sample count from 2 to 16 are required")
    ctx.check()
    guard(1<<16,ctx.disk)
    guard(56<<20,ctx.memory)
    indices = [start+i*stride for i in range(count)]
    frames,times,source_size,codec = (_decode(video,start,stride,count,ctx) if video else _demo(indices))
    _,height,width,_ = frames.shape
    guard(frames.nbytes*2+(1<<16),ctx.disk)
    if roi==[]:
        roi = ([.35,.35,.3,.3] if video else [(48+10*(start%16))/320,(48+4*(start%16))/192,36/320,36/192])
    x,y,w,h = box = rectangle(roi,width,height)
    detector = _tracker(frames[0],box)
    previous = (x,y)
    trajectory,previews,files,hashes = [],[],[],[]
    for i,frame in enumerate(frames):
        ctx.check()
        ctx.progress(.28+.68*i/count,f"Tracking sample {i+1} of {count}")
        if i:
            x,y,status,confidence,error = detector(frame)
        else:
            status,confidence,error = "reference",1.,0.
        ok = status in ("tracked","reference")
        motion = math.dist(previous,(x,y)) if ok and previous is not None else None
        previous = (x,y) if ok else None
        change = float(np.abs(frame.astype(float)-frames[i-1]).mean()/255) if i else 0.
        trajectory.append(dict(frame=indices[i],seconds=times[i],status=status,confidence=confidence,
                               x=x if ok else None,y=y if ok else None,step_pixels=motion,
                               rgb_rmse=error,frame_change=change))
        file = f"frame-{i:02d}.png"
        image = QImage(frame.data,width,height,width*3,QImage.Format.Format_RGB888)
        if not image.save(str(ctx.work/file),"PNG"):
            raise OSError("Could not save the video frame")
        raw = (ctx.work/file).read_bytes()
        hashes.append(hashlib.sha256(raw).hexdigest())
        previews.append(base64.b64encode(raw).decode("ascii"))
        files.append(file)
    with (ctx.work/"trajectory.csv").open("x",encoding="utf-8",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(trajectory[0])+["width","height"])
        writer.writeheader()
        writer.writerows(dict(row,width=w,height=h) for row in trajectory)
    ctx.progress(1.,"Ordered PNG sequence and trajectory ready")
    return dict(schema="DEEPTRAINER.video/1",codec=codec,decoder_available=bool(decoder()),source_size=source_size,
                width=width,height=height,roi=roi,box=list(box),trajectory=trajectory,trajectory_csv="trajectory.csv",
                frames_for_lab=files,frame_sha256=hashes,previews=previews,
                notes=["Positions are top-left coordinates on the sampled grid. Motion is the Euclidean step in pixels.",
                       "RGB template matching estimates appearance, not object identity. A gap indicates loss or ambiguity.",
                       "Frame change is mean absolute RGB change. Match error is normalized RGB RMSE to the first crop."])


OPERATIONS = {"video_study":study}
EXAMPLES = {"video_study":{"video":"","start":0,"stride":1,"count":4,"roi":[]}}
