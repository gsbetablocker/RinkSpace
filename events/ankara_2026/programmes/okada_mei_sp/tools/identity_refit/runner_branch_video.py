"""Render each physical support history on the same native footage, including both soles and the whole skater."""
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image,ImageDraw,ImageFont

from joint_review import Model,SourceVideo,meta,paint,fit_tile,check_video
from runner_image_review import WORK,ROOT,digest,write


def run(name):
    folders=[WORK/(name+suffix) for suffix in ('','_alt1','_alt2')]
    models=[Model(p) for p in folders]
    states=[]
    for folder in folders:
        with np.load(folder/'modes.npz') as modes:
            states.append(modes['decision'])
            if len(states)==1:pts=modes['pts']
            else:np.testing.assert_array_equal(pts,modes['pts'])
        if folder!=folders[0]:
            shutil.copyfile(folders[0]/'QUERY_BLADES.cmd',folder/'QUERY_BLADES.cmd')
    titles=['原片','主解','条件甲','条件乙']
    labels=['腾空','左脚支撑','右脚支撑','双脚支撑']
    reader=SourceVideo(meta['source']['path'],(1,12800))
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',19)
    clips={}
    try:
        for jump,clip in meta['clips'].items():
            frames=clip['source_frames']
            stamps=np.array([r['pts'] for r in frames]);indices=np.searchsorted(pts,stamps)
            np.testing.assert_array_equal(pts[indices],stamps)
            out=folders[0]/(jump+'_three_histories.mp4')
            tmp=out.with_suffix('.pending.mp4')
            cmd=['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pixel_format','rgb24',
                 '-video_size','1440x640','-framerate','50','-i','pipe:0','-an','-c:v','libx264','-threads','2',
                 '-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)]
            with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
                try:
                    for a in range(0,len(frames),4):
                        ii=indices[a:a+4];bands=[m.masks(ii) for m in models]
                        for k,i in enumerate(ii):
                            row=frames[a+k];rgb=reader.read(int(pts[i]))
                            page=Image.new('RGB',(1440,640),(22,30,36));draw=ImageDraw.Draw(page)
                            for c in range(4):
                                picture=Image.fromarray(rgb if c==0 else paint(rgb,bands[c-1][k]))
                                text=(jump+f'  {pts[i]/12800:.3f} 秒') if c==0 else labels[int(states[c-1][i])]
                                draw.text((c*360+5,4),titles[c]+'  '+text,font=font)
                                page.paste(fit_tile(picture,row['body_crop'],(356,375)),(c*360+2,34))
                                page.paste(fit_tile(picture,row['foot_crop'],(356,205)),(c*360+2,413))
                            proc.stdin.write(page.tobytes())
                finally:
                    proc.stdin.close()
                if proc.wait():raise RuntimeError('Video encoder failed: '+jump)
            check_video(tmp,stamps);tmp.replace(out)
            clips[jump]=dict(path=str(out),first=float(stamps[0]/12800),last=float(stamps[-1]/12800),count=len(stamps),sha256=digest(out))
            print(jump,clips[jump],flush=True)
    finally:
        reader.close()
    write(ROOT/(name+'_branch_videos.json'),dict(source=meta['source']['path'],candidates=[digest(p/'candidate.npz') for p in folders],clips=clips,
        query=[str(p/'QUERY_BLADES.cmd') for p in folders]))
if __name__=='__main__':run(sys.argv[1])
