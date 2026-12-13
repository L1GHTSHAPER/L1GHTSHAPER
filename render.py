"""Render the GitHub profile locally or in Actions. No credentials required."""
import argparse
import json
import math
import os
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageChops

ROOT = Path(__file__).resolve().parent
USER = 'L1GHTSHAPER'
ROLE = 'FULLSTACK QA ENGINEER'
MOTTO = 'Breaking things before production does'
W, H = 1200, 460
SS = 3
MINT = '#79ffdb'
FRAMES = 144


def metrics():
    projects = []
    for page in range(1, 101):
        url = f'https://api.github.com/users/{USER}/repos?type=owner&per_page=100&page={page}'
        req = Request(url, headers={'User-Agent': 'profile-light'})
        if token := os.getenv('GITHUB_TOKEN'):
            req.add_header('Authorization', f'Bearer {token}')
        with urlopen(req, timeout=25) as response:
            rows = json.load(response)
        projects.extend(r for r in rows if not r['fork'] and not r['private']
                        and r['name'].lower() != USER.lower())
        if len(rows) < 100:
            break
    return (len(projects), sum(r['stargazers_count'] for r in projects),
            sum(r['forks_count'] for r in projects))


def font(size, weight=500, mono=False):
    path = ROOT / 'fonts' / ('IBMPlexMono.ttf' if mono else 'SpaceGrotesk.ttf')
    f = ImageFont.truetype(str(path), round(size * SS))
    if not mono:
        f.set_variation_by_axes([weight])
    return f


def background(stats):
    y, x = np.ogrid[:H, :W]
    rgb = np.zeros((H, W, 3)) + [7, 10, 19]
    for cx, cy, sx, sy, color in [
        (925, 110, 300, 210, [0, 23, 35]),
        (996, 387, 279, 174, [24, 9, 44]),
        (0, 0, 422, 244, [6, 10, 14])]:
        rgb += np.exp(-((x-cx)/sx)**2-((y-cy)/sy)**2)[..., None] * color
    base = Image.fromarray(rgb.astype('uint8')).resize((W*SS, H*SS))
    draw = ImageDraw.Draw(base)
    def pts(a):
        return [(round(x*SS),round(y*SS)) for x,y in a]
    def line(a, fill, width=1.6):
        draw.line(pts(a), fill=fill, width=round(width*SS), joint='curve')
    def label(x,y,value,f,color):
        draw.text((x*SS, y*SS),value,font=f,fill=color,anchor='ls')
    rng = np.random.default_rng(23)
    for _ in range(405):
        a,b = rng.uniform(560, W), rng.uniform(0,H)
        r = rng.uniform(0.3,1.15)
        intensity = int(rng.uniform(45,181) * min(1,(a-560)/250))
        draw.ellipse(pts([(a-r,b-r),(a+r,b+r)]),fill=(intensity,intensity+13,intensity+27))
    for a in range(720, W, 112):
        for b in range(62, H, 112):
            line([(a-4,b),(a+4,b)], '#385161',1)
            line([(a,b-4),(a,b+4)], '#385161',1)
    for i,c in enumerate(['#76ffdc','#59c4ff','#a594ff']):
        u = 64+i*12
        draw.polygon(pts([(u,100),(u+10,78),(u+17,78),(u+7,100)]),fill=c)
    for i,char in enumerate(ROLE):
        label(121+i*14.7,96,char,font(20,mono=True),MINT)


    label(64,259,MOTTO,font(29,430),'#bbc9de')
    line([(65,308),(646,308)], '#2b3549',1)
    for i,(name,n) in enumerate(zip(['Projects','Stars','Forks'],stats)):
        u = [65,295,488][i]
        cy = 369
        icon = ['#76ffdc','#7bcaff','#bbabff'][i]
        if i == 0:
            line([(u,cy+9),(u,cy-12),(u+19,cy-12),(u+19,cy+12),(u+3,cy+12),
                  (u,cy+9),(u+3,cy+6),(u+19,cy+6)],icon,2)
            line([(u+5,cy-7),(u+5,cy+1)],icon,2)
        elif i == 1:
            line([(u+11+math.sin(t*math.pi/5)*[14,7][t%2],cy-math.cos(t*math.pi/5)*[14,7][t%2])
                  for t in range(11)],icon,2)
        else:
            line([(u+2,cy-6),(u+2,cy-2),(u+11,cy+2),(u+20,cy-2),(u+20,cy-6)],icon,2)
            line([(u+11,cy+2),(u+11,cy+8)],icon,2)
            for a,b in [(2,-9),(20,-9),(11,11)]:
                draw.ellipse(pts([(u+a-3.2,cy+b-3.2),(u+a+3.2,cy+b+3.2)]),outline=icon,width=2*SS)
        f = font(34,650)
        label(u+38,380,str(n),f,'#f4f7ff')
        label(u+48+f.getlength(str(n))/SS,378,name,font(23,480),'#b4c3d9')
    return base.resize((W,H),Image.Resampling.LANCZOS)


# Parallel strands around a trefoil. Use an orthogonal frame along the curve
# so every strand keeps its own depth at the three crossings.
def sculpture():
    N, K = 480, 58
    t = np.arange(N)*math.tau/N
    s,c = np.sin, np.cos
    path = np.column_stack((s(t)+2*s(2*t),c(t)-2*c(2*t),-1.28*s(3*t)))
    def unit(a):
        return a / np.linalg.norm(a, axis=1, keepdims=True)
    tangent = unit(np.roll(path,-1,axis=0) - np.roll(path,1,axis=0))
    normal = unit(np.cross(tangent,[0,0,1]))
    binormal = np.cross(tangent,normal)
    a = np.arange(K)[:,None]*math.tau/K
    twist = a+2*t+0.35*s(3*t)
    width = 0.56+0.14*s(3*t+0.4)
    p = (path + (width*c(twist))[...,None]*normal
         + (0.36*s(twist))[...,None]*binormal)
    angle = 0.33
    x,y,z = p.transpose(2,0,1)
    px,py = x*c(angle)-y*s(angle), x*s(angle)+y*c(angle)
    px = (px-(px.max()+px.min())/2)*68+937
    py = (py-(py.max()+py.min())/2)*64+230
    coords = np.stack([px,py],axis=-1)
    hue = (0.30+0.54*py/H - 0.24*(px-930)/380 + 0.14*s(twist+0.8) + 0.09*c(t*3))
    inks = [[255,239,205],[105,255,207],[32,234,255],[59,138,255],[121,77,255],[245,123,236],[255,184,124]]
    rgb = np.stack([np.interp(hue,[0.1,0.28,0.43,0.55,0.68,0.79,0.91],ch) for ch in zip(*inks)],axis=-1)
    power = (0.27+0.49*(0.5+0.5*s(7*a+3*t))**2+0.23*c(a*11)**8
             + 0.55*(0.5+0.5*c(twist-0.25))**12) * (0.87+0.13*z)
    colors = np.clip(rgb*power[...,None]+90*power[...,None]**6,0,255).astype('uint8')
    order = np.argsort(z.ravel())
    coords[...,0] -= 690
    lines = np.concatenate((coords,np.roll(coords,-1,axis=1)),axis=-1)
    lines = np.rint(lines*SS).astype(int).reshape(-1,4)[order].tolist()
    colors = colors.reshape(-1,3)[order]
    w = np.broadcast_to(np.where(np.arange(K)[:,None]%7==0,4,2),z.shape).ravel()[order]
    return lines, colors, w.tolist(), (np.tile(t,K)[order]), order//N


def render(scene,phase):
    lines, colors, widths, t, k = scene
    canvas = Image.new('RGB', ((W-690)*SS, H*SS))
    d = ImageDraw.Draw(canvas)
    pulse = (0.5+0.5*np.cos(3*t-math.tau*phase+k*0.018))**26
    gain = (0.92 + 1.1*pulse[:,None])
    palette = np.minimum(255, np.asarray(colors)*gain+130*pulse[:,None]**3).astype('uint8').tolist()
    for xy, color, width in zip(lines,palette,widths):
        d.line(xy,fill=tuple(color),width=width)
    layer = canvas.resize((W-690,H),Image.Resampling.LANCZOS)
    glow = layer.filter(ImageFilter.GaussianBlur(5))
    halo = layer.filter(ImageFilter.GaussianBlur(21))
    halo.paste((0,0,0), (0,0,24,H), Image.fromarray(np.tile(np.linspace(255,0,24,dtype='uint8'),(H,1))))
    return ImageChops.add(ImageChops.add(layer,glow.point(lambda a:a*0.57)),halo.point(lambda a:a*0.5))


def panel(base, state):
    """A fictional C# boundary check. No project source or CI results are read."""
    im = base.crop((690, 0, W, H)).resize(((W-690)*SS,H*SS))
    d = ImageDraw.Draw(im)
    def box(x,y,a,b,r,fill,stroke=None):
        d.rounded_rectangle(tuple(i*SS for i in (x,y,a,b)), r*SS, fill, stroke, SS)
    def text(x,y,s,col,size=21):
        d.text((x*SS,y*SS),s,font=font(size,mono=True),fill=col,anchor='ls')
    edge = '#304058'
    gray = '#91a8c4'
    white = '#e3ebff'
    red = '#ff819b'
    lilac = '#beabff'
    blue = '#71ccff'
    box(13,41,467,419,17,'#0d1525',edge)
    box(14,107,466,108,0,edge)
    box(14,340,466,341,0,edge)
    text(40,82,'C#',lilac,22)
    text(85,82,'Battery.cs',white,22)
    for i in range(3):
        x = 399+i*19
        box(x,71,x+8,79,4,[MINT,blue,lilac][i])
    if state != 'scan':
        box(14,255,466,294,0,'#331c2e' if state=='fail' else '#0c302f')
        box(14,255,17,294,0,red if state=='fail' else MINT)
    lines = [
        [('bool ',lilac),('Valid',blue),('(',white),('int ',lilac),('level)',white)],
        [('{',gray)],
        [('  return ',lilac),('level >= ',white),('0',MINT)],
        [('      && level ',white),('<= ' if state=='pass' else '< ',{'scan':white,'fail':red,'pass':MINT}[state]),('100',MINT),(';',white)],
        [('}',gray)]
    ]
    mono = font(24, mono=True)
    for i,row in enumerate(lines):
        y = 155+42*i
        text(39,y,str(i+1),'#738ba8',19)
        x = 81*SS
        for token, color in row:
            d.text((round(x),y*SS),token,font=mono,fill=color,anchor='ls')
            x += mono.getlength(token)
    if state == 'fail':
        box(295,286,314,288,0,red)
    if state == 'scan':
        text(40,387,'TEST',blue,21)
        text(126,387,'0% to 100% inclusive',gray,21)
    else:
        fail = state == 'fail'
        text(40,387,'FAIL' if fail else 'PASS',red if fail else MINT,21)
        text(126,387,'Valid(100) = '+('false' if fail else 'true'),white,21)
    return im.resize((W-690,H),Image.Resampling.LANCZOS)


def beam(im, y, x0, x1):
    """Horizontal laser with a narrow hot core and a soft cyan falloff."""
    yy,xx = np.ogrid[-40:41, 0:x1-x0]
    spread = np.sin(np.pi*xx/(x1-x0))**0.38
    energy = (1.8*np.exp(-(yy/1.35)**2)+0.61*np.exp(-abs(yy)/9))*spread
    color = np.clip(energy[...,None]*[96,245,245],0,255).astype('uint8')
    area = (x0,y-40,x1,y+41)
    im.paste(ImageChops.add(im.crop(area),Image.fromarray(color)),area)


def lettering():
    mask = Image.new('L',(690*SS,300*SS))
    ImageDraw.Draw(mask).text((58*SS,205*SS),USER,255,font(91,700),anchor='ls')
    mask = mask.resize((690,300),Image.Resampling.LANCZOS)
    y,x = np.where(np.asarray(mask)>150)
    rng = np.random.default_rng(107)
    idx = rng.choice(len(x),size=min(3800,len(x)),replace=False)
    x,y = x[idx],y[idx]
    return mask, (x,y,rng.uniform(0,1,len(x)),rng.normal(size=len(x)))


def particles(img, lettering_data, f):
    mask, (x,y,r,z) = lettering_data
    if f < 67 or f >= 113:
        img.paste('#f3f7ff',(0,0,690,300),mask)
        return
    # The stream converges at the failed operator, then fills each letter.
    returning = f >= 85
    t = (f-85)/28 if returning else (85-f)/18
    delay = 0.27*r+0.23*x/660
    w = np.clip((t-delay)/0.5,0,1)
    w = w*w*(3-2*w)
    arc = np.sin(np.pi*w)
    px = 994+(x-994)*w+arc*19*z
    py = 274+(y-274)*w+arc*(-49+13*np.tanh(z)+11*np.sin(8*r+6*w))
    # Bring in the solid letterforms behind the particles, left to right.
    xs = np.arange(690)
    alpha = np.clip((t-0.64-0.25*xs/660)/0.11,0,1)
    alpha = alpha*alpha*(3-2*alpha)
    visible = Image.fromarray((np.asarray(mask)*alpha).astype('uint8'))
    img.paste('#f3f7ff',(0,0,690,300),visible)
    light = Image.new('RGB',(W,H))
    draw = ImageDraw.Draw(light)
    ink = ['#94aaff','#52cfff','#77ffe2','#d6ffff'] if returning else ['#928eff','#bc9cff','#ff90b8','#fff0fc']
    idx = np.where((w>0.001) & (w<1))[0]
    for i in idx:
        a,b = round(px[i]),round(py[i])
        color = ink[(i*7)%4]
        draw.line((a,b,a+int((1+7*r[i]**5)*arc[i]),b),fill=color,width=1+int(r[i]>.83))
    landed = (w>=1)&(alpha[x]<1)
    draw.point(list(zip(x[landed].tolist(),y[landed].tolist())),fill='#cdfbff')
    glow = light.filter(ImageFilter.GaussianBlur(4))
    img.paste(ImageChops.add(img,ImageChops.add(light,glow)))


def animation(stats):
    base = background(stats)
    right = base.crop((690,0,W,H))
    artwork = sculpture()
    letters = lettering()
    panels = {s:panel(base,s) for s in ('scan','fail','pass')}
    still = ImageChops.add(right,render(artwork,0))
    def frame(f):
        im = base.copy()
        if f<32 or f>=124:
            phase = ((f+20)%FRAMES)/52
            im.paste(ImageChops.add(right,render(artwork,phase)),(690,0))
        elif f<45 or f>=111:
            opening = f<45
            y = int(460*((f-31) if opening else (123-f))/14)
            p = panels['scan' if opening else 'pass'].copy()
            p.paste(still.crop((0,y,W-690,H)),(0,y))
            beam(p,y,0,W-690)
            im.paste(p,(690,0))
        else:
            state = 'scan' if f<61 else ('fail' if f<85 else 'pass')
            p = panels[state].copy()
            if f<=61:
                beam(p,116+10*(f-45),13,467)
            im.paste(p,(690,0))
        particles(im,letters,f)
        return im
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--still',action='store_true')
    args = parser.parse_args()
    stats = metrics()
    print('Original public repos, stars, forks:',stats,flush=True)
    frame = animation(stats)
    first = frame(0)
    first.save(ROOT/'profile.png')
    if args.still:
        return
    # Keep the same palette throughout, including the short red and green cues.
    samples = Image.new('RGB',(W,H*3))
    for i,f in enumerate((0,67,99)):
        samples.paste(frame(f),(0,i*H))
    accents = [MINT,'#59c4ff','#a594ff','#f3f7ff','#bbc9de','#f4f7ff',
               '#b4c3d9','#2b3549','#7bcaff','#ff819b','#331c2e','#0c302f',
               '#0d1525','#71ccff','#beabff','#e3ebff','#91a8c4']
    count = 255-len(accents)
    pal = samples.quantize(colors=count,method=Image.Quantize.MEDIANCUT)
    pal.putpalette(pal.getpalette()[:count*3]+list(b''.join(bytes.fromhex(s[1:]) for s in accents)))
    frames = [frame(i).quantize(palette=pal,dither=Image.Dither.NONE) for i in range(FRAMES)]
    frames[0].save(ROOT/'profile.gif',save_all=True,append_images=frames[1:],
                   duration=70,loop=0,disposal=1,optimize=True)


if __name__ == '__main__':
    main()
