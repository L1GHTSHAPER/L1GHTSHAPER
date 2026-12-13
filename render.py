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
FRAMES = 56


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
    display = font(91,700)
    label(58,205,USER,display,'#f3f7ff')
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--still',action='store_true')
    args = parser.parse_args()
    stats = metrics()
    print('Original public repos, stars, forks:',stats,flush=True)
    base = background(stats)
    scene = sculpture()
    def frame(i):
        result = base.copy()
        result.paste(ImageChops.add(base.crop((690,0,W,H)),render(scene,i/FRAMES)),(690,0))
        return result
    first = frame(0)
    first.save(ROOT/'profile.png')
    if args.still:
        return
    pal = first.quantize(colors=246, method=Image.Quantize.MEDIANCUT)
    accents = [MINT, '#59c4ff', '#a594ff', '#f3f7ff', '#bbc9de',
               '#f4f7ff', '#b4c3d9', '#2b3549', '#7bcaff']
    pal.putpalette(pal.getpalette()[:246*3] + list(b''.join(bytes.fromhex(x[1:]) for x in accents)))
    frames = [frame(i).quantize(palette=pal,dither=Image.Dither.NONE) for i in range(FRAMES)]
    frames[0].save(ROOT/'profile.gif',save_all=True,append_images=frames[1:],
                   duration=70,loop=0,disposal=1,optimize=True)


if __name__ == '__main__':
    main()
