"""Local CT evidence viewer. Only the code belongs in a software-only release."""

import base64
import csv
import json

import numpy as np

from ct_check import ncc
from ct_chunks import read
from ct_control import control_crop
from legacy import ROOT, load


def evidence(row):
    source, (y, x) = read(row, "source")
    template = source[:, y - 15 : y + 16, x - 15 : x + 16]
    item = load(ROOT / "pairs.json")[row["index"]]
    frames = [template]
    scores = [1.0]
    shifts = [0]
    centers = [row["source"]]
    for k in ("source", "resize", "prediction"):
        cube = control_crop(row, k)
        corr = ncc(cube, template).ravel()
        z = int(np.argmax(corr))
        frames.append(cube[z : z + len(template)])
        scores.append(round(float(corr[z]), 6))
        shifts.append(z + 3 - len(cube) // 2)
        centers.append(np.rint(row[k]).astype(int).tolist())
    return dict(
        sample=item["sample"],
        segment=item["id"],
        index=row["index"],
        scores=scores,
        shifts=shifts,
        centers=centers,
        data=base64.b64encode(np.stack(frames).tobytes()).decode("ascii"),
    )


PAGE = """<!DOCTYPE html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Vesuvius CT registration evidence</title>
<style>
* {box-sizing:border-box} body{margin:0;background:#f5f4ef;color:#202924;
font:16px/1.55 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1100px;margin:auto;padding:3.5rem 1.1rem}
.supra{color:#246056;letter-spacing:.12em;font-size:12px;font-weight:700}
h1{font:normal clamp(27px,5vw,46px)/1.12 Georgia,serif;margin:.5rem 0 1rem}
p{max-width:80ch} nav,aside{display:flex;flex-wrap:wrap;gap:.8rem;align-items:center}
nav{margin:1.7rem 0 1rem}button,select{font:inherit;padding:.5rem .7rem;background:white;
color:inherit;max-width:100%;border:1px solid #a3aca7;border-radius:.2rem}
button{cursor:pointer}button:disabled{opacity:.4}
section{display:grid;grid-template-columns:repeat(4,1fr);gap:1rem;margin:1.5rem 0}
figure{margin:0;min-width:0}canvas{width:100%;display:block;image-rendering:pixelated}
small,footer{font-size:13px;color:#45504a}footer{margin-top:2.1rem;border-top:1px solid #bec3bc;padding-top:.9rem}
figcaption{line-height:1.7;margin:.5rem 0}figcaption b{font-size:1.35rem;display:block}
a{color:#195c52}figure:last-child b{color:#135b4f}input{accent-color:#135b4f}
@media(max-width:740px){section{grid-template-columns:1fr 1fr}main{padding-top:2rem}}
</style>
<main>
<div class="supra">VESUVIUS CHALLENGE &nbsp; / &nbsp; LOCAL RESEARCH REVIEW</div>
<h1>Do the annotated positions still line up?</h1>
<p>Each source window contains an annotated ink pixel at its center. The other panels
show the same scan on its revised grid at three proposed coordinates.
Each column selects its best depth offset using all seven planes together.</p>
<nav><button id="prev">Previous</button><select id="sample" aria-label="Ink position"></select>
<button id="next">Next</button><span id="num"></span></nav>
<aside><label>Plane <input type="range" min="0" max="6" value="3" id="plane"> <output id="depth"></output></label>
<label><input type="checkbox" id="gain"> Stretch contrast equally in all panels</label></aside>
<section id="grid"></section>
<p>Scores give normalized correlation with the original 7 × 31 × 31 window. Lateral
coordinates are fixed. Higher values mean closer CT texture agreement. The contrast
control affects only the display. Pixel order is row, column.</p>
<p id="summary"></p>
<footer>Local dataset excerpt. Derived from Vesuvius Challenge — CT Scans of Herculaneum Papyri.
See the <a href="https://scrollprize.org/data#how-to-cite">data attribution</a> and
<a href="https://creativecommons.org/licenses/by-nc/4.0/">CC BY-NC 4.0</a>.
Keep this file separate from a software-only release.</footer>
</main>
<script>
const rows = __DATA__;
const el=id=>document.getElementById(id);
const menu=el('sample');
const panels=['Original render','Same pixel','Scaled canvas','Projected surface'];
rows.forEach((r,i)=>{
 const o=document.createElement('option');
 o.value=i;o.textContent=r.sample+' · '+r.segment+' · '+(i%3+1);
 menu.appendChild(o);
});
function paint(){
 const index=Number(menu.value),r=rows[index],k=Number(el('plane').value);
 const values=Uint8Array.from(atob(r.data),c=>c.charCodeAt(0));
 let low=0,high=255;
 if(el('gain').checked){
  const sorted=values.slice().sort();
  low=sorted[Math.floor(.01*sorted.length)];
  high=sorted[Math.floor(.99*sorted.length)];
 }
 el('depth').value=(k+1)+' / 7';
 el('num').textContent=(index+1)+' of '+rows.length;
 el('prev').disabled=(index===0);el('next').disabled=(index===rows.length-1);
 el('grid').replaceChildren();
 panels.forEach((label,j)=>{
  const box=document.createElement('figure'),canvas=document.createElement('canvas');
  canvas.width=31;canvas.height=31;
  const ctx=canvas.getContext('2d'),im=ctx.createImageData(31,31);
  for(let i=0;i<961;i++){
   const v=(values[(j*7+k)*961+i]-low)*255/Math.max(1,high-low);
   im.data.set([v,v,v,255],i*4);
  }
  ctx.putImageData(im,0,0);
  const caption=document.createElement('figcaption');
  caption.textContent=label;
  const score=document.createElement('b'),meta=document.createElement('small');
  score.textContent=j?r.scores[j].toFixed(4):'Reference';
  meta.textContent='('+r.centers[j].join(', ')+') · Δz '+r.shifts[j];
  caption.append(score,meta);box.append(canvas,caption);el('grid').appendChild(box);
 });
}
el('sample').onchange=el('plane').oninput=el('gain').onchange=paint;
el('prev').onclick=()=>{menu.selectedIndex--;paint()};
el('next').onclick=()=>{menu.selectedIndex++;paint()};
const wins=rows.filter(r=>r.scores[3]>r.scores[2]).length;
const ties=rows.filter(r=>r.scores[3]===r.scores[2]).length;
el('summary').textContent='Across '+rows.length+' sampled positions, projection scored higher than scaling at '
 +wins+' and tied at '+ties+'. The sample covers interior ink pixels on 16 surfaces. It cannot establish annotation accuracy at seams or outside these windows.';
paint();
</script></html>"""


def main():
    rows = [evidence(r) for entry in load(ROOT / "anchors.json") for r in entry["anchors"]]
    with (ROOT / "ct_control.csv").open(encoding="utf8", newline="") as f:
        controls = list(csv.DictReader(f))
    for r, c in zip(rows, controls, strict=True):
        if r["scores"][1:] != [float(c[k]) for k in ("identity", "resize", "geometry")]:
            raise ValueError("Control scores and displayed stacks differ")
    data = json.dumps(rows, separators=(",", ":")).replace("<", "\\u003c")
    path = ROOT / "review-local.html"
    path.write_text(PAGE.replace("__DATA__", data), encoding="utf-8")
    print(len(rows), "windows. Local file bytes", path.stat().st_size)


if __name__ == "__main__":
    main()
