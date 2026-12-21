import fs from 'node:fs/promises';
import path from 'node:path';
import { FileBlob, PresentationFile } from 'file:///C:/Program%20Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1218-836-0_26.1218.836.0_x64__3k8sg7r9htsxt/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs';

const source = '.presentation-draft/five-methods-edited.pptx';
const out = '.presentation-draft/five-methods-reordered.pptx';
const p = await PresentationFile.importPptx(await FileBlob.load(source));
const s = p.slides.items[6];
const setText = (id, value) => { p.resolve(id).text = value; };
const setPos = (id, left, top, width, height) => { p.resolve(id).position = {left, top, width, height}; };
const bar = (id, x, value) => { const h=value/100*250; setPos(id,x,502-h,24,h); };
const lab = (id, x, value) => { setPos(id,x-6,502-value/100*250-20,36,16); setText(id,value.toFixed(1)); };
const baseXs=[174,364,554];
const vals=[
  [85.33,87.87,88.66,89.38,89.38],
  [75.21,75.55,80.40,81.16,81.13],
  [70.92,75.09,80.41,81.54,81.32],
];
const bars=[
  ['sh/q143ylov','sh/f2d0b6lc','sh/id4ju1oz','sh/hczmhoz2','sh/4fm1wb6p'],
  ['sh/2x8nqp83','sh/d4f2t0nm','sh/f6xkvq5c','sh/7mx4buh0','sh/ozq5szq9'],
  ['sh/ulc7qdsj','sh/b2h4nupk','sh/lsj6t47m','sh/tofmd4z6','sh/wneps3ap'],
];
const labels=[
  ['sh/r2dkrq5g','sh/eh4jil4r','sh/jedkn654','sh/6loni90f','sh/50v2pgna'],
  ['sh/x4j6p47q','sh/e5o32lor','sh/p0zmlk7u','sh/8n65kzil','sh/nyh4jupo'],
  ['sh/vm58zi94','sh/a18nup8z','sh/kra50jqh','sh/yh4nep0j','sh/honq18ru'],
];
for(let i=0;i<3;i++) for(let j=0;j<5;j++){ bar(bars[i][j],baseXs[i]+j*30,vals[i][j]); lab(labels[i][j],baseXs[i]+j*30,vals[i][j]); }

// Legend order: Naive Prefetch → LRU → LFU → Standard Cost-aware → KVFlash.
const legendShapes=['sh/8jupo3ad','sh/mxc7mts7','sh/sfy907ah','sh/jix47uho','sh/na9sz6tk'];
const legendTexts=['sh/9k3qx8ry','sh/7yl8vy9s','sh/tg7q9sr2','sh/1c3qdsj6','sh/290bq1cz'];
const legendFills=['#FB7185','#64748B','#94A3B8','#A78BFA','#38BDF8'];
const legendLabels=['Naive Prefetch','LRU','LFU','Standard cost-aware','KVFlash'];
for(let i=0;i<5;i++){ p.resolve(legendShapes[i]).fill=legendFills[i]; setText(legendTexts[i],legendLabels[i]); }
setText('sh/cb2tkvap','At 50% fixed cache, KVFlash and cost-aware lead');

await fs.mkdir(path.dirname(out),{recursive:true});
const pptx=await PresentationFile.exportPptx(p); await pptx.save(out); console.log(JSON.stringify({source,out},null,2));
