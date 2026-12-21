import fs from 'node:fs/promises';
import path from 'node:path';
import { FileBlob, PresentationFile } from 'file:///C:/Program%20Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1218-836-0_26.1218.836.0_x64__3k8sg7r9htsxt/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs';

const source = 'final_submission/CSE499_Final_Presentation_MFlashKV_Inspired.pptx';
const out = '.presentation-draft/five-methods-edited.pptx';
const p = await PresentationFile.importPptx(await FileBlob.load(source));
const s = p.slides.items[6];
const setText = (id, value) => { p.resolve(id).text = value; };
const setPos = (id, left, top, width, height) => { p.resolve(id).position = {left, top, width, height}; };
const addText = (text, x, y, w, h, size=8.5, color='#F8FAFC', bold=true, name='barlabel') => {
  const t = s.shapes.add({geometry:'textbox', name, position:{left:x,top:y,width:w,height:h}, fill:'none', line:{style:'solid',fill:'none',width:0}});
  t.text = text; t.text.insets = 0; t.text.style = {fontSize:`${size}pt`, color, bold, typeface:'Arial', alignment:'center'}; return t;
};
const addBar = (x, value, fill) => {
  const h = value/100*250, y = 502-h;
  return s.shapes.add({geometry:'roundRect', position:{left:x,top:y,width:24,height:h}, fill, borderRadius:5, line:{style:'solid',fill:'none',width:0}});
};
const colors = { lru:'#64748B', lfu:'#94A3B8', cost:'#A78BFA', robust:'#38BDF8', naive:'#FB7185' };
const baseXs = [174,364,554];
const values = [
  [87.87,88.66,89.38,89.38,85.33],
  [75.55,80.40,81.16,81.13,75.21],
  [75.09,80.41,81.54,81.32,70.92],
];
const existingBars = [
  ['sh/f2d0b6lc','sh/id4ju1oz','sh/4fm1wb6p','sh/q143ylov'],
  ['sh/d4f2t0nm','sh/f6xkvq5c','sh/ozq5szq9','sh/2x8nqp83'],
  ['sh/b2h4nupk','sh/lsj6t47m','sh/wneps3ap','sh/ulc7qdsj'],
];
const existingLabels = [
  ['sh/eh4jil4r','sh/jedkn654','sh/50v2pgna','sh/r2dkrq5g'],
  ['sh/e5o32lor','sh/p0zmlk7u','sh/nyh4jupo','sh/x4j6p47q'],
  ['sh/a18nup8z','sh/kra50jqh','sh/honq18ru','sh/vm58zi94'],
];
const fills = [colors.lru, colors.lfu, colors.cost, colors.robust, colors.naive];
for (let i=0;i<3;i++) {
  const bx = baseXs[i];
  const oldBarIds = existingBars[i], oldLabelIds = existingLabels[i];
  // Keep LRU/LFU, add standard cost-aware, move robust and naive one slot right.
  setPos(oldBarIds[0], bx, 502-values[i][0]/100*250, 24, values[i][0]/100*250);
  setPos(oldBarIds[1], bx+30, 502-values[i][1]/100*250, 24, values[i][1]/100*250);
  setPos(oldBarIds[2], bx+90, 502-values[i][3]/100*250, 24, values[i][3]/100*250);
  setPos(oldBarIds[3], bx+120, 502-values[i][4]/100*250, 24, values[i][4]/100*250);
  setPos(oldLabelIds[0], bx-6, 502-values[i][0]/100*250-20, 36, 16); setText(oldLabelIds[0], values[i][0].toFixed(1));
  setPos(oldLabelIds[1], bx+24, 502-values[i][1]/100*250-20, 36, 16); setText(oldLabelIds[1], values[i][1].toFixed(1));
  setPos(oldLabelIds[2], bx+84, 502-values[i][3]/100*250-20, 36, 16); setText(oldLabelIds[2], values[i][3].toFixed(1));
  setPos(oldLabelIds[3], bx+114, 502-values[i][4]/100*250-20, 36, 16); setText(oldLabelIds[3], values[i][4].toFixed(1));
  addBar(bx+60, values[i][2], colors.cost);
  addText(values[i][2].toFixed(1), bx+54, 502-values[i][2]/100*250-20, 36, 16);
}

// Five-item legend; preserve the existing legend objects and add one item.
setText('sh/tg7q9sr2', 'Cost-aware');
setPos('sh/na9sz6tk', 704, 560, 10, 10); setPos('sh/290bq1cz', 720, 555, 120, 18); setText('sh/290bq1cz','Naive prefetch');
const rb = s.shapes.add({geometry:'roundRect', position:{left:554,top:560,width:10,height:10}, fill:colors.robust, borderRadius:3, line:{style:'solid',fill:'none',width:0}});
addText('Robust cost-aware', 570, 555, 130, 18, 10, '#A9B7C9', false, 'legend');
setText('sh/cf2twbu1', 'False-prefetch control');
setText('sh/ripsrmtc', '0–5');
setText('sh/6hgbihcr', 'standard: 0–5\nrobust: 0–4 false prefetches');

await fs.mkdir(path.dirname(out), {recursive:true});
const pptx = await PresentationFile.exportPptx(p);
await pptx.save(out);
console.log(JSON.stringify({source,out},null,2));
