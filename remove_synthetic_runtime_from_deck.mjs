import fs from 'node:fs/promises';
import path from 'node:path';
import { FileBlob, PresentationFile } from 'file:///C:/Program%20Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1218-836-0_26.1218.836.0_x64__3k8sg7r9htsxt/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs';

const source = 'final_submission/CSE499_Final_Presentation_Final.pptx';
const out = '.presentation-draft/final-no-synthetic-runtime.pptx';
const p = await PresentationFile.importPptx(await FileBlob.load(source));
const s = p.slides.items[7];
const setText = (oldText, value) => { const sh=s.shapes.items.find(x=>String(x.text ?? '')===oldText); if(!sh) throw new Error(`Missing text: ${oldText}`); sh.text=value; };
const addBox = (x,y,w,h,fill,line) => s.shapes.add({geometry:'roundRect',position:{left:x,top:y,width:w,height:h},fill,borderRadius:18,line:{style:'solid',fill:line,width:1}});
const addText = (text,x,y,w,h,size,color,bold=false,name='textbox') => { const t=s.shapes.add({geometry:'textbox',name,position:{left:x,top:y,width:w,height:h},fill:'none',line:{style:'solid',fill:'none',width:0}}); t.text=text; t.text.insets=0; t.text.style={fontSize:`${size}pt`,color,bold,typeface:'Arial'}; return t; };

setText('Promising on cache hits, but end-to-end latency still needs work','Full runtime benchmarking is pending');
setText('The next engineering step is to turn improved locality into actual overlap and lower TPOT','The removed synthetic runtime sanity test is not used as evidence');

for (const sh of [...s.shapes.items]) { const pos=sh.position; if(pos.left < 650 && pos.top >= 200 && pos.top <= 520) sh.delete(); }

addBox(74,220,540,300,'#111C2E','#38BDF8');
addText('Evidence used today',104,250,420,28,18,'#38BDF8',true);
addText('Trace-driven simulator',104,310,420,28,22,'#F8FAFC',true);
addText('Real OLMoE router traces\n25% / 50% / 75% fixed budgets\n50% shrinking-VRAM sweep',104,352,430,92,15,'#A9B7C9');
addText('Authoritative files',104,470,180,20,12,'#FBBF24',true);
addText('results/real_benchmark_results.json\nresults/sim_results.json',290,464,270,38,12,'#F8FAFC');

setText('What improved','Prepared benchmark');
setText('96.81% hit rate','5 methods');
setText('30 async prefetches • 4.96 GB peak VRAM','Naive • LRU • LFU • Cost-Aware • KVFlash');
setText('What remains','Run status');
setText('2,645 ms/token','PENDING');
setText('vs. 2,513 ms/token for LRU in the current prototype','Run when sufficient RAM is available on the RTX 5060 laptop');
setText('Profile overlap and synchronization • deploy the MFlashKV-inspired admission policy in the async runtime • complete Qwen1.5-MoE and 16 GB T4 runs','Profile overlap and synchronization • run all five policies against real traces • complete Qwen1.5-MoE and 16 GB T4 runs');
setText('Source: results/runtime_benchmark.json; results/quant_baseline.json; progress_summary.md','Source: results/real_benchmark_results.json; results/sim_results.json');
s.speakerNotes.append('\nThe previous async runtime sanity test was synthetic and has been removed from the evidence base. Do not quote TPOT from that test. Full runtime benchmarking for all five policies is pending until the laptop has sufficient RAM.');

await fs.mkdir(path.dirname(out),{recursive:true});
const pptx=await PresentationFile.exportPptx(p); await pptx.save(out); console.log(JSON.stringify({source,out},null,2));
