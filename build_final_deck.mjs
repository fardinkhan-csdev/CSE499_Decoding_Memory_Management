import fs from 'node:fs/promises';
import path from 'node:path';
import { Presentation, PresentationFile } from 'file:///C:/Program%20Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1218-836-0_26.1218.836.0_x64__3k8sg7r9htsxt/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs';

const W = 1280, H = 720;
const C = {
  bg: '#0B1220', panel: '#111C2E', panel2: '#16253A', white: '#F8FAFC', muted: '#A9B7C9',
  cyan: '#38BDF8', teal: '#2DD4BF', gold: '#FBBF24', coral: '#FB7185', green: '#4ADE80', red: '#F87171', grid: '#26364D'
};
const FONT = 'Arial';
const deck = Presentation.create({ slideSize: { width: W, height: H } });
const outDir = path.resolve('.presentation-draft');
await fs.mkdir(outDir, { recursive: true });

function lineNone() { return { style: 'solid', fill: 'none', width: 0 }; }
function box(slide, x, y, w, h, fill, radius = 18, lineFill = 'none') {
  return slide.shapes.add({ geometry: 'roundRect', position: { left:x, top:y, width:w, height:h }, fill, borderRadius: radius, line: { style:'solid', fill: lineFill, width: lineFill === 'none' ? 0 : 1 } });
}
function txt(slide, text, x, y, w, h, size=18, color=C.white, bold=false, name='textbox', align='left') {
  const s = slide.shapes.add({ geometry:'textbox', name, position:{left:x,top:y,width:w,height:h}, fill:'none', line:lineNone() });
  s.text = text; s.text.insets = 0; s.text.style = { fontSize:`${size}pt`, color, bold, typeface:FONT, alignment:align };
  return s;
}
function title(slide, kicker, head, sub='') {
  txt(slide, kicker.toUpperCase(), 64, 38, 600, 22, 11, C.cyan, true, 'Kicker');
  txt(slide, head, 64, 66, 1120, 54, 27, C.white, true, 'Title');
  if (sub) txt(slide, sub, 64, 126, 1120, 30, 14, C.muted, false, 'Subtitle');
  slide.shapes.add({ geometry:'line', position:{left:64,top:168,width:1152,height:0}, fill:'none', line:{style:'solid',fill:C.grid,width:1} });
}
function footer(slide, source) {
  txt(slide, source, 64, 690, 1100, 14, 8.5, '#7890AB', false, 'Source');
}
function note(slide, text) { slide.speakerNotes.text = text; slide.speakerNotes.setVisible(true); }
function bullet(slide, label, body, x, y, w, accent=C.cyan) {
  box(slide, x, y+3, 7, 7, accent, 4);
  txt(slide, label, x+18, y, w, 23, 15, C.white, true);
  txt(slide, body, x+18, y+25, w, 42, 12.5, C.muted, false);
}
function metric(slide, value, label, x, y, w, accent=C.cyan) {
  box(slide, x, y, w, 88, C.panel2, 16, C.grid);
  txt(slide, value, x+18, y+14, w-36, 34, 25, accent, true);
  txt(slide, label, x+18, y+53, w-36, 20, 11, C.muted, false);
}

// 1 — What is the project
{
  const s = deck.slides.add(); s.background.fill = C.bg;
  txt(s, 'CSE499A • FINAL PROJECT PRESENTATION', 64, 48, 700, 24, 12, C.cyan, true);
  txt(s, 'Cost-aware expert caching\nfor low-latency MoE decoding', 64, 110, 700, 154, 34, C.white, true, 'Title');
  txt(s, 'A routing-exact runtime that decides what to retain, evict, and prefetch when the GPU cannot hold the full expert pool.', 66, 292, 640, 58, 17, C.muted);
  box(s, 812, 92, 356, 430, C.panel, 24, C.grid);
  txt(s, 'THE PROJECT IN ONE VIEW', 846, 124, 280, 20, 11, C.cyan, true);
  bullet(s, 'Problem', 'MoE models activate only a few experts per token, but loading a missing expert over PCIe stalls decoding.', 846, 170, 280, C.coral);
  bullet(s, 'Solution', 'Use a benefit–cost score to unify cache admission, eviction, and prefetching.', 846, 270, 280, C.teal);
  bullet(s, 'Target', 'OLMoE-1B-7B on an RTX 5060 Laptop with 8 GB VRAM and 16 GB RAM.', 846, 354, 280, C.gold);
  bullet(s, 'Goal', 'Reduce critical-path transfer stalls without changing router decisions or model output.', 846, 438, 280, C.green);
  metric(s, '16 × 64', 'layers × experts per layer; top-8 routing', 64, 424, 180, C.cyan);
  metric(s, '8 GB', 'tight VRAM envelope', 264, 424, 160, C.gold);
  metric(s, '≤ 1 ms', 'measured 4 MB pinned transfer: 0.6101 ms', 444, 424, 230, C.teal);
  txt(s, 'Project team: MD Samiur Rahman Himal • Sharia Sakib • Fardin Khan', 64, 570, 600, 22, 11, C.muted);
  txt(s, 'What is the project', 64, 650, 300, 18, 11, C.white, true);
  footer(s, 'Source: CSE499_Joint_Project_Plan.md; progress_summary.md; results/pcie_benchmark.json');
  note(s, 'Open with the systems problem: sparse compute does not remove the memory bottleneck. The contribution is a unified decision rule for a shrinking expert-cache budget.\n\nSources: CSE499_Joint_Project_Plan.md; progress_summary.md; results/pcie_benchmark.json');
}

// 2 — Design 1: exact implemented architecture
{
  const s = deck.slides.add(); s.background.fill = C.bg; title(s, 'Design', 'Our implemented architecture is a 4-stage decode path', 'OLMoE routing drives a 2-layer lookahead predictor, an async prefetch filter, and a KV-aware expert cache');
  const xs = [66, 356, 646, 936]; const heads = ['1  Decode + trace', '2  2-layer predictor', '3  Async prefetcher', '4  Dynamic cache']; const colors=[C.cyan,C.gold,C.teal,C.coral];
  const bodies = [
    'OLMoE-1B-7B\n16 layers × 64 experts\ntop-8 router selections\nforward hooks log S(l,t)',
    'P(eℓ+d | Sℓ), d ∈ {1,2}\nMarkov transition table\n(or tiny linear probe)\nscore candidates to ℓ+2',
    'Pinned CPU RAM → GPU VRAM\nCUDA copy stream\nnon_blocking=True\nonly if Vprefetch(e) > 0',
    'Bexpert(t) = Vtotal − Vdense − VKV(t)\nVretain(v) decides victim\nKV growth forces eviction\nlayer–expert cache keys'
  ];
  for (let i=0;i<4;i++) { box(s,xs[i],208,250,310,C.panel,18,colors[i]); txt(s,heads[i],xs[i]+18,232,214,26,15,colors[i],true); txt(s,bodies[i],xs[i]+18,282,214,126,13,C.white,false); box(s,xs[i]+18,430,214,42,colors[i],8); txt(s,i===0?'S(l,t) exact':i===1?'lookahead ℓ+2':i===2?'PCIe overlap': 'regret eviction',xs[i]+18,441,214,20,12,C.bg,true,'tag','center'); if(i<3) txt(s,'→',xs[i]+258,330,30,36,26,colors[i],true,'arrow','center'); }
  box(s,66,548,1120,76,'#0F2133',14,C.cyan);
  txt(s,'Actual transfer profile',88,564,190,20,12,C.white,true); txt(s,'0.6101 ms per pinned 4 MB expert',292,562,300,24,17,C.teal,true); txt(s,'KV cache: +124 KB/token',650,562,240,24,15,C.gold,true); txt(s,'8 GB RTX 5060 budget',930,562,220,24,15,C.cyan,true);
  footer(s, 'Source: progress_summary.md; CSE499_Joint_Project_Plan.md; results/pcie_benchmark.json; results/kv_cache_growth.json');
  note(s, 'This is the exact architecture implemented in the project: forward hooks capture the OLMoE router’s exact top-8 selections; a 2-layer Markov transition table predicts candidates up to layer ℓ+2; the prefetcher uses an async CUDA stream and only admits positive-value transfers; the cache shrinks as the KV cache grows and evicts the lowest-retention-value layer–expert pair.\n\nSources: progress_summary.md; CSE499_Joint_Project_Plan.md; results/pcie_benchmark.json; results/kv_cache_growth.json');
}

// 3 — Design 2: what was actually built and evaluated
{
  const s = deck.slides.add(); s.background.fill = C.bg; title(s, 'Design', 'The implementation is a measured runtime plus a trace-driven simulator', 'Every policy sees the same router traces, cache budgets, and workload domains');
  box(s,66,208,340,320,C.panel,18,C.cyan); txt(s,'A  Instrumentation',88,232,280,24,16,C.cyan,true); txt(s,'OLMoE-1B-7B on RTX 5060\nPyTorch forward hooks\nExact expert IDs per layer / step\nCode • math • prose traces\n\nMeasured: PCIe memcpy, KV growth, VRAM',88,280,286,160,14,C.white,false); box(s,88,458,286,38,C.cyan,8); txt(s,'results/*.json + traces/*.json',88,468,286,18,12,C.bg,true,'tag','center');
  box(s,470,208,340,320,C.panel,18,C.gold); txt(s,'B  Policy simulator',492,232,280,24,16,C.gold,true); txt(s,'Same traces replayed at\n25% / 50% / 75% fixed budgets\n50% shrinking VRAM sweep\n\nBaselines:\nOn-demand • LRU • LFU\nStatic hot • naive prefetch\nCost-aware • minimax variant',492,280,286,188,14,C.white,false); box(s,492,480,286,38,C.gold,8); txt(s,'scripts/cache_simulator.py',492,490,286,18,12,C.bg,true,'tag','center');
  box(s,874,208,340,320,C.panel,18,C.teal); txt(s,'C  Runtime prototype',896,232,280,24,16,C.teal,true); txt(s,'Float16 offloaded experts\n24-token decode run\nAsync prefetch count\nPeak VRAM and hit rate\n\nCompared against:\nOn-demand • LRU • Cost-aware\n4-bit all-on-GPU upper bound',896,280,286,176,14,C.white,false); box(s,896,480,286,38,C.teal,8); txt(s,'scripts/run_real_benchmarks.py',896,490,286,18,12,C.bg,true,'tag','center');
  box(s,66,558,1148,68,C.panel2,14,C.grid); txt(s,'Outputs',88,580,100,20,13,C.white,true); txt(s,'hit rate • TPOT • p95 step stall • PCIe traffic • false prefetches • peak VRAM • perplexity / quality checks',210,578,960,22,13,C.muted,false); txt(s,'Current result: simulator wins are clear; runtime overlap still needs optimization.',210,604,800,18,12,C.coral,true);
  footer(s, 'Source: progress_summary.md; scripts/cache_simulator.py; scripts/run_real_benchmarks.py; results/*.json');
  note(s, 'This slide distinguishes the exact artifacts already built. The instrumentation path generated router traces and hardware measurements; the simulator compared policies across fixed and shrinking budgets; the runtime prototype measured real hit rate, TPOT, async prefetches, and peak VRAM.\n\nSources: progress_summary.md; scripts/cache_simulator.py; scripts/run_real_benchmarks.py; results/*.json');
}

// 4 — Impact
{
  const s = deck.slides.add(); s.background.fill = C.bg; title(s, 'Impact', 'A systems optimization with broader resource implications', 'These are project-level implications; social, political, and health outcomes were not directly measured');
  const cards = [
    ['Economic', 'Lower transfer traffic can make capable MoE inference more viable on consumer hardware, reducing dependence on high-end GPUs.', C.gold],
    ['Social', 'Smaller hardware requirements can widen access to local, private experimentation and student research.', C.teal],
    ['Political', 'More efficient local inference supports digital sovereignty and reduces concentration of model access in a few cloud providers.', C.cyan],
    ['Health', 'Less GPU time and lower hardware intensity can reduce energy demand; the project does not claim a clinical or safety benefit.', C.coral]
  ];
  const pos = [[74,216],[638,216],[74,404],[638,404]];
  for (let i=0;i<4;i++) { const [x,y]=pos[i]; box(s,x,y,520,148,C.panel,18,cards[i][2]); txt(s,cards[i][0],x+24,y+22,200,26,19,cards[i][2],true); txt(s,cards[i][1],x+24,y+64,458,60,14,C.white,false); }
  box(s,74,590,1084,48,'#0F2133',14,C.grid);
  txt(s,'Responsible framing: measured benefits are performance and memory-system results, not claims about downstream social or health outcomes.',98,605,1030,20,12,C.muted,false);
  footer(s, 'Source: project interpretation grounded in progress_summary.md and results/*.json');
  note(s, 'Frame these as implications, not measured outcomes. The project directly measures memory, transfer, cache, and latency behavior; the economic, social, political, and health sections describe plausible implications and limits.\n\nSources: progress_summary.md; results/*.json');
}

// 5 — Ethics
{
  const s = deck.slides.add(); s.background.fill = C.bg; title(s, 'Ethics & professional responsibility', 'The design protects correctness, transparency, and reproducibility', 'The runtime is optimized around the model’s decisions rather than silently changing them');
  const rows = [
    ['Correctness', 'Keep exact router selections and compare against a fully resident reference where feasible.', C.green],
    ['Honest reporting', 'Separate simulator wins from the current runtime result: high hit rate did not yet translate into lower TPOT.', C.gold],
    ['Privacy', 'Use local traces and benchmark prompts; avoid collecting user prompts or hidden personal data.', C.cyan],
    ['Reproducibility', 'Log hardware, cache budget, transfer timing, generation length, and the exact policy configuration.', C.teal],
    ['Professional care', 'Do not overclaim “lossless” when the joint plan’s practical target is ≤1% quality loss; validate before deployment.', C.coral]
  ];
  for (let i=0;i<rows.length;i++) { const y=208+i*78; box(s,74,y,1090,60,C.panel,14,C.grid); box(s,94,y+14,10,32,rows[i][2],5); txt(s,rows[i][0],124,y+15,180,24,14,rows[i][2],true); txt(s,rows[i][1],324,y+13,820,36,14,C.white,false); }
  box(s,74,616,1090,34,'#0F2133',12,C.grid); txt(s,'Principle: optimize latency without hiding trade-offs in accuracy, bandwidth, energy, or access.',94,624,1040,18,12,C.muted,true);
  footer(s, 'Source: CSE499_Project_IDEA.md; CSE499_Joint_Project_Plan.md; progress_summary.md');
  note(s, 'The ethical core is not just “the model still runs.” It is transparent accounting of what the system changes and what it does not. The current deck deliberately distinguishes exact routing in the prototype from the project plan’s ≤1% quality-loss target.\n\nSources: CSE499_Project_IDEA.md; CSE499_Joint_Project_Plan.md; progress_summary.md');
}

// 6 — Tools & technologies
{
  const s = deck.slides.add(); s.background.fill = C.bg; title(s, 'Tools & technologies', 'A reproducible measurement stack connects model behavior to hardware cost', 'The project combines model instrumentation, trace analysis, and runtime prototyping');
  const cards = [
    ['Model & ML', 'PyTorch\nTransformers\nOLMoE-1B-7B\n4-bit / float16 baselines', C.cyan],
    ['Instrumentation', 'Forward hooks\nRouter traces\nCUDA memory stats\nDeterministic decode steps', C.teal],
    ['Systems', 'Pinned CPU RAM\nAsync CUDA streams\nnon_blocking=True\nPCIe transfer benchmarks', C.gold],
    ['Evaluation', 'Trace-driven simulator\nLRU / LFU / static hot\nNaive + cost-aware policies\n25 / 50 / 75% budgets', C.coral]
  ];
  for (let i=0;i<4;i++) { const x=74+i*280; box(s,x,226,246,250,C.panel,18,cards[i][2]); txt(s,cards[i][0],x+20,252,206,24,17,cards[i][2],true); txt(s,cards[i][1],x+20,302,206,140,14,C.white,false); }
  box(s,74,522,1090,92,C.panel2,18,C.grid); txt(s,'Key artifacts',98,546,150,22,14,C.white,true); txt(s,'scripts/cache_simulator.py  •  scripts/run_real_benchmarks.py  •  results/sim_results.json  •  results/runtime_benchmark.json',260,544,860,26,13,C.muted,false); txt(s,'Hardware profile: RTX 5060 Laptop GPU, 8 GB VRAM, 16 GB RAM, Windows',260,578,860,20,12,C.teal,true);
  footer(s, 'Source: progress_summary.md; scripts/*.py; results/*.json');
  note(s, 'Call out that the same trace and benchmark artifacts support both the simulator and the real runtime prototype. The technology choices are deliberately interpretable: hooks expose routing, CUDA stats expose memory, and the simulator makes policy trade-offs inspectable.\n\nSources: progress_summary.md; scripts/*.py; results/*.json');
}

// 7 — Results 1
{
  const s = deck.slides.add(); s.background.fill = C.bg; title(s, 'Results', 'At a 50% fixed cache budget, cost-aware wins the trace-driven comparison', 'Cost-aware preserves the best hit rate while avoiding the false-prefetch explosion of naive prefetching');
  // Editable shape-based chart: hit rate at 50% fixed budget
  const chartX=104, chartY=252, chartH=250, chartW=650;
  for (let t=0;t<=100;t+=20) { const yy=chartY+chartH-(t/100)*chartH; s.shapes.add({geometry:'line',position:{left:chartX,top:yy,width:chartW,height:0},fill:'none',line:{style:'solid',fill:C.grid,width:1}}); txt(s,`${t}%`,74,yy-8,26,16,9,C.muted,false,'tick','right'); }
  const cats=['Code','Math','Prose']; const vals=[[87.87,88.66,89.38,85.33],[75.55,80.40,81.16,75.21],[75.09,80.41,81.54,70.92]]; const fills=['#64748B','#94A3B8',C.cyan,C.coral];
  for (let i=0;i<3;i++) { const gx=chartX+70+i*190; txt(s,cats[i],gx,520,130,20,11,C.white,true,'cat','center'); for (let j=0;j<4;j++) { const bw=28, gap=8, bh=(vals[i][j]/100)*chartH; box(s,gx+j*(bw+gap),chartY+chartH-bh,bw,bh,fills[j],5); txt(s,`${vals[i][j].toFixed(1)}`,gx+j*(bw+gap)-4,chartY+chartH-bh-20,36,16,8.5,C.white,true,'barlabel','center'); } }
  const legendX=104; ['LRU','LFU','Cost-aware','Naive prefetch'].forEach((n,j)=>{box(s,legendX+j*150,560,10,10,fills[j],3);txt(s,n,legendX+16+j*150,555,120,18,10,C.muted,false,'legend');});
  box(s, 860, 214, 304, 154, C.panel, 18, C.cyan); txt(s,'Best 50% fixed hit rate',886,238,252,22,13,C.cyan,true); txt(s,'89.38%',886,268,252,42,31,C.white,true); txt(s,'code workload; 81.16% math; 81.54% prose',886,316,252,28,12,C.muted);
  box(s, 860, 390, 304, 174, C.panel, 18, C.green); txt(s,'False-prefetch control',886,414,252,22,13,C.green,true); txt(s,'0–5',886,444,252,42,31,C.white,true); txt(s,'cost-aware false prefetches\nvs. 231–487 for naive prefetch',886,490,252,42,12,C.muted);
  txt(s,'Same traces • same 50% budget • 64 decode steps',74,592,740,24,12,C.muted,true);
  footer(s, 'Source: results/sim_results.json; results/ablation_lookahead.json');
  note(s, 'The trace-driven result is the strongest evidence for the policy: at 50% fixed cache, cost-aware leads hit rate on all three workloads and keeps false prefetches near zero. This is not a claim that the current runtime is already faster; that is shown on the next slide.\n\nSources: results/sim_results.json; results/ablation_lookahead.json');
}

// 8 — Results 2
{
  const s = deck.slides.add(); s.background.fill = C.bg; title(s, 'Results', 'The prototype is promising on cache hits, but end-to-end latency still needs work', 'The next engineering step is to turn improved locality into actual overlap and lower TPOT');
  // Editable shape-based chart: current prototype TPOT
  const bx=204, by=248, bw=360, bh=38; const runtimeVals=[2289.45,2513.26,2645.03]; const runtimeNames=['On-demand','LRU','Cost-aware'];
  for (let t=0;t<=2800;t+=700) { const xx=bx+(t/2800)*bw; s.shapes.add({geometry:'line',position:{left:xx,top:230,width:0,height:190},fill:'none',line:{style:'solid',fill:C.grid,width:1}}); txt(s,`${t}`,xx-16,426,34,16,9,C.muted,false,'tick','center'); }
  for (let i=0;i<3;i++) { const yy=248+i*66; txt(s,runtimeNames[i],74,yy+8,110,20,12,C.white,true,'rlabel'); box(s,bx,yy,(runtimeVals[i]/2800)*bw,bh,C.coral,8); txt(s,`${runtimeVals[i].toFixed(0)} ms`,bx+(runtimeVals[i]/2800)*bw+10,yy+8,80,20,10,C.white,true,'rvalue'); }
  txt(s,'TPOT (ms/token)',74,454,160,20,11,C.muted,true);
  box(s, 688, 220, 470, 128, C.panel, 18, C.teal); txt(s,'What improved',716,244,410,22,13,C.teal,true); txt(s,'96.81% hit rate',716,274,410,34,26,C.white,true); txt(s,'30 async prefetches • 4.96 GB peak VRAM',716,314,410,20,12,C.muted);
  box(s, 688, 370, 470, 150, C.panel, 18, C.coral); txt(s,'What remains',716,394,410,22,13,C.coral,true); txt(s,'2,645 ms/token',716,424,410,34,26,C.white,true); txt(s,'vs. 2,513 ms/token for LRU in the current prototype',716,464,410,32,12,C.muted);
  box(s, 74, 554, 1084, 78, C.panel2, 16, C.grid); txt(s,'Next validation',98,574,160,22,14,C.white,true); txt(s,'Profile overlap and synchronization • complete Qwen1.5-MoE and 16 GB T4 runs • add quality/perplexity checks • tune minimax admission',286,572,820,36,13,C.muted,false);
  txt(s,'Upper bound: 4-bit all-on-GPU = 201.36 ms/token, but 12.64 GB peak VRAM',74,650,1000,18,11,C.gold,true);
  footer(s, 'Source: results/runtime_benchmark.json; results/quant_baseline.json; progress_summary.md');
  note(s, 'End with the honest takeaway: the prototype demonstrates high locality and stable VRAM use, but the current asynchronous implementation is not yet faster than LRU. The upper bound needs more than 8 GB VRAM, so the research challenge remains meaningful.\n\nSources: results/runtime_benchmark.json; results/quant_baseline.json; progress_summary.md');
}

for (let i=0;i<deck.slides.items.length;i++) {
  const png = await deck.export({ slide: deck.slides.items[i], format:'png', scale:1 });
  await fs.writeFile(path.join(outDir, `slide-${String(i+1).padStart(2,'0')}.png`), new Uint8Array(await png.arrayBuffer()));
}
const montage = await deck.export({ format:'webp', montage:true });
await fs.writeFile(path.join(outDir,'montage.webp'), new Uint8Array(await montage.arrayBuffer()));
const pptx = await PresentationFile.exportPptx(deck);
await pptx.save(path.join(outDir,'candidate.pptx'));
console.log(JSON.stringify({slides:deck.slides.items.length, draft:path.join(outDir,'candidate.pptx')}, null, 2));
