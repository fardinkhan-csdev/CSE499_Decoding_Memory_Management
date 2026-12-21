import fs from 'node:fs/promises';
import path from 'node:path';
import { FileBlob, PresentationFile } from 'file:///C:/Program%20Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1218-836-0_26.1218.836.0_x64__3k8sg7r9htsxt/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs';

const source = 'final_submission/CSE499_Final_Presentation_Updated.pptx';
const out = '.presentation-draft/minimax-edited.pptx';
const p = await PresentationFile.importPptx(await FileBlob.load(source));
const setText = (id, value) => { p.resolve(id).text = value; };

// Slide 3: make minimax the named primary policy in the evaluation workflow.
setText('sh/943mhgre', 'Same traces replayed at\n25% / 50% / 75% fixed budgets\n50% shrinking VRAM sweep\n\nBaselines:\nOn-demand • LRU • LFU\nStatic hot • naive prefetch\nRobust cost-aware policy (primary)');

// Slide 6: keep the tools slide aligned with the selected policy.
setText('sh/j6dcr65c', 'Trace-driven simulator\nLRU / LFU / static hot\nNaive + robust cost-aware policy\n25 / 50 / 75% budgets');

// Slide 7: update only the trace-driven comparison to minimax values.
setText('sh/cb2tkvap', 'At a 50% fixed cache, the robust cost-aware policy leads the comparison');
setText('sh/dcbud0ra', 'It preserves hit rate while reducing false prefetches and PCIe traffic under uncertainty');
setText('sh/tg7q9sr2', 'Robust cost-aware');
setText('sh/adkbu1cv', 'code 89.38%; math 81.13%; prose 81.32%');
setText('sh/6hgbihcr', 'robust-policy false prefetches\nvs. 231–487 for naive prefetch');
setText('sh/ripsrmtc', '0–4');
setText('sh/nyh4jupo', '81.1');
setText('sh/honq18ru', '81.3');
p.resolve('sh/ozq5szq9').position = { left:436, top:299.175, width:28, height:202.825 };
p.resolve('sh/ulc7qdsj').position = { left:662, top:298.7, width:28, height:203.3 };

// Slide 8: keep the measured cost_aware runtime result, but make the next step explicit.
setText('sh/z61s7il4', 'Profile overlap and synchronization • deploy the robust admission policy in the async runtime • complete Qwen1.5-MoE and 16 GB T4 runs');

// Slide 3: latest related technique found in the web search.
setText('sh/14ryd8fq', 'Latest related technique: MFlashKV by MiniMax — published 6 Dec 2026');
p.slides.items[2].speakerNotes.append('\nLatest related technique reference: MFlashKV by MiniMax, arXiv:2612.09588, published 6 Dec 2026. https://arxiv.org/abs/2612.09588');

await fs.mkdir(path.dirname(out), {recursive:true});
const pptx = await PresentationFile.exportPptx(p);
await pptx.save(out);
console.log(JSON.stringify({source, out}, null, 2));
