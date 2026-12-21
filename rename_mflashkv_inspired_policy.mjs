import fs from 'node:fs/promises';
import path from 'node:path';
import { FileBlob, PresentationFile } from 'file:///C:/Program%20Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1218-836-0_26.1218.836.0_x64__3k8sg7r9htsxt/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs';

const source = 'final_submission/CSE499_Final_Presentation_MiniMax_Updated.pptx';
const out = '.presentation-draft/mflashkv-inspired-edited.pptx';
const p = await PresentationFile.importPptx(await FileBlob.load(source));
const setText = (id, value) => { p.resolve(id).text = value; };

setText('sh/943mhgre', 'Same traces replayed at\n25% / 50% / 75% fixed budgets\n50% shrinking VRAM sweep\n\nBaselines:\nOn-demand • LRU • LFU\nStatic hot • naive prefetch\nMFlashKV-inspired robust cost-aware policy (primary)');
setText('sh/j6dcr65c', 'Trace-driven simulator\nLRU / LFU / static hot\nNaive + MFlashKV-inspired robust policy\n25 / 50 / 75% budgets');
setText('sh/cb2tkvap', 'At a 50% fixed cache, the MFlashKV-inspired robust policy leads the comparison');
setText('sh/tg7q9sr2', 'MFlashKV-inspired robust');
setText('sh/6hgbihcr', 'MFlashKV-inspired policy\nvs. 231–487 for naive prefetch');
setText('sh/z61s7il4', 'Profile overlap and synchronization • deploy the MFlashKV-inspired admission policy in the async runtime • complete Qwen1.5-MoE and 16 GB T4 runs');
p.slides.items[2].speakerNotes.append('\nClarification: our implementation is MFlashKV-inspired in its lookahead/async caching concept; it is not MiniMax’s SSD-backed MFlashKV implementation.');

await fs.mkdir(path.dirname(out), {recursive:true});
const pptx = await PresentationFile.exportPptx(p);
await pptx.save(out);
console.log(JSON.stringify({source, out}, null, 2));
