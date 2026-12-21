import fs from 'node:fs/promises';
import path from 'node:path';
import { FileBlob, PresentationFile } from 'file:///C:/Program%20Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1218-836-0_26.1218.836.0_x64__3k8sg7r9htsxt/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs';

const source = 'final_submission/CSE499_Final_Presentation_5_Methods_Final.pptx';
const out = '.presentation-draft/stronger-robustness-callout.pptx';
const p = await PresentationFile.importPptx(await FileBlob.load(source));
const setText = (id, value) => { p.resolve(id).text = value; };
setText('sh/cf2twbu1', 'Robustness gain');
setText('sh/ripsrmtc', '24 → 2');
setText('sh/6hgbihcr', 'false prefetches (92% fewer)\nPCIe: 15,844 → 15,756 MB\nhit rate: 52.94% → 52.84%\n25% fixed WikiText-2');
p.resolve('sh/6hgbihcr').text.style = {fontSize:'11.5pt', color:'#A9B7C9', typeface:'Arial'};
p.slides.items[6].speakerNotes.append('\nRobustness callout uses the 25% fixed WikiText-2 real benchmark: standard cost-aware versus the robust variant.');
await fs.mkdir(path.dirname(out),{recursive:true});
const pptx=await PresentationFile.exportPptx(p); await pptx.save(out); console.log(JSON.stringify({source,out},null,2));
