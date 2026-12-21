import fs from 'node:fs/promises';
import { FileBlob, PresentationFile } from 'file:///C:/Program%20Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1218-836-0_26.1218.836.0_x64__3k8sg7r9htsxt/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs';
const p = await PresentationFile.importPptx(await FileBlob.load('final_submission/CSE499_Final_Presentation_Clean_v2.pptx'));
for (const idx of [7]) { const png=await p.export({slide:p.slides.items[idx],format:'png',scale:1.5}); await fs.writeFile(`.presentation-draft/slide-${idx+1}-clean.png`,new Uint8Array(await png.arrayBuffer())); }
