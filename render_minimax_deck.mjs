import fs from 'node:fs/promises';
import { FileBlob, PresentationFile } from 'file:///C:/Program%20Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1218-836-0_26.1218.836.0_x64__3k8sg7r9htsxt/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs';
const p = await PresentationFile.importPptx(await FileBlob.load('final_submission/CSE499_Final_Presentation_MiniMax_Updated.pptx'));
const m = await p.export({format:'webp',montage:true});
await fs.writeFile('.presentation-draft/minimax-final-montage.webp',new Uint8Array(await m.arrayBuffer()));
