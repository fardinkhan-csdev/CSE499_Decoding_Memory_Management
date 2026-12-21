import { FileBlob, PresentationFile } from 'file:///C:/Program%20Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1218-836-0_26.1218.836.0_x64__3k8sg7r9htsxt/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs';
const p = await PresentationFile.importPptx(await FileBlob.load('final_submission/CSE499_Final_Presentation_Updated.pptx'));
const r = await p.inspect({select:'$.slides[*]',include:['id','elements.id','elements.kind','elements.name','elements.text']});
console.log(JSON.stringify(r.records,null,2));
