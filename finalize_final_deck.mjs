import fs from 'node:fs/promises';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { PresentationFile } from 'file:///C:/Program%20Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1218-836-0_26.1218.836.0_x64__3k8sg7r9htsxt/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs';

const workspaceDir = path.resolve('.');
const SKILL_DIR = 'C:/Users/Fardin Khan/.codex/plugins/cache/openai-primary-runtime/presentations/26.1218.11356/skills/presentations';
const RUNTIME_PYTHON = 'C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1218-836-0_26.1218.836.0_x64__3k8sg7r9htsxt/dependencies/python/python.exe';
const candidatePath = path.join(workspaceDir, '.presentation-draft', 'minimax-edited.pptx');
const finalPath = path.join(workspaceDir, 'final_submission', 'CSE499_Final_Presentation_MiniMax_Updated.pptx');
const stagingDir = path.join(workspaceDir, '.codex-finalizer-minimax');
await fs.mkdir(stagingDir, { recursive: true });
await fs.mkdir(path.dirname(finalPath), { recursive: true });

const { finalizePresentation } = await import(pathToFileURL(path.join(SKILL_DIR, 'container_tools/artifact_tool_utils.mjs')).href);
const requirements = {
  explicitTotalSlideCount: 8,
  layoutArgs: ['--cover-role', 'none'],
  coverOmissionRequestQuote: 'The final presentation must be no more than 8 slides; use the What is the project slide as slide 1.',
  requiredNativeTableOwnerSlides: [],
  requiredNativeChartOwnerSlides: [],
  requestedSubtitleRuleSlides: [2,3,4,5,6,7,8],
  subtitleRuleRequestQuote: 'Use a thin horizontal rule below each body-slide subtitle to separate the title area from the exhibit.',
};
const result = await finalizePresentation({
  ...requirements,
  workspaceDir,
  candidatePath,
  finalPath,
  pythonExecutable: RUNTIME_PYTHON,
  integrityValidatorPath: path.join(SKILL_DIR, 'container_tools/inspect_presentation_package_integrity.py'),
  layoutValidatorPath: path.join(SKILL_DIR, 'container_tools/inspect_presentation_layout_geometry.py'),
  layoutArgs: ['--expected-slide-size-emu', '12192000,6858000', '--validate-bullet-geometry', ...requirements.layoutArgs],
  fontPolicy: { basis: 'design', families: ['Arial'] },
  verifyArtifactToolImport: true,
  receiptPath: path.join(stagingDir, 'CSE499_Final_Presentation_MiniMax_Updated.validation.json'),
});
console.log(JSON.stringify(result, null, 2));
