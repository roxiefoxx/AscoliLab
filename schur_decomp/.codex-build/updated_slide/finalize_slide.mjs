import fs from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";

const workspaceDir = "C:/Users/ranic/Documents/GitHub/AscoliLab/schur_decomp";
const skillDir = "C:/Users/ranic/.codex/plugins/cache/openai-primary-runtime/presentations/26.1024.11018/skills/presentations";
const runtimePython = "C:/Users/ranic/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe";
const candidatePath = path.join(workspaceDir, ".codex-build", "updated_slide", "candidate.pptx");
const finalPath = path.join(workspaceDir, "outputs", "updated_slide", "mij_wij_first3_schur_modes.pptx");
const stagingDir = path.join(workspaceDir, ".codex-build", "updated_slide", "finalizer");

const { finalizePresentation } = await import(pathToFileURL(
  path.join(skillDir, "container_tools", "artifact_tool_utils.mjs"),
).href);

await fs.mkdir(stagingDir, { recursive: true });
await fs.mkdir(path.dirname(finalPath), { recursive: true });

const result = await finalizePresentation({
  explicitTotalSlideCount: 1,
  requiredNativeTableOwnerSlides: [],
  requiredNativeChartOwnerSlides: [],
  workspaceDir,
  candidatePath,
  finalPath,
  pythonExecutable: runtimePython,
  integrityValidatorPath: path.join(skillDir, "container_tools", "inspect_presentation_package_integrity.py"),
  layoutValidatorPath: path.join(skillDir, "container_tools", "inspect_presentation_layout_geometry.py"),
  layoutArgs: [
    "--expected-slide-size-emu", "15240000,8572500",
    "--validate-bullet-geometry",
    "--validate-heading-fit",
  ],
  fontPolicy: { basis: "design", families: ["Aptos"] },
  verifyArtifactToolImport: true,
  receiptPath: path.join(stagingDir, "mij_wij_first3_schur_modes.validation.json"),
});

console.log(JSON.stringify(result, null, 2));
