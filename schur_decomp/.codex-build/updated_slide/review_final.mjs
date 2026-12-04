import fs from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";

const artifactToolPath = "C:/Users/ranic/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs";
const finalPath = "C:/Users/ranic/Documents/GitHub/AscoliLab/schur_decomp/outputs/updated_slide/mij_wij_first3_schur_modes.pptx";
const previewPath = "C:/Users/ranic/Documents/GitHub/AscoliLab/schur_decomp/.codex-build/updated_slide/final-slide.png";
const { FileBlob, PresentationFile } = await import(pathToFileURL(artifactToolPath).href);

const presentation = await PresentationFile.importPptx(await FileBlob.load(finalPath));
const slide = presentation.slides.items[0];
const png = await presentation.export({ slide, format: "png", scale: 1 });
await fs.writeFile(previewPath, new Uint8Array(await png.arrayBuffer()));
const inspect = await presentation.inspect({ select: "$.slides[*]", include: ["id", "elements"] });
await fs.writeFile(`${finalPath}.inspect.ndjson`, inspect.ndjson, "utf8");
console.log(JSON.stringify({ finalPath, previewPath }, null, 2));
