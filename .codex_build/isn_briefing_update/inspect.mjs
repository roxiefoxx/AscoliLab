import fs from "node:fs/promises";
import path from "node:path";
import { FileBlob, PresentationFile } from "file:///C:/Program%20Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1110-973-0_26.1110.973.0_x64__3k8sg7r9htsxt/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs";

async function writeBlob(filePath, blob) {
  await fs.writeFile(filePath, new Uint8Array(await blob.arrayBuffer()));
}

const workspace = "C:/Users/ranic/Documents/GitHub/AscoliLab";
const input = path.join(workspace, "schur_decomp/briefings/isn_paradoxical_response_briefing_2026-11-11.pptx");
const out = path.join(workspace, ".codex_build/isn_briefing_update/before");
await fs.mkdir(out, { recursive: true });

const presentation = await PresentationFile.importPptx(await FileBlob.load(input));
const content = await presentation.inspect({
  select: "$.slides[*]",
  include: ["id", "index", "layout", "title", "elements.id", "elements.kind", "elements.name", "elements.text", "elements.title", "notes.text"],
});
await fs.writeFile(path.join(out, "content.ndjson"), content.ndjson, "utf8");

for (const [index, slide] of presentation.slides.items.entries()) {
  const stem = `slide-${String(index + 1).padStart(2, "0")}`;
  await writeBlob(path.join(out, `${stem}.png`), await slide.export({ format: "png", scale: 1 }));
  await fs.writeFile(path.join(out, `${stem}.layout.json`), await (await slide.export({ format: "layout" })).text(), "utf8");
}
await writeBlob(path.join(out, "montage.webp"), await presentation.export({ format: "webp", montage: true, scale: 0.5 }));
console.log(`slides=${presentation.slides.items.length}`);
console.log(content.ndjson);
