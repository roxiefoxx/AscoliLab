import fs from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";

const workspaceDir = "C:/Users/ranic/Documents/GitHub/AscoliLab/schur_decomp";
const buildDir = path.join(workspaceDir, ".codex-build", "updated_slide");
const outputDir = path.join(workspaceDir, "outputs", "updated_slide");
const referencePath = "C:/Users/ranic/AppData/Local/Temp/codex-clipboard-4ced50e0-4cea-4f64-9d5f-cbaf90503af4.png";
const artifactToolPath = "C:/Users/ranic/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs";
const { Presentation, PresentationFile } = await import(pathToFileURL(artifactToolPath).href);

await fs.mkdir(outputDir, { recursive: true });

async function writeBlob(filePath, blob) {
  await fs.writeFile(filePath, new Uint8Array(await blob.arrayBuffer()));
}

function addText(slide, text, position, style = {}) {
  const shape = slide.shapes.add({
    geometry: "textbox",
    position,
    fill: "none",
    line: { style: "solid", fill: "none", width: 0 },
  });
  shape.text = text;
  shape.text.style = {
    fontFamily: "Arial",
    fontSize: 18,
    color: "#2F2F2F",
    ...style,
  };
  return shape;
}

function addRule(slide, left, top, width, color = "#B7B0A8") {
  slide.shapes.add({
    geometry: "rect",
    position: { left, top, width, height: 1 },
    fill: color,
    line: { style: "solid", fill: "none", width: 0 },
  });
}

function addModeBlock(slide, x, y, width, mode, lambda, rows) {
  addText(slide, `Mode ${mode}`, { left: x, top: y, width: 130, height: 26 }, {
    fontSize: 20,
    bold: true,
    color: "#2F2F2F",
  });
  addText(slide, `λ = ${lambda}`, { left: x + 130, top: y + 1, width: width - 130, height: 24 }, {
    fontSize: 18,
    bold: true,
    color: "#5B514A",
    align: "right",
  });
  addRule(slide, x, y + 31, width, "#8A8178");
  rows.forEach((row, index) => {
    const lineY = y + 39 + index * 22;
    addText(slide, row.name, { left: x, top: lineY, width: width - 210, height: 20 }, {
      fontSize: 15,
      color: "#2F2F2F",
    });
    addText(slide, `${row.weight.toFixed(3)}  |  ${row.phase}`, { left: x + width - 205, top: lineY, width: 205, height: 20 }, {
      fontSize: 15,
      color: row.phase.includes("−") || row.phase.includes("-") ? "#7B3E32" : "#2F2F2F",
      align: "right",
    });
  });
}

const presentation = Presentation.create({ slideSize: { width: 1600, height: 900 } });
const slide = presentation.slides.add();

const bgBytes = await fs.readFile(referencePath);
await slide.images.add({
  blob: bgBytes.buffer.slice(bgBytes.byteOffset, bgBytes.byteOffset + bgBytes.byteLength),
  contentType: "image/png",
  alt: "Original Schur-mode slide reference",
  fit: "cover",
  position: { left: 0, top: 0, width: 1600, height: 900 },
});

// Cover the old data area while retaining the source footer and university mark.
slide.shapes.add({
  geometry: "rect",
  position: { left: 0, top: 0, width: 1600, height: 815 },
  fill: "#FFFFFF",
  line: { style: "solid", fill: "none", width: 0 },
});

// Recreate the small yellow corner accent from the reference slide.
slide.shapes.add({
  geometry: "triangle",
  position: { left: 0, top: 0, width: 220, height: 90 },
  fill: "#FFC533",
  line: { style: "solid", fill: "none", width: 0 },
  rotation: 270,
});

addText(slide, "The first 3 Schur modes: Mij and Wij", { left: 26, top: 50, width: 1300, height: 66 }, {
  fontSize: 47,
  bold: true,
  color: "#2F2F2F",
});
addText(slide, "Spectral-radius normalized to 1.00  |  modes ordered by |λ|", { left: 30, top: 120, width: 850, height: 28 }, {
  fontSize: 18,
  color: "#6C625B",
});

const leftX = 60;
const rightX = 820;
const colW = 680;
const headerY = 170;
const headerH = 42;

for (const [x, title, subtitle, fill] of [
  [leftX, "Mij", "modulated connectivity matrix", "#81776E"],
  [rightX, "Wij", "raw weight matrix", "#0A624C"],
]) {
  slide.shapes.add({
    geometry: "rect",
    position: { left: x, top: headerY, width: colW, height: headerH },
    fill,
    line: { style: "solid", fill: "none", width: 0 },
  });
  addText(slide, title, { left: x + 16, top: headerY + 5, width: 90, height: 30 }, {
    fontSize: 24,
    bold: true,
    color: "#FFFFFF",
  });
  addText(slide, subtitle, { left: x + 112, top: headerY + 8, width: colW - 130, height: 24 }, {
    fontSize: 16,
    color: "#FFFFFF",
    align: "right",
  });
}

const mij = [
  {
    lambda: "1.0000",
    rows: [
      { name: "MEC LIII Superficial Multipolar Interneuron (I)", weight: 0.670, phase: "0°" },
      { name: "CA1 Trilaminar (I)", weight: 0.493, phase: "0°" },
      { name: "CA1 Perforant Path Associated QuadD (I)", weight: 0.287, phase: "0°" },
      { name: "CA1 Perforant Path Associated (I)", weight: 0.227, phase: "0°" },
      { name: "DG Axo Axonic (I)", weight: 0.194, phase: "0°" },
    ],
  },
  {
    lambda: "0.3895",
    rows: [
      { name: "MEC LIII Superficial Multipolar Interneuron (I)", weight: 0.642, phase: "+42.2°" },
      { name: "CA1 Perforant Path Associated QuadD (I)", weight: 0.343, phase: "−137.8°" },
      { name: "DG AIPRIM (I)", weight: 0.293, phase: "−137.8°" },
      { name: "CA1 Perforant Path Associated (I)", weight: 0.268, phase: "−137.8°" },
      { name: "DG Axo Axonic (I)", weight: 0.251, phase: "−137.8°" },
    ],
  },
  {
    lambda: "0.0298 + 0.3262i",
    rows: [
      { name: "DG AIPRIM (I)", weight: 0.521, phase: "+167.2°" },
      { name: "DG Axo Axonic (I)", weight: 0.464, phase: "+165.6°" },
      { name: "CA1 Trilaminar (I)", weight: 0.463, phase: "−48.6°" },
      { name: "DG HICAP (I)", weight: 0.229, phase: "−179.8°" },
      { name: "CA1 Perforant Path Associated QuadD (I)", weight: 0.221, phase: "+23.8°" },
    ],
  },
];

const wij = [
  {
    lambda: "1.0000",
    rows: [
      { name: "CA1 OR LM (I)", weight: 0.311, phase: "+180°" },
      { name: "CA1 Pyramidal (E)", weight: 0.288, phase: "+180°" },
      { name: "CA1 Perforant Path Associated QuadD (I)", weight: 0.281, phase: "+180°" },
      { name: "CA1 Basket CCK+ (I)", weight: 0.226, phase: "+180°" },
      { name: "CA1 Recurrent O LM (I)", weight: 0.212, phase: "+180°" },
    ],
  },
  {
    lambda: "0.5998",
    rows: [
      { name: "EC LII III Pyramidal Tripolar (E)", weight: 0.235, phase: "+90°" },
      { name: "EC LIV VI Deep Multipolar Principal (E)", weight: 0.234, phase: "−90°" },
      { name: "CA1 Trilaminar (I)", weight: 0.233, phase: "+90°" },
      { name: "LEC LVI Multipolar Pyramidal (E)", weight: 0.228, phase: "−90°" },
      { name: "MEC LIII Superficial Multipolar Interneuron (I)", weight: 0.226, phase: "+90°" },
    ],
  },
  {
    lambda: "−0.4737",
    rows: [
      { name: "DG Mossy (E)", weight: 0.394, phase: "0°" },
      { name: "DG HIPP (I)", weight: 0.229, phase: "0°" },
      { name: "EC LIII V Bipolar Pyramidal (E)", weight: 0.215, phase: "0°" },
      { name: "CA1 Basket CCK+ (I)", weight: 0.206, phase: "−180°" },
      { name: "CA1 Recurrent O LM (I)", weight: 0.203, phase: "0°" },
    ],
  },
];

mij.forEach((mode, idx) => addModeBlock(slide, leftX + 12, 230 + idx * 178, colW - 24, idx, mode.lambda, mode.rows));
wij.forEach((mode, idx) => addModeBlock(slide, rightX + 12, 230 + idx * 178, colW - 24, idx, mode.lambda, mode.rows));

addText(slide, "Weight = Schur-vector loading magnitude; phase = relative complex phase.  λ = diagonal Schur eigenvalue.", { left: 66, top: 776, width: 1410, height: 24 }, {
  fontSize: 17,
  color: "#2F2F2F",
  italic: true,
});

// Refresh the reference footer with a concise interpretation note.
slide.shapes.add({
  geometry: "rect",
  position: { left: 125, top: 815, width: 1315, height: 85 },
  fill: "#FFC533",
  line: { style: "solid", fill: "none", width: 0 },
});
slide.shapes.add({
  geometry: "rect",
  position: { left: 1440, top: 815, width: 160, height: 85 },
  fill: "#00563F",
  line: { style: "solid", fill: "none", width: 0 },
});
addText(slide, "Weights describe participation in a Schur vector, not activity level.", { left: 170, top: 840, width: 1180, height: 30 }, {
  fontSize: 22,
  color: "#1F1F1F",
  align: "center",
});
addText(slide, "41", { left: 1518, top: 851, width: 52, height: 26 }, {
  fontSize: 18,
  color: "#FFFFFF",
  align: "center",
});

const png = await slide.export({ format: "png", scale: 1 });
await writeBlob(path.join(buildDir, "updated-slide.png"), png);
const pptx = await PresentationFile.exportPptx(presentation);
await pptx.save(path.join(buildDir, "candidate.pptx"));
console.log(JSON.stringify({ candidate: path.join(buildDir, "candidate.pptx"), preview: path.join(buildDir, "updated-slide.png") }));
