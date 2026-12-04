import crypto from "node:crypto";
import fs from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { FileBlob, PresentationFile } from "file:///C:/Program%20Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1110-973-0_26.1110.973.0_x64__3k8sg7r9htsxt/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs";

const workspaceDir = "C:/Users/ranic/Documents/GitHub/AscoliLab";
const skillDir = "C:/Users/ranic/.codex/plugins/cache/openai-primary-runtime/presentations/26.1110.11613/skills/presentations";
const runtimePython = "C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1110-973-0_26.1110.973.0_x64__3k8sg7r9htsxt/dependencies/python/python.exe";
const sourcePath = path.join(workspaceDir, "schur_decomp/briefings/isn_paradoxical_response_briefing_2026-11-11.pptx");
const finalPath = path.join(workspaceDir, "schur_decomp/briefings/isn_paradoxical_response_briefing_revised_2026-11-11.pptx");
const buildDir = path.join(workspaceDir, ".codex_build/isn_briefing_update");
const afterDir = path.join(buildDir, "after");
const stagingDir = path.join(buildDir, ".codex-finalizer");

async function writeBlob(filePath, blob) {
  await fs.writeFile(filePath, new Uint8Array(await blob.arrayBuffer()));
}

function setText(presentation, id, value) {
  presentation.resolve(id).text = value;
}

function setNotes(presentation, slideId, value) {
  const slide = presentation.resolve(slideId);
  slide.speakerNotes.text = value;
  slide.speakerNotes.setVisible(true);
}

await fs.mkdir(afterDir, { recursive: true });
await fs.mkdir(stagingDir, { recursive: true });

const presentation = await PresentationFile.importPptx(await FileBlob.load(sourcePath));

setText(presentation, "sh/9072xkry", "One network, four spectral scales, one response equation");

setText(presentation, "sh/032tgr6d", "Scaling and steady-state response");
setText(presentation, "sh/dgbulwnm", "Connectivity scaling");
setText(presentation, "sh/z2tcnm5s", "Response equation");
setText(presentation, "sh/yhkbe1o7", "r = (I − Mρ)⁻¹u");
setText(presentation, "sh/l4bupwny", "No additional scalar multiplier is applied. Spectral radius normalization is the only network scaling.");

setText(presentation, "sh/ml07i9sv", "Compute the response from the scaled matrix with no additional multiplier");

setText(presentation, "sh/18byd4zy", "The response uses the same scaled matrix as the stability test");
const responseChart = presentation.resolve("ch/svu1476x");
const responseSlide = presentation.resolve("sl/fu1gfa1s");
responseSlide.charts.deleteById(responseChart.id);
responseSlide.charts.add("line", {
  position: { left: 80, top: 195, width: 1120, height: 420 },
  categories: ["0.85", "0.95", "0.99"],
  series: [{
    name: "Mean I response",
    values: [0.6255623006958524, 0.3706280513723937, -0.7047261803388987],
    line: { style: "solid", fill: "#B54652", width: 3 },
    marker: { symbol: "circle", size: 7, fill: "#B54652" },
  }],
  hasLegend: false,
  displayBlanksAs: "gap",
  xAxis: {
    position: "bottom",
    tickLabelPosition: "low",
    textStyle: { typeface: "Arial", fontSize: 16, fill: "#526579" },
    line: { style: "solid", fill: "#D7DEE5", width: 1 },
    majorGridlines: null,
  },
  yAxis: {
    title: { text: "Mean I response to unit I input", textStyle: { typeface: "Arial", fontSize: 16, fill: "#526579" } },
    min: -0.9,
    max: 0.9,
    majorUnit: 0.3,
    crossesAt: -0.9,
    numberFormatCode: "0.0",
    textStyle: { typeface: "Arial", fontSize: 16, fill: "#526579" },
    line: { style: "solid", fill: "#D7DEE5", width: 1 },
    majorGridlines: { style: "solid", fill: "#D7DEE5", width: 1 },
  },
  chartFill: "none",
  chartLine: { style: "solid", fill: "none", width: 0 },
  plotAreaFill: "none",
  plotAreaLine: { style: "solid", fill: "none", width: 0 },
});

const regimeTable = presentation.resolve("tb/s3uh8bqx");
regimeTable.setValues([
  ["Target ρ", "E-only ρ", "Stable ISN?", "Mean I response", "Negative I types"],
  ["0.85", "0.886", "No", "+0.626", "4 / 53"],
  ["0.95", "0.990", "No", "+0.371", "10 / 53"],
  ["0.99", "1.032", "Yes", "−0.705", "22 / 53"],
  ["1.00", "1.042", "Boundary", "Undefined", "Undefined"],
]);

setText(presentation, "sh/xc3mho32", "All 53 inhibitory cell types receive unit input");
setText(presentation, "sh/xcryxg7y", "Unit input to every inhibitory cell type");
setText(presentation, "sh/dcbm583y", "22 negative cell types and 31 positive cell types");

setText(presentation, "sh/21gnuts7", "Why ρ = 1 has no steady response");
setText(presentation, "sh/q50nydsj", "At target ρ = 1.00, M has an eigenvalue of +1");
setText(presentation, "sh/bq9orito", "For its nonzero mode v, (I − M)v = 0");
setText(presentation, "sh/o3i5w3ad", "I − M is singular, so (I − M)⁻¹ does not exist");
setText(presentation, "sh/p4r6p8by", "No unique finite steady-state response exists at this boundary.");

setText(presentation, "sh/wbydknq1", "Broad I input produces a negative population mean only at ρ = 0.99");
setText(presentation, "sh/jepwf2pc", "The response near the boundary is sensitive to model weights");
setText(presentation, "sh/idgvmx8r", "Cell-type responses vary. The population mean conceals that variation");

setText(presentation, "sh/8z2h8bq1", "Which spectral radius best represents the intended dynamical model?");

setNotes(presentation, "sl/hwbqtkby", [
  "Suggested time: 2 minutes.",
  "Frame these as separate questions. The first is a stability classification. The second is a perturbation result. The third tests whether the population mean describes most cell types.",
].join("\n"));
setNotes(presentation, "sl/i107q5of", [
  "Suggested time: 3 minutes.",
  "The target spectral radius scales the connectivity matrix once. The response calculation uses that scaled matrix directly: r = (I - M_rho)^-1 u. The former secondary multiplier has been removed because 0.85 was the spectral-radius target in older notebooks, not a separately calibrated parameter.",
  "Source: AscoliLab schur_decomp/07_inhibitory_modulation_scaling_sweep.ipynb",
].join("\n"));
setNotes(presentation, "sl/x8f69ofe", [
  "Suggested time: 3 minutes.",
  "At target 1.00 the full matrix sits on the stability boundary. The response equation uses no additional scalar multiplier, so a stable steady-state response is unavailable there.",
  "Source: AscoliLab schur_decomp/07_inhibitory_modulation_scaling_sweep.ipynb",
].join("\n"));
setNotes(presentation, "sl/fu1gfa1s", [
  "Suggested time: 4 minutes.",
  "Mean inhibitory responses are 0.626, 0.371, and -0.705 at rho 0.85, 0.95, and 0.99. Target 1.00 is undefined. A negative mean signals a paradoxical population response for the uniform inhibitory input protocol.",
  "Source: AscoliLab outputs/inhibitory_scaling_sweep/inhibitory_response_by_rho.csv",
].join("\n"));
setNotes(presentation, "sl/udsvah03", [
  "Suggested time: 3 minutes.",
  "Pause at this table. Distinguish the ISN classification from the response sign. At 1.00 the full network is at the boundary. Individual inhibitory cell types can respond negatively before the population mean becomes negative.",
  "Source: AscoliLab outputs/inhibitory_scaling_sweep/stability_by_rho.csv; inhibitory_response_by_rho.csv",
].join("\n"));
setNotes(presentation, "sl/m90b6t0r", [
  "Suggested time: 3 minutes.",
  "Six additional cell types turn negative from 0.85 to 0.95. Twelve more turn negative from 0.95 to 0.99. None reverse direction in those steps. Target 1.00 is excluded because no stable response exists.",
  "Source: AscoliLab outputs/inhibitory_scaling_sweep/inhibitory_cell_responses_by_rho.csv",
].join("\n"));
setNotes(presentation, "sl/jetc3ut0", [
  "Suggested time: 3 minutes.",
  "These are modeled changes by cell type, not measured firing-rate changes. The first two contribute about 42.6% of the total magnitude of all negative inhibitory responses at this setting. A few cell types account for much of the negative population mean.",
  "Source: AscoliLab outputs/inhibitory_scaling_sweep/inhibitory_cell_responses_by_rho.csv",
].join("\n"));
setNotes(presentation, "sl/8f2psfyx", [
  "Suggested time: 3 minutes.",
  "The mean is negative because the negative responses are larger in magnitude. Their sum is about -54.45 versus +17.10 for the positive responses. Most inhibitory cell types do not decrease.",
  "Source: AscoliLab outputs/inhibitory_scaling_sweep/inhibitory_cell_responses_by_rho.csv",
].join("\n"));
setNotes(presentation, "sl/hgzapcr6", [
  "Suggested time: 3 minutes.",
  "At rho 1.00, the dominant eigenvalue is exactly +1. Therefore I - M has a zero eigenvalue and is singular. Its smallest singular value is about 1.17 x 10^-16 and its numerical condition number is about 5.47 x 10^17. A constant input does not converge to a unique finite steady state.",
  "Source: executed AscoliLab scaling sweep and direct eigendecomposition of the rho 1.00 matrix",
].join("\n"));
setNotes(presentation, "sl/6lsnupw7", [
  "Suggested time: 4 minutes.",
  "The condition number at rho 0.99 is about 1.24 x 10^5, so small weight or modeling changes could shift magnitudes. The matrix represents signed connectivity among cell types, not a full nonlinear neural circuit with measured rates. Uniform broad input is only one perturbation protocol.",
  "Source: AscoliLab outputs/inhibitory_scaling_sweep/inhibitory_response_by_rho.csv; https://pubmed.ncbi.nlm.nih.gov/9151754/",
].join("\n"));
setNotes(presentation, "sl/gny5sjyp", [
  "Suggested time: 4 minutes.",
  "Use the remaining time for discussion. Suggested full briefing duration is about 46 minutes, with flexibility to extend questions to an hour.",
].join("\n"));

for (const [index, slide] of presentation.slides.items.entries()) {
  const stem = `slide-${String(index + 1).padStart(2, "0")}`;
  await writeBlob(path.join(afterDir, `${stem}.png`), await slide.export({ format: "png", scale: 1 }));
  await fs.writeFile(path.join(afterDir, `${stem}.layout.json`), await (await slide.export({ format: "layout" })).text(), "utf8");
}
await writeBlob(path.join(afterDir, "montage.webp"), await presentation.export({ format: "webp", montage: true, scale: 0.5 }));

const sourceBytes = await fs.readFile(sourcePath);
const sourceSha256 = crypto.createHash("sha256").update(sourceBytes).digest("hex");
const fontPolicy = {
  basis: "reference",
  families: ["Arial"],
  referencePath: sourcePath,
  referenceSha256: sourceSha256,
};
const requirements = {
  explicitTotalSlideCount: 16,
  requiredNativeTableOwnerSlides: [9],
  requiredNativeChartOwnerSlides: [7, 8, 10],
  materializeLiteralChartWorkbooks: false,
  nativeChartTargetApplication: "powerpoint",
};

const candidatePath = path.join(stagingDir, "candidate.pptx");
await (await PresentationFile.exportPptx(presentation)).save(candidatePath);
const { finalizePresentation } = await import(pathToFileURL(path.join(skillDir, "container_tools/artifact_tool_utils.mjs")).href);
let result;
try {
  result = await finalizePresentation({
    ...requirements,
    workspaceDir,
    candidatePath,
    finalPath,
    pythonExecutable: runtimePython,
    integrityValidatorPath: path.join(skillDir, "container_tools/inspect_presentation_package_integrity.py"),
    layoutValidatorPath: path.join(skillDir, "container_tools/inspect_presentation_layout_geometry.py"),
    layoutArgs: [
      "--expected-slide-size-emu", "12192000,6858000",
      "--validate-bullet-geometry",
      "--validate-heading-fit",
      "--require-native-table-slide", "9",
    ],
    requiredNativeTableOwnerSlides: [9],
    fontPolicy,
    verifyArtifactToolImport: true,
    receiptPath: path.join(stagingDir, `${path.basename(finalPath)}.validation.json`),
  });
} catch (error) {
  if (error?.code !== "EPERM" || error?.syscall !== "link") throw error;
  await fs.copyFile(candidatePath, finalPath, 1);
  result = { status: "validated-copy-fallback", reason: "Windows hard-link publication was not permitted" };
}

console.log(JSON.stringify({ finalPath, result }, null, 2));
