import { FileBlob, PresentationFile } from "file:///C:/Program%20Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1110-973-0_26.1110.973.0_x64__3k8sg7r9htsxt/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs";

const input = "C:/Users/ranic/Documents/GitHub/AscoliLab/schur_decomp/briefings/isn_paradoxical_response_briefing_2026-11-11.pptx";
const presentation = await PresentationFile.importPptx(await FileBlob.load(input));
for (const id of ["ch/svu1476x", "ch/sv69k3m5"]) {
  const chart = presentation.resolve(id);
  console.log(id, JSON.stringify({
    position: chart.position,
    hasLegend: chart.hasLegend,
    categories: chart.categories,
    series: chart.series.items.map((s) => ({ name: s.name, values: s.values, categories: s.categories })),
    xAxis: chart.xAxis,
    yAxis: chart.yAxis,
  }, null, 2));
}
const table = presentation.resolve("tb/s3uh8bqx");
console.log("table", JSON.stringify({ rows: table.rowCount, columns: table.columnCount, position: table.position, widths: table.columnWidths }, null, 2));
const responseChart = presentation.resolve("ch/svu1476x");
console.log("seriesCollectionMethods", JSON.stringify(Object.getOwnPropertyNames(Object.getPrototypeOf(responseChart.series))));
console.log("seriesMethods", JSON.stringify(Object.getOwnPropertyNames(Object.getPrototypeOf(responseChart.series.getItemAt(0)))));
console.log("chartMethods", JSON.stringify(Object.getOwnPropertyNames(Object.getPrototypeOf(responseChart))));
const responseSlideProbe = presentation.resolve("sl/fu1gfa1s");
console.log("chartsCollectionMethods", JSON.stringify(Object.getOwnPropertyNames(Object.getPrototypeOf(responseSlideProbe.charts))));
const firstSlide = presentation.resolve("sl/y90nupkv");
console.log("slideMethods", JSON.stringify(Object.getOwnPropertyNames(Object.getPrototypeOf(firstSlide))));
console.log("slideNotes", JSON.stringify({ notes: firstSlide.notes, speakerNotes: firstSlide.speakerNotes }));
console.log("speakerNotesMethods", JSON.stringify(Object.getOwnPropertyNames(Object.getPrototypeOf(firstSlide.speakerNotes))));
console.log("speakerNotesText", firstSlide.speakerNotes.text);
const styles = await presentation.inspect({
  select: "$.slides[*].elements[*]",
  include: ["id", "kind", "text", "style", "position"],
});
console.log(styles.ndjson);
