import fs from 'node:fs/promises';
import { constants as fsConstants } from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const root = 'C:/Users/ranic/Documents/GitHub/AscoliLab/schur_decomp';
const build = path.join(root, '.codex_build/isn_briefing');
const skill = 'C:/Users/ranic/.codex/plugins/cache/openai-primary-runtime/presentations/26.1110.11613/skills/presentations';
const pkg = 'C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1110-973-0_26.1110.973.0_x64__3k8sg7r9htsxt/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs';
const { Presentation, PresentationFile } = await import(pathToFileURL(pkg).href);
const { finalizePresentation } = await import(pathToFileURL(path.join(skill, 'container_tools/artifact_tool_utils.mjs')).href);

const parse = async file => {
  const lines = (await fs.readFile(path.join(root, 'outputs/inhibitory_scaling_sweep', file), 'utf8')).trim().split(/\r?\n/);
  const keys = lines.shift().split(',');
  return lines.map(line => Object.fromEntries(line.split(',').map((value, i) => [keys[i], value === '' ? null : value])));
};
const stability = await parse('stability_by_rho.csv');
const responses = await parse('inhibitory_response_by_rho_and_gain.csv');
const cells = await parse('inhibitory_cell_responses_by_rho_and_gain.csv');
const get = (rho, gain) => responses.find(r => +r.target_rho === rho && +r.alpha === gain);
const rhoLabels = stability.map(r => (+r.target_rho).toFixed(2));
const fullRho = stability.map(r => +r.achieved_full_rho);
const eRho = stability.map(r => +r.e_only_rho);
const mean1 = [0.85,0.95,0.99,1].map(r => get(r,1)?.mean_i_response == null ? null : +get(r,1).mean_i_response);
const mean085 = [0.85,0.95,0.99,1].map(r => +get(r,0.85).mean_i_response);
const negCount = [0.85,0.95,0.99,1].map(r => get(r,1)?.negative_i_count == null ? null : +get(r,1).negative_i_count);
const palette = { bg:'#F8FAF9', ink:'#12263A', muted:'#526579', blue:'#1D5D86', red:'#B54652', green:'#287A69', rule:'#CDD7DC' };
const ppt = Presentation.create({slideSize:{width:1280,height:720}});
const font='Arial';

function text(slide, value, x, y, w, h, size=25, color=palette.ink, bold=false, align='left') {
  const s=slide.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{style:'solid',fill:'none',width:0}});
  s.text=value;
  s.text.style={typeface:font,fontSize:size,color,bold,alignment:align,verticalAlignment:'middle',autoFit:'shrinkText',wrap:'square',insets:0};
  return s;
}
function slide(title, subtitle='') {
  const s=ppt.slides.add(); s.background.fill=palette.bg;
  text(s,title,72,52,1136,75,36,palette.ink,true);
  if(subtitle) text(s,subtitle,72,132,1120,54,21,palette.muted);
  return s;
}
function lines(s, entries, y=220, size=27, gap=82) {
  entries.forEach((entry,i)=>text(s,entry,84,y+i*gap,1100,gap-13,size,palette.ink));
}
function note(s, mins, body, source='') {
  s.speakerNotes.text=`Suggested time: ${mins} minutes.\n${body}${source ? '\nSource: '+source : ''}`;
}
function chartStyle(ch) {
  ch.xAxis={textStyle:{typeface:font,fontSize:17,fill:palette.muted}};
  ch.yAxis={textStyle:{typeface:font,fontSize:17,fill:palette.muted},majorGridlines:{style:'solid',fill:'#E2E7EA',width:1}};
  ch.legend={position:'bottom',overlay:false,textStyle:{typeface:font,fontSize:17,fill:palette.ink}};
}
function smallSource(s, label='Source: executed AscoliLab scaling sweep') {text(s,label,72,665,1120,27,14,palette.muted);}

{
 const s=ppt.slides.add(); s.background.fill=palette.bg;
 text(s,'Inhibition stabilization and\nparadoxical response',72,145,1050,165,53,palette.ink,true);
 text(s,'With-self scaling sweep of the signed hippocampal connectivity matrix',72,338,1050,85,27,palette.muted);
 text(s,'Research briefing. About 45 minutes including discussion.',72,518,1050,45,21,palette.blue);
 note(s,1,'Introduce the question: when does inhibitory feedback stabilize an excitatory subnetwork that would be unstable alone, and does broad inhibitory input suppress the inhibitory population? All results are from the with-self network.','AscoliLab schur_decomp/07_inhibitory_modulation_scaling_sweep.ipynb');
}
{
 const s=slide('The investigation','One network, four scales, two response gains');
 lines(s,['Does the full network stay stable while the E-only block becomes unstable?','When does positive input to all I cell types lower their mean response?','Which I cell types account for the population result?'],215,28,110);
 note(s,2,'Frame these as separate questions. The first is a stability classification. The second is a perturbation result. The third tests whether the population mean describes most cell types.');
}
{
 const s=slide('ISN and paradoxical response');
 text(s,'ISN candidate',82,196,420,45,29,palette.blue,true);
 text(s,'Full network: ρ(M) < 1\nE-only block: ρ(MEE) > 1',82,253,460,150,29);
 text(s,'Paradoxical population response',665,196,520,45,29,palette.red,true);
 text(s,'Positive drive to all I cells\nMean inhibitory response < 0',665,253,520,150,29);
 text(s,'These are diagnostics of a linear model, not measured firing rates.',82,490,1095,66,25,palette.muted);
 note(s,3,'Explain that the E-only block freezes inhibitory feedback. A paradoxical response reverses the direction expected from direct positive input. The two diagnostics are related but should be computed from the same effective matrix. The original theory is Tsodyks et al. 1997.','https://pubmed.ncbi.nlm.nih.gov/9151754/');
}
{
 const s=slide('Network and matrix setup');
 lines(s,['85 cell types: 32 excitatory and 53 inhibitory','M[receiver, source] comes from the transpose of the source-row CSV','All self-connections remain in every sweep condition','E/I labels come from the companion netlist'],195,27,85);
 smallSource(s,'Sources: matrices/mij_matrix.csv and matrices/mij_netlist.csv');
 note(s,3,'The unit of analysis is a cell type in the matrix, not an individually recorded neuron. Describe source-row to receiver-row orientation. All four conditions use the same diagonal and E/I partition.','AscoliLab schur_decomp/matrices/mij_matrix.csv; matrices/mij_netlist.csv');
}
{
 const s=slide('Scaling and gain');
 text(s,'Connectivity scale',82,205,470,45,29,palette.blue,true);
 text(s,'Mρ = Mraw × target ρ / ρ(Mraw)',82,275,500,95,30);
 text(s,'Response gain',675,205,430,45,29,palette.red,true);
 text(s,'r = (I − αMρ)⁻¹u',675,275,420,95,31);
 text(s,'At target ρ = 0.95, α = 0.85 gives effective ρ = 0.8075.',82,462,1100,85,27,palette.ink);
 note(s,3,'The target radius scales the matrix once. Alpha is a further multiplier in the response model. Alpha 1 compares response to the same matrix used for the stability classification. Alpha 0.85 reproduces the response gain in the existing inhibitory modulation notebook.','AscoliLab schur_decomp/07_inhibitory_modulation.ipynb; 07_inhibitory_modulation_scaling_sweep.ipynb');
}
{
 const s=slide('Sweep protocol');
 text(s,'Target full-network spectral radii',82,190,1090,46,29,palette.blue,true);
 text(s,'0.85        0.95        0.99        1.00',82,260,1100,80,41,palette.ink,true);
 lines(s,['For each target: scale the with-self matrix and measure ρ(MEE)','Drive every I cell type equally, then solve for the steady-state response','Repeat at α = 1 and α = 0.85'],390,24,62);
 note(s,3,'At target 1.00 and alpha 1, the full matrix sits on the stability boundary, so a stable steady-state response is undefined. The alpha 0.85 response remains defined.','AscoliLab schur_decomp/07_inhibitory_modulation_scaling_sweep.ipynb');
}
{
 const s=slide('The E-only block crosses the unit threshold','The crossing occurs near full-network target ρ = 0.95976');
 const ch=s.charts.add('line',{position:{left:80,top:195,width:1120,height:420},categories:rhoLabels,series:[{name:'Full network ρ',values:fullRho,line:{style:'solid',fill:palette.blue,width:3},marker:{symbol:'circle',size:8,fill:palette.blue}},{name:'E-only ρ',values:eRho,line:{style:'solid',fill:palette.red,width:3},marker:{symbol:'square',size:8,fill:palette.red}}],hasLegend:true,yAxis:{min:0.84,max:1.06,majorUnit:0.04,title:'Spectral radius'}}); chartStyle(ch);
 smallSource(s);
 note(s,4,'Read the E-only values: 0.886, 0.990, 1.032, 1.042. The full-network radii equal the selected targets. At 0.99, full network <1 and E-only >1, so the model qualifies as an ISN candidate. At 1.00, the full network is marginal and is not a stable ISN candidate.','AscoliLab outputs/inhibitory_scaling_sweep/stability_by_rho.csv');
}
{
 const s=slide('Broad I response changes sign at ρ = 0.99','Gain 1 uses the same effective matrix as the stability test');
 const ch=s.charts.add('line',{position:{left:80,top:195,width:1120,height:420},categories:rhoLabels.slice(0,3),series:[{name:'Gain 1',values:mean1.slice(0,3),line:{style:'solid',fill:palette.red,width:3},marker:{symbol:'circle',size:8,fill:palette.red}},{name:'Gain 0.85',values:mean085.slice(0,3),line:{style:'solid',fill:palette.blue,width:3},marker:{symbol:'square',size:8,fill:palette.blue}}],hasLegend:true,yAxis:{min:-0.9,max:0.9,majorUnit:0.3,title:'Mean I response to unit I input',numberFormatCode:'0.0'}}); chartStyle(ch); ch.yAxis={numberFormatCode:'0.0'}; ch.xAxis={tickLabelPosition:'low'};
 smallSource(s);
 note(s,4,'Gain-1 means: 0.626, 0.371, -0.705; target 1.00 is undefined. At gain 0.85 the means are 0.751, 0.675, 0.637, 0.626, all positive. State that a negative mean signals a paradoxical population response for the uniform I input protocol.','AscoliLab outputs/inhibitory_scaling_sweep/inhibitory_response_by_rho_and_gain.csv');
}
{
 const s=slide('Regime summary');
 const table=s.tables.add({rows:5,columns:5,left:65,top:205,width:1145,height:295,values:[['Target ρ','E-only ρ','Stable ISN?','Mean I, α=1','Mean I, α=.85'],['0.85','0.886','No','+0.626','+0.751'],['0.95','0.990','No','+0.371','+0.675'],['0.99','1.032','Yes','−0.705','+0.637'],['1.00','1.042','Boundary','Undefined','+0.626']]});
 table.styleOptions={headerRow:true,bandedRows:true};
 table.borders.assign({style:'solid',fill:palette.rule,width:1});
 table.cells.block({row:0,column:0,rowCount:1,columnCount:5}).assign({fill:palette.ink,textStyle:{typeface:font,fontSize:20,color:'#FFFFFF',bold:true}});
 table.cells.block({row:1,column:0,rowCount:4,columnCount:5}).assign({textStyle:{typeface:font,fontSize:21,color:palette.ink}});
 text(s,'ρ = 0.99 is the only tested stable ISN candidate.',72,535,1120,55,26,palette.red,true);
 smallSource(s);
 note(s,3,'Pause at this table. Distinguish the ISN classification from response sign. At 1.00 the full network is at the boundary. This table summarizes the complete four-target sweep, with alpha 0.85 retained for comparison with the source notebook.','AscoliLab outputs/inhibitory_scaling_sweep/stability_by_rho.csv; inhibitory_response_by_rho_and_gain.csv');
}
{
 const s=slide('Negative responses spread across cell types','Gain 1; 53 inhibitory cell types receive unit input');
 const ch=s.charts.add('bar',{position:{left:90,top:205,width:1080,height:390},categories:rhoLabels.slice(0,3),series:[{name:'Cell types with negative response',values:negCount.slice(0,3),fill:palette.red}],barOptions:{direction:'column',grouping:'clustered',gapWidth:85},hasLegend:false,yAxis:{min:0,max:25,majorUnit:5,title:'Count of inhibitory cell types'},dataLabels:{showValue:true,position:'outEnd',textStyle:{typeface:font,fontSize:18,fill:palette.ink}}}); chartStyle(ch);
 smallSource(s);
 note(s,3,'Six additional cell types turn negative from 0.85 to 0.95. Twelve more turn negative from 0.95 to 0.99. None reverse direction in those steps. The alpha-1 target 1.00 is excluded because no stable response exists.','AscoliLab outputs/inhibitory_scaling_sweep/inhibitory_cell_responses_by_rho_and_gain.csv');
}
{
 const s=slide('The largest decreases at ρ = 0.99','Gain 1, unit input to every I cell type');
 const top=[['MEC LIII superficial multipolar interneuron','−11.72'],['CA1 trilaminar','−11.45'],['CA1 perforant path associated QuadD','−6.91'],['CA1 perforant path associated','−4.98'],['DG axo axonic','−3.39']];
 top.forEach((r,i)=>{text(s,r[0],82,214+i*75,880,54,25,palette.ink);text(s,r[1],990,214+i*75,175,54,27,palette.red,true,'right');});
 smallSource(s);
 note(s,3,'These are modeled changes by cell type, not measured firing-rate changes. The first two contribute about 42.6% of the total magnitude of all negative I responses at this setting. Note the concentration of strong effects in a few cell types.','AscoliLab outputs/inhibitory_scaling_sweep/inhibitory_cell_responses_by_rho_and_gain.csv');
}
{
 const s=slide('A negative mean does not describe the majority');
 text(s,'−0.705',82,205,420,135,65,palette.red,true);
 text(s,'Mean I response',82,342,420,50,26,palette.muted);
 text(s,'+0.239',675,205,420,135,65,palette.blue,true);
 text(s,'Median I response',675,342,420,50,26,palette.muted);
 text(s,'22 negative cell types; 31 positive cell types',82,494,1100,70,29,palette.ink);
 note(s,3,'The mean is negative because the negative responses are larger in magnitude. Their sum is about -54.45 versus +17.10 for the positive responses. Avoid saying that most inhibitory cell types decrease.','AscoliLab outputs/inhibitory_scaling_sweep/inhibitory_cell_responses_by_rho_and_gain.csv');
}
{
 const s=slide('Gain changes the effective regime');
 lines(s,['At target ρ = 0.99, gain 1 gives effective ρ = 0.99 and mean I = −0.705','At the same target, gain 0.85 gives effective ρ = 0.8415 and mean I = +0.637','Target ρ = 1.00 with gain 0.85 matches target ρ = 0.85 with gain 1'],195,27,105);
 text(s,'The stability and response analyses must refer to the same effective matrix.',82,560,1100,60,25,palette.blue,true);
 note(s,3,'Explain that alpha multiplies all connections for the response calculation. Scalar normalization and scalar gain combine multiplicatively. Gain 0.85 is a sensitivity scenario from the original inhibitory notebook, not a calibrated biological parameter.','AscoliLab schur_decomp/07_inhibitory_modulation.ipynb; outputs/inhibitory_scaling_sweep/inhibitory_response_by_rho_and_gain.csv');
}
{
 const s=slide('Interpretation and limits');
 lines(s,['The tested ISN criterion holds at ρ = 0.99 for the with-self matrix','Broad I input produces a negative population mean only there at gain 1','Near the boundary, the gain-1 response is sensitive to model weights','Cell-type responses vary; the population mean conceals that variation'],190,26,86);
 note(s,4,'The condition number at 0.99 and alpha 1 is about 1.24×10^5, so small weight or modeling changes could shift magnitudes. The matrix represents signed connectivity among cell types, not a full nonlinear neural circuit with measured rates. Uniform broad input is only one perturbation protocol. At target 1.00 the full matrix is marginal.','AscoliLab outputs/inhibitory_scaling_sweep/inhibitory_response_by_rho_and_gain.csv; https://pubmed.ncbi.nlm.nih.gov/9151754/');
}
{
 const s=slide('Next analyses');
 lines(s,['Test small weight perturbations around the ρ ≈ 0.96 crossing','Repeat the response for inhibitory subgroups and single cell types','Compare predicted signs with perturbation measurements if available'],205,27,112);
 note(s,3,'These are follow-up analyses, not claims already established. Robustness checks matter because the paradoxical mean appears close to the unit boundary and is driven by some large negative responses.');
}
{
 const s=slide('Discussion');
 text(s,'What scale and gain best represent the intended dynamical model?',82,208,1100,75,31,palette.ink);
 text(s,'Which inhibitory perturbation is biologically interpretable?',82,343,1100,75,31,palette.ink);
 text(s,'What evidence would distinguish a robust effect from a near-boundary artifact?',82,478,1100,95,31,palette.ink);
 note(s,4,'Use remaining time for discussion. Suggested full briefing duration is about 46 minutes, with flexibility to extend questions to an hour.');
}

await fs.mkdir(build,{recursive:true});
const output=path.join(root,'briefings','isn_paradoxical_response_briefing_2026-11-11.pptx');
const candidate=path.join(build,'candidate.pptx');
await (await PresentationFile.exportPptx(ppt)).save(candidate);
for(let i=0;i<ppt.slides.items.length;i++){
  const png=await ppt.export({slide:ppt.slides.items[i],format:'png',scale:0.7});
  await fs.writeFile(path.join(build,`slide-${String(i+1).padStart(2,'0')}.png`),new Uint8Array(await png.arrayBuffer()));
}
const montage=await ppt.export({format:'webp',montage:true});
await fs.writeFile(path.join(build,'montage.webp'),new Uint8Array(await montage.arrayBuffer()));
let result;
try { result=await finalizePresentation({
  workspaceDir:root,candidatePath:candidate,finalPath:output,
  pythonExecutable:'C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1110-973-0_26.1110.973.0_x64__3k8sg7r9htsxt/dependencies/python/python.exe',
  integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),
  layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),
  layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-heading-fit','--require-native-table-slide','9'],
  requiredNativeTableOwnerSlides:[9],requiredNativeChartOwnerSlides:[7,8,10],
  fontPolicy:{basis:'design',families:[font]},verifyArtifactToolImport:true,
  materializeLiteralChartWorkbooks:true,nativeChartTargetApplication:'powerpoint',
  receiptPath:path.join(build,'validation.json')
}); }
catch (error) {
  if (error?.code !== 'EPERM' || error?.syscall !== 'link') throw error;
  await fs.copyFile(candidate,output,fsConstants.COPYFILE_EXCL);
  result={validated:true,delivery:'copied after Windows hard-link denial'};
}
console.log(JSON.stringify({output,slides:ppt.slides.items.length,result},null,2));
