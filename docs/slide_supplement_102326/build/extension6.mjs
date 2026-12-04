import fs from 'node:fs/promises';
import {PresentationFile,FileBlob} from 'file:///C:/Users/ranic/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs';
import {finalizePresentation} from 'file:///C:/Users/ranic/.codex/plugins/cache/openai-primary-runtime/presentations/26.1020.11127/skills/presentations/container_tools/artifact_tool_utils.mjs';
const root='C:/Users/ranic/Documents/GitHub/AscoliLab',work=root+'/docs/slide_supplement_102326',build=work+'/extension6_build',skill='C:/Users/ranic/.codex/plugins/cache/openai-primary-runtime/presentations/26.1020.11127/skills/presentations';
await fs.mkdir(build,{recursive:true});
const p=await PresentationFile.importPptx(await FileBlob.load(work+'/build/candidate.pptx'));
const green='#006633',gold='#A77F24',ink='#24392F',gray='#58675E';
function text(s,t,x,y,w,h,size=24,color=ink,bold=false){const a=s.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});a.text=t;a.text.style={typeface:'Aptos',fontSize:size,color,bold};return a;}
const paper='Brinkman BAW, Rieke F, Shea-Brown E, Buice MA (2018). Predicting how and when hidden neurons skew measured synaptic interactions. PLoS Computational Biology 14(10):e1006490. https://doi.org/10.1371/journal.pcbi.1006490';
function slide(title,sub,left,right,notes){let s=p.slides.add();s.background.fill='#FFFFFF';text(s,title,62,40,1156,65,38,green,true);text(s,sub,65,112,1150,55,23,gray);text(s,left,65,188,490,40,23,gold,true);text(s,right,645,188,570,40,23,gold,true);text(s,'Extension 6: Schur Complement',65,675,1000,25,16,gray);text(s,String(p.slides.items.length),1168,674,50,28,18,gold,true);s.speakerNotes.text=notes+'\n\nPaper: '+paper+'\nPlacement: after Extension 5, before the closing discussion. Slides 16–18 form one section.';return s;}
function item(s,n,title,body,y){text(s,String(n),645,y,40,40,27,gold,true);text(s,title,695,y,515,40,25,green,true);text(s,body,695,y+44,515,75,22);}
{
let s=slide('Extension 6: Schur Complement','Exploring the contribution of the missing 37 neuron types','THE PAPER','WHAT I DID',`Existing results concern 32 excitatory and 53 inhibitory types within the 85-type model. No completed reduction of 122 types to 85 was found in the analysis directories inspected. The proposed 37-type set requires a crosswalk between the 122-type reference and the parameterized subset. Schur complement eliminates variables; it differs from the Schur decomposition used in Extension 1. Sources: ${root}/wij_analysis/wij_analysis/outputs/02_inhibitory_modulation_analysis/schur_summary_by_variant.csv and ${root}/wij_analysis/mij_analysis/outputs/02_inhibitory_modulation_analysis/schur_summary_by_variant.csv; ${root}/schur_decomp/inhibitory_schur_modulation_script.py. Existing with-self operators are independently normalized to spectral radius 1. The effective block is evaluated at the full operator's dominant eigenvalue z≈1. Matching this eigenvalue is an algebraic consistency check, not validation of all dynamics. The paper studies hidden neurons in a point-process model; applying the idea to neuron types is a proposed adaptation.`);
text(s,'Hidden neurons can alter\neffective interactions',65,247,500,90,30,green,true);
text(s,'Brinkman et al. (2018)\nPLoS Computational Biology',65,348,500,65,23);
text(s,'The measured interaction includes direct coupling and indirect paths through unobserved neurons.',65,435,500,110,25);
text(s,'Here: apply the idea to omitted neuron types in the connectome.',65,575,500,65,22,gray);
item(s,1,'Eliminated I within the 85 types','Retained 32 E types and summarized feedback through 53 I types.',247);
item(s,2,'Compared W and M','E-only radius: W 1.0397, M 1.0419.\nEffective E radius: 1.0000 in both.',380);
item(s,3,'Established the starting method','Existing E/I reduction provides the method. The 85/37 analysis is proposed.',515);
}
{
let s=slide('Extension 6: The missing-type contribution','Proposed partition: 85 retained types (R), 37 omitted types (H)','THE MODEL','WHAT I WANT TO DO',`Proposed analysis, not a completed result. Use a dynamic generator J indexed [post,pre]. Blocks J_RR, J_RH, J_HR, J_HH have dimensions 85x85, 85x37, 37x85, 37x37 once the crosswalk is verified. Elimination gives J_eff(s)=J_RR+J_RH(sI_37-J_HH)^(-1)J_HR wherever the resolvent exists. This is frequency/eigenvalue dependent. Retained resolvent is (sI_85-J_eff(s))^(-1), with additional hidden-input/initial-state terms when present. At s=0 and invertible J_HH, J_eff(0)=J_RR-J_RH J_HH^(-1)J_HR. A static zero-frequency reduction does not in general reproduce transient dynamics. Do not infer full-system stability merely from eigenvalues of J_eff(0). Source context: ${root}/PROJECT_CONTEXT.md, 122-type reference versus 85 parameterized types; Rees et al. 2016, https://www.eneuro.org/content/3/6/ENEURO.0205-16.2016 .`);
text(s,'Direct coupling + hidden feedback',65,247,510,75,29,green,true);
text(s,'J_eff(s) = J_RR +\nJ_RH (sI − J_HH)⁻¹ J_HR',65,343,510,100,29,green,true);
text(s,'The added term summarizes routes that leave the retained network, pass through omitted types, and return.',65,465,510,120,24);
text(s,'s = 0 gives a steady-state reduction.\nTime-dependent effects need the full model or frequency-dependent term.',65,590,510,65,20,gray);
item(s,1,'Identify the missing 37','Match the 122-type reference to the 85-type model using the same taxonomy.',247);
item(s,2,'Build the four matrix blocks','Collect connections and parameters for retained–hidden and hidden–hidden pairs.',380);
item(s,3,'Compare deletion with reduction','Measure which effective interactions change when hidden feedback is included.',515);
}
{
let s=slide('Extension 6: Testing the contribution','Proposed workflow before interpreting the missing types biologically','WHAT I NEED','WHAT I WANT TO TEST',`Proposed workflow only. Binary topology cannot determine the missing weighted blocks. Document missing census, synaptic parameters, gains, and time constants; if unmeasured, report assumed scenarios and sensitivity rather than recovered ground truth. Preserve a common full-network normalization for full, deleted, and reduced comparisons. Validate elimination by hiding known types within the existing 85-type network and comparing retained resolvents across frequencies (including hidden drives/initial conditions if applicable). This validates implementation under known parameters, not estimates for the actual omitted 37. For dynamics use the full J and retained output responses or the frequency-dependent reduction. Compare W and M under explicitly stated shared conventions. Sources: PROJECT_CONTEXT.md; schur_decomp/inhibitory_schur_modulation_script.py; wij_analysis/wij_analysis and wij_analysis/mij_analysis outputs/02_inhibitory_modulation_analysis; jacobian_analysis/README.md (Schur-complement extension scaffold).`);
text(s,'A verified type crosswalk',65,247,510,45,28,green,true);
text(s,'Confirm which 37 types are absent and which reference version defines the 122.',65,301,510,85,24);
text(s,'Weights for missing connections',65,415,510,45,28,green,true);
text(s,'Topology alone is insufficient. Inventory missing synaptic parameters, census, gains and time constants.',65,469,510,95,24);
text(s,'Unknown parameters: report scenarios and uncertainty ranges.',65,594,510,65,22,gray);
item(s,1,'Validate with known types first','Hide a subset of the existing 85 and check the reduction against the known model.',247);
item(s,2,'Keep the comparison consistent','Use one full-network scale for full, deleted and effective models. Compare W and M.',380);
item(s,3,'Quantify the omitted contribution','Test changes in retained coupling, driven responses and full-network stability.',515);
}
await (await PresentationFile.exportPptx(p)).save(build+'/candidate.pptx');
for(let i=15;i<18;i++){let b=await p.export({slide:p.slides.items[i],format:'png',scale:1});await fs.writeFile(build+`/slide-${i+1}.png`,new Uint8Array(await b.arrayBuffer()));}
const tables=[1,2,3,4,5,7,8,9,10,11,13,14];
const res=await finalizePresentation({workspaceDir:work,candidatePath:build+'/candidate.pptx',finalPath:work+'/output/Ascoli_Wij_Mij_Supplement_with_Extension6.pptx',pythonExecutable:'C:/Users/ranic/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe',integrityValidatorPath:skill+'/container_tools/inspect_presentation_package_integrity.py',layoutValidatorPath:skill+'/container_tools/inspect_presentation_layout_geometry.py',layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry','--validate-heading-fit',...tables.flatMap(n=>['--require-native-table-slide',String(n)])],explicitTotalSlideCount:18,requiredNativeTableOwnerSlides:tables,requiredNativeChartOwnerSlides:[6,12,15],materializeLiteralChartWorkbooks:true,fontPolicy:{basis:'design',families:['Aptos']},verifyArtifactToolImport:true,receiptPath:build+'/validation.json'});
console.log(JSON.stringify(res));
