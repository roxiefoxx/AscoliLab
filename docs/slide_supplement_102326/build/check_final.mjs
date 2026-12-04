import fs from 'node:fs/promises';
import {PresentationFile,FileBlob} from 'file:///C:/Users/ranic/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs';
const base='C:/Users/ranic/Documents/GitHub/AscoliLab/docs/slide_supplement_102326';
const p=await PresentationFile.importPptx(await FileBlob.load(base+'/output/Ascoli_Wij_Mij_Supplement.pptx'));
for(let i=0;i<p.slides.items.length;i++){let b=await p.export({slide:p.slides.items[i],format:'png',scale:1});await fs.writeFile(base+'/build/final-'+String(i+1).padStart(2,'0')+'.png',new Uint8Array(await b.arrayBuffer()));}
console.log('Rendered final 15 slides');
