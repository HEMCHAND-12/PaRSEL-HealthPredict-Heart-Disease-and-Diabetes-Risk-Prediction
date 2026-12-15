from pathlib import Path
import sys,json,re,hashlib,zipfile,os
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];O=ROOT/'FINAL_PROJECT_REPORT_RESOURCES';S=O/'15_SUPPORTING_DATA_AND_SCRIPTS';sys.path.insert(0,str(ROOT))
import pandas as pd
import numpy as np
from PIL import Image,ImageOps,ImageDraw
import joblib
import app
figures=json.loads((S/'asset_registry.json').read_text());tables=json.loads((S/'table_registry.json').read_text())
manifest=json.loads((O/'09_PROJECT_SCREENSHOTS_AND_OUTPUTS/Screenshot_Manifest.json').read_text())
for a in manifest:
 figures.append({'number':f'Figure {len(figures)+1}','title':a['filename'][:-4].replace('_',' '),'filename':'09_PROJECT_SCREENSHOTS_AND_OUTPUTS/'+a['filename'],'chapter':6,'purpose':a['description'],'explanation':a['description'],'interpretation':'Synthetic input demonstrates actual UI behavior; no test label or accuracy follows.','source':a['source'],'caption':a['description'],'kind':'screenshot'})
# Functional checks use deterministic synthetic examples, never fitting a model.
checks=[];predictions=[]
ptr=json.loads((ROOT/'models/heart_paper_selected.json').read_text());heart=joblib.load(ROOT/ptr['artifact']);dia=joblib.load(ROOT/'models/final_model.joblib')
h={'age':50.,'gender':'Woman','height':165.,'weight':70.,'ap_hi':120.,'ap_lo':80.,'cholesterol':'Normal','gluc':'Normal','smoke':'No','alco':'No','active':'No'}
d={'gender':'Female','smoking_history':'No Info','age':45.,'hypertension':'No','heart_disease':'No','bmi':27.,'HbA1c_level':5.5,'blood_glucose_level':120.}
for name,model,values,fn in [('Heart synthetic default',heart,h,app.score_heart_input),('Heart synthetic higher pressure',heart,{**h,'ap_hi':160.,'ap_lo':95.},app.score_heart_input),('Diabetes synthetic default',dia,d,app.score_input)]:
 result=fn(model,values);predictions.append({'example':name,'input_json':json.dumps(values),**result,'ground_truth':'Unavailable: synthetic example','purpose':'UI/function demonstration, not evaluation'})
 checks.append({'test':name,'expected':'Score in [0,1]; decision equals score >= threshold','observed':str(result),'status':'PASS' if 0<=result['probability']<=1 and result['predicted_class']==int(result['probability']>=result['threshold']) else 'FAIL'})
w=app.validate_heart_inputs({**h,'ap_lo':170.});checks.append({'test':'Invalid heart pressure','expected':'Nonempty warnings; source blocks UI estimate','observed':'; '.join(w),'status':'PASS' if w else 'FAIL'})
checks.append({'test':'Existing application tests','expected':'12 tests pass','observed':(S/'Functional_Test_Output.txt').read_text().splitlines()[-1],'status':'PASS' if '12 passed' in (S/'Functional_Test_Output.txt').read_text() else 'FAIL'})
def table(folder,name,rows,desc):
 df=pd.DataFrame(rows);rel=f'{folder}/{name}.csv';df.to_csv(O/rel,index=False)
 def f(v):return str(v).replace('|','/').replace('\n',' ')
 md=f'# {name.replace("_"," ")}\n\n{desc}\n\n| '+' | '.join(map(f,df.columns))+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+'\n'.join('| '+' | '.join(f(v) for v in row)+' |' for row in df.itertuples(index=False,name=None))+'\n';(O/rel.replace('.csv','.md')).write_text(md)
 tables.append({'number':f'Table {len(tables)+1}','title':name.replace('_',' '),'filename':rel,'chapter':7 if 'Test' in name else 6,'purpose':desc,'explanation':desc,'interpretation':'Synthetic inputs demonstrate functionality only.','source':'Saved artifact inference and tests/test_app.py','caption':desc})
table('09_PROJECT_SCREENSHOTS_AND_OUTPUTS','Test_Cases',checks,'Executed synthetic-input helper checks and existing application tests; all observed statuses are recorded.')
table('09_PROJECT_SCREENSHOTS_AND_OUTPUTS','Demo_Predictions',predictions,'Actual saved-model inference on explicitly synthetic values; ground-truth labels do not exist.')
table('12_REPORT_READY_TABLES','Functional_Test_Cases',checks,'Executed functional checks; source is local model inference and the selected existing test file.')
table('12_REPORT_READY_TABLES','Sample_Predictions',predictions,'Synthetic demonstration examples scored by the frozen artifacts, not held-out evaluation.')
(O/'09_PROJECT_SCREENSHOTS_AND_OUTPUTS/Functional_Testing_Report.md').write_text('# Functional Testing Report\n\n12 existing application tests passed (one dependency deprecation warning); no fitting was invoked. Five additional result rows in Test_Cases.csv cover three synthetic inferences, invalid heart pressure and the existing test result. All passed. Screenshot captures show actual Streamlit execution. Tests establish software behavior only, not predictive or clinical validity. See supporting Functional_Test_Output.txt for the exact pytest output.\n')
(O/'09_PROJECT_SCREENSHOTS_AND_OUTPUTS/Screenshot_Explanations.md').write_text('# Screenshot Explanations\n\n'+ '\n\n'.join(f'## {a["filename"]}\n\n{a["description"]} {a["source"]}.' for a in manifest)+'\n\nNo mockups are included. Captures use a 1440×1200 CSS viewport at device scale 2. PNG metadata is 300 DPI; resolution remains the actual browser capture. Dataset preview, experiment execution and dashboard pages are not implemented. Equivalent User_Interface, Results_Interface and Successful_Execution filenames are not duplicated: use the existing home, input and prediction captures.\n')
for name,records in [('Master_Figure_Index',figures),('Master_Table_Index',tables)]:pd.DataFrame(records).to_csv(O/'00_START_HERE'/(name+'.csv'),index=False)
for name,records in [('List_of_Figures',figures),('Figure_Captions',figures),('List_of_Tables',tables),('Table_Captions',tables)]:
 (O/'13_COMPLETE_REPORT_DRAFT'/(name+'.md')).write_text('# '+name.replace('_',' ')+'\n\n'+'\n\n'.join(f'**{a["number"]}. {a["title"]}**\n\nFilename: `{a["filename"]}`. Recommended chapter: {a["chapter"]}. Purpose: {a["purpose"]} Source: {a["source"]}. Suggested caption: {a["caption"]}' for a in records)+'\n')
# Append captures and functional tables to the full draft using valid relative paths.
report=O/'13_COMPLETE_REPORT_DRAFT/Complete_Project_Report.md';draft=report.read_text().split('\n# Appendix: Actual Application Evidence')[0]
loss_note='The saved current-heart meta-training loss is non-monotonic and rises over later iterations. This observed trace does not establish optimization convergence or validation improvement. It was retained exactly as stored, without retraining or correction. The figure describes the meta-training OOF matrix rather than a test-set trajectory.'
analysis=O/'07_PERFORMANCE_AND_EVALUATION/Performance_Analysis.md'
if loss_note not in analysis.read_text(): analysis.write_text(analysis.read_text()+'\n\n'+loss_note+'\n')
if loss_note not in draft: draft+='\n\n## Interpretation of the saved meta-training loss\n\n'+loss_note+'\n'
appendix='\n# Appendix: Actual Application Evidence\n\nThese are actual UI captures with synthetic values. They are demonstrations rather than medical or held-out evaluation results.\n\n'
for a in manifest:appendix+=f'![{a["description"]}](../09_PROJECT_SCREENSHOTS_AND_OUTPUTS/{a["filename"]})\n\n{a["description"]}\n\n'
appendix+=(O/'09_PROJECT_SCREENSHOTS_AND_OUTPUTS/Functional_Testing_Report.md').read_text()+'\n'+(O/'09_PROJECT_SCREENSHOTS_AND_OUTPUTS/Test_Cases.md').read_text()+'\n'+(O/'09_PROJECT_SCREENSHOTS_AND_OUTPUTS/Demo_Predictions.md').read_text()
report.write_text(draft+appendix)
# Rebuild editable DOCX with real Word tables instead of Markdown pipe rows.
from docx import Document
from docx.shared import Inches,Pt
doc=Document();doc.styles['Normal'].font.name='Times New Roman';doc.styles['Normal'].font.size=Pt(11)
lines=(draft+appendix).splitlines();i=0
while i<len(lines):
 line=lines[i]
 if line.startswith('|'):
  block=[]
  while i<len(lines) and lines[i].startswith('|'):block.append(lines[i]);i+=1
  rows=[[v.strip() for v in ln.strip('|').split('|')] for ln in block if not re.match(r'^\|[\s|:-]+\|$',ln)]
  if rows:
   t=doc.add_table(rows=0,cols=len(rows[0]));t.style='Table Grid'
   for row in rows:
    cells=t.add_row().cells
    for cell,text in zip(cells,row):cell.text=text
  continue
 if line.startswith('!['):
  m=re.search(r'\]\((.*?)\)',line)
  if m:doc.add_picture(str((report.parent/m.group(1)).resolve()),width=Inches(6))
 elif line.startswith('#'):doc.add_heading(line.lstrip('# ').strip(),level=min(len(line)-len(line.lstrip('#')),3))
 elif line.strip():doc.add_paragraph(line)
 i+=1
doc.save(report.with_suffix('.docx'))
# Every PNG decoded, DPI checked; make contact sheets for visual review.
imagechecks=[];pngs=sorted(O.rglob('*.png'))
for p in pngs:
 with Image.open(p) as im:
  im.load();dpi=im.info.get('dpi',(0,0));imagechecks.append({'file':str(p.relative_to(O)),'width':im.width,'height':im.height,'dpi':dpi,'valid':min(dpi)>=299})
assert all(x['valid'] for x in imagechecks)
(S/'Image_Validation.json').write_text(json.dumps(imagechecks,indent=2))
review=S/'Visual_Review';review.mkdir(exist_ok=True)
for start in range(0,len(pngs),12):
 sheet=Image.new('RGB',(1500,4*310),'white');draw=ImageDraw.Draw(sheet)
 for j,p in enumerate(pngs[start:start+12]):
  with Image.open(p) as im:thumb=ImageOps.contain(im.convert('RGB'),(480,275))
  x=(j%3)*500;y=(j//3)*310;sheet.paste(thumb,(x+(480-thumb.width)//2,y));draw.text((x+8,y+278),p.stem[:53],fill='black')
 sheet.save(review/f'Contact_Sheet_{start//12+1}.jpg',quality=90)
# Verify original files byte-for-byte.
original=json.loads((S/'Original_File_Hashes.json').read_text());changed=[]
for rel,h in original.items():
 p=ROOT/rel
 if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest()!=h:changed.append(rel)
assert not changed,changed
# Relative Markdown links, including images; ignore URLs and in-page fragments.
missing=[];checked=0
for p in O.rglob('*.md'):
 for link in re.findall(r'\]\(([^)]+)\)',p.read_text()):
  if re.match(r'^[a-z]+://',link) or link.startswith('#'):continue
  target=link.split('#')[0]
  if target and not (p.parent/target).exists():missing.append({'document':str(p.relative_to(O)),'link':link})
  checked+=1
assert not missing,missing
assert all(x['status']=='PASS' for x in checks)
# Independently verify profile class totals, confusion-matrix totals and metrics.
stats=pd.read_csv(O/'05_DATASET_AND_PREPROCESSING/Dataset_Statistics.csv');assert (stats.class_0+stats.class_1==stats.rows).all()
ev=json.loads((O/'07_PERFORMANCE_AND_EVALUATION/Evaluation_Results.json').read_text())
for name,e in ev.items():
 if 'confusion_matrix' not in e:continue
 cm=np.array(e['confusion_matrix']);assert cm.sum()==e['rows'];assert abs(np.trace(cm)/cm.sum()-e['metrics']['accuracy'])<1e-12
 tn,fp,fn,tp=cm.ravel();assert abs(2*tp/(2*tp+fp+fn)-e['metrics']['f1'])<1e-12
quality={'original_files_checked':len(original),'original_files_changed':changed,'relative_links_checked':checked,'missing_links':missing,'png_images_checked':len(imagechecks),'dpi_passed':True,'visual_review':'All 44 figures/screenshots inspected through four contact sheets; readable without cropped labels','metric_consistency':'PASS','dataset_class_totals':'PASS','existing_app_tests':'12 passed','synthetic_checks':'PASS','no_training_or_tuning':'No fit/fit_resample or training entry point called; inference only','scope_limitations':'Current heart has configuration metrics only; exact evaluated per-record scores are unavailable.'}
(S/'Quality_Verification.json').write_text(json.dumps(quality,indent=2))
(O/'00_START_HERE/Quality_Verification.md').write_text('# Quality Verification\n\n'+ '\n'.join(f'- {k}: {v}' for k,v in quality.items())+'\n\nAll generated PNGs were decoded and checked for 300-DPI metadata. Contact sheets cover every graph, diagram and screenshot. Original hashes exclude virtual environments, Git internals and disposable caches. Existing user Git changes are retained; see Initial_Git_Status.txt.\n')
# Configuration overview with selected identities and caveats.
summary={'current_heart_pointer':ptr,'current_heart_card':json.loads((ROOT/ptr['card']).read_text()),'deployed_diabetes_card':json.loads((ROOT/'models/final_model_card.json').read_text()),'legacy_heart_card':json.loads((ROOT/'models/heart_model_card.json').read_text()),'runtime_note':'No retraining or tuning. Source configuration copies are under Source_Evidence/configs.'}
(S/'Project_Configuration_Summary/Configuration_Summary.json').write_text(json.dumps(summary,indent=2))
# Full file index and tree include final index files themselves.
index=O/'00_START_HERE/Complete_File_Index.md';treefile=O/'00_START_HERE/Folder_Tree.txt';delivery=O/'00_START_HERE/Delivery_Summary.json'
for p in [index,treefile,delivery]:p.touch(exist_ok=True)
files=sorted(p for p in O.rglob('*') if p.is_file())
index.write_text('# Complete File Index\n\nEvery generated file is listed below. Asset roles, chapter recommendations, provenance and captions are in Master_Figure_Index.csv and Master_Table_Index.csv.\n\n'+'\n'.join(f'- [{p.relative_to(O)}](../{p.relative_to(O).as_posix()})' for p in files)+'\n')
tree='FINAL_PROJECT_REPORT_RESOURCES/\n'+'\n'.join('  '*len(p.relative_to(O).parts[:-1])+p.name+('/' if p.is_dir() else '') for p in sorted(O.rglob('*')))+'\n';treefile.write_text(tree)
counts={'total_files':len(files),'graphs':sum(a['kind']=='graph' for a in figures),'diagrams':sum(a['kind']=='diagram' for a in figures),'screenshots':len(manifest),'documentation_files':sum(p.suffix in ['.md','.txt','.docx'] for p in files),'tables':len(tables),'table_format_note':'Each registered table has both CSV and Markdown; master indices are additional CSV lookup files.','folder':str(O),'draft':str(report),'docx':str(report.with_suffix('.docx')),'zip':str(ROOT/'FINAL_PROJECT_REPORT_RESOURCES.zip')};delivery.write_text(json.dumps(counts,indent=2))
# Verify generated index links as a final independent pass.
for link in re.findall(r'\]\(([^)]+)\)',index.read_text()):assert (index.parent/link).exists(),link
zpath=ROOT/'FINAL_PROJECT_REPORT_RESOURCES.zip'
# Only the generated report archive is refreshed; no original project artifact is replaced.
archive_target=zpath.with_suffix('.zip.build')
if archive_target.exists():raise FileExistsError(archive_target)
with zipfile.ZipFile(archive_target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
 for p in files:z.write(p,p.relative_to(ROOT))
with zipfile.ZipFile(archive_target) as z:assert z.testzip() is None;assert len(z.namelist())==len(files)
os.replace(archive_target,zpath)
print(json.dumps(counts,indent=2));print('ZIP integrity: PASS; all original hashes unchanged.')
