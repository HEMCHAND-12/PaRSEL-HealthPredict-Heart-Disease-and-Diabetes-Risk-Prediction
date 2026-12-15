import sys,json,hashlib,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import app,joblib,pandas as pd
OUT=ROOT/'PROJECT_OUTPUT_SCREENSHOTS'; S=OUT/'08_SUPPORTING_SCRIPTS'
files={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.rglob('*') if p.is_file() and not any(x in p.parts for x in ['.git','.venv','__pycache__','PROJECT_OUTPUT_SCREENSHOTS']) and p.suffix not in ['.zip']}
(S/'original_file_hashes.json').write_text(json.dumps(files,indent=2))
hp,hc=app.selected_heart_paths(); heart=joblib.load(hp); dia=joblib.load(app.MODEL_PATH)
h=pd.read_csv(ROOT/'splits/heart_cardio_demo_test_rows.csv');d=pd.read_csv(ROOT/'tests/fixtures/demo_test_rows.csv')
print('Heart card:',hc); print('Heart thresholds',heart.thresholds_)
print('Diabetes thresholds',dia.named_steps['parsel'].thresholds_)
cases=[]
for i in [0,1,2]:
 v=h.iloc[i].to_dict(); maps={'gender':{1:'Woman',2:'Man'},'cholesterol':{1:'Normal',2:'Above normal',3:'Well above normal'},'gluc':{1:'Normal',2:'Above normal',3:'Well above normal'},'smoke':{0:'No',1:'Yes'},'alco':{0:'No',1:'Yes'},'active':{0:'No',1:'Yes'}}
 v.update({k:m[v[k]] for k,m in maps.items()});t=time.perf_counter(); r=app.score_heart_input(heart,v); elapsed=time.perf_counter()-t
 cases.append(dict(id=len(cases)+1,mode='Heart disease risk',input=v,result=r,score_seconds=elapsed,source=f'splits/heart_cardio_demo_test_rows.csv data row {i+1}',expected='Unknown: fixture contains no outcome labels'))
# Choose fixed meaningful profiles; no outcome is assumed for these constructed inputs.
for v in [dict(gender='Male',age=28.,hypertension='No',heart_disease='No',smoking_history='never',bmi=23.,HbA1c_level=5.,blood_glucose_level=100.),dict(gender='Female',age=65.,hypertension='Yes',heart_disease='Yes',smoking_history='former',bmi=35.,HbA1c_level=8.5,blood_glucose_level=250.)]:
 t=time.perf_counter();r=app.score_input(dia,v);elapsed=time.perf_counter()-t
 cases.append(dict(id=len(cases)+1,mode='Diabetes risk',input=v,result=r,score_seconds=elapsed,source='Constructed valid demonstration profile',expected='Unknown: no independently measured outcome'))
v=cases[0]['input'].copy();v['ap_lo']=v['ap_hi'];cases.append(dict(id=6,mode='Heart disease risk',input=v,result=None,score_seconds=None,source='Case 01 with diastolic pressure equal to systolic pressure',expected='Prediction blocked',warnings=app.validate_heart_inputs(v)))
(S/'test_plan.json').write_text(json.dumps(cases,indent=2));(S/'runtime_metadata.json').write_text(json.dumps(dict(python=sys.version,heart_artifact=str(hp.relative_to(ROOT)),heart_card=str(hc.relative_to(ROOT))),indent=2))
print(json.dumps(cases,indent=2))
