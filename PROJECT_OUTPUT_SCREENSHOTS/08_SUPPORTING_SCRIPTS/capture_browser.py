import json,time
from pathlib import Path
from playwright.sync_api import sync_playwright
O=Path(__file__).resolve().parents[1];S=O/'08_SUPPORTING_SCRIPTS'
for folder in ['01_APPLICATION_INTERFACE','02_INPUT_AND_PREDICTION_SCREENSHOTS','03_ADDITIONAL_OUTPUTS']: (O/folder).mkdir(exist_ok=True)
cases=json.loads((S/'test_plan.json').read_text()); shots=[]
labels={'gender':'Gender','age':'Age','height':'Height','weight':'Weight','ap_hi':'Systolic blood pressure','ap_lo':'Diastolic blood pressure','cholesterol':'Cholesterol','gluc':'Glucose','smoke':'Smoking','alco':'Alcohol use','active':'Physical activity','hypertension':'Hypertension','heart_disease':'Heart disease','smoking_history':'Smoking history','bmi':'BMI','HbA1c_level':'HbA1c level','blood_glucose_level':'Blood glucose level'}
with sync_playwright() as p:
 browser=p.chromium.launch(executable_path='/usr/bin/google-chrome',headless=True,args=['--no-sandbox'])
 page=browser.new_page(viewport={'width':1920,'height':1440},device_scale_factor=1)
 page.goto('http://127.0.0.1:8501');page.get_by_role('button',name='Estimate',exact=True).wait_for(timeout=90000);page.wait_for_timeout(1200)
 def capture(rel,title,case=None):
  page.wait_for_timeout(900);page.screenshot(path=str(O/rel),full_page=True);shots.append(dict(filename=rel,title=title,case=case))
 capture('01_APPLICATION_INTERFACE/01_Application_Home_Page.png','Default heart model home page')
 capture('01_APPLICATION_INTERFACE/03_Input_Interface.png','Eleven cardiovascular inputs')
 for c in cases:
  page.goto('http://127.0.0.1:8501');page.get_by_role('button',name='Estimate',exact=True).wait_for(timeout=90000)
  model=page.get_by_role('combobox',name='Model',exact=True);model.click();page.get_by_role('option',name=c['mode'],exact=True).click();page.wait_for_timeout(500)
  for k,v in c['input'].items():
   label=labels[k]
   if isinstance(v,str):
    page.get_by_role('combobox',name=label,exact=True).click();page.get_by_role('option',name=v,exact=True).click()
   else:
    field=page.get_by_role('spinbutton',name=label,exact=True);field.fill(str(v));field.press('Tab')
   page.wait_for_timeout(180)
  page.wait_for_timeout(500)
  n=c['id'];folder=f'02_INPUT_AND_PREDICTION_SCREENSHOTS/TestCase_{n:02d}';(O/folder).mkdir(exist_ok=True)
  if n<=3: capture(f'{folder}/{ {1:"05",2:"08",3:"11"}[n]}_TestCase_{n:02d}_Input.png',f'Test case {n:02d} inputs',n)
  start=time.perf_counter();page.get_by_role('button',name='Estimate',exact=True).click()
  if n==6:
   page.get_by_text('Prediction blocked. Correct the highlighted input values first.',exact=True).wait_for(timeout=30000);c['status']='PASS';c['browser_response']='Prediction blocked. Correct the highlighted input values first.'
   capture('03_ADDITIONAL_OUTPUTS/19_Error_Handling.png','Invalid blood-pressure input blocked',n)
  else:
   metric=page.locator('[data-testid="stMetricValue"]');metric.wait_for(timeout=60000);page.get_by_text(f"Predicted class: {c['result']['predicted_class']}",exact=True).wait_for(timeout=30000);page.wait_for_timeout(500)
   text=page.locator('[data-testid="stMain"]').inner_text(); c['browser_response']=text;c['display_probability']=metric.inner_text()
   expected=f"{c['result']['probability']:.1%}";assert c['display_probability']==expected,(c,expected)
   assert f"Predicted class: {c['result']['predicted_class']}" in text
   c['status']='PASS'
   prefix={1:'07',2:'10',3:'13',4:'14',5:'15'}[n]
   capture(f'{folder}/{prefix}_TestCase_{n:02d}_Prediction.png',f'Test case {n:02d} genuine prediction',n)
   if n==5:
    capture('03_ADDITIONAL_OUTPUTS/16_Prediction_Confidence.png','Diabetes probability and frozen threshold',n)
    capture('03_ADDITIONAL_OUTPUTS/20_Successful_Application_Execution.png','Successful diabetes application execution',n)
  c['browser_response_seconds']=time.perf_counter()-start
  (S/'browser_results.json').write_text(json.dumps(cases,indent=2));(S/'screenshot_manifest.json').write_text(json.dumps(shots,indent=2))
 browser.close()
print(f'Completed {len(cases)} cases; {len(shots)} screenshots')
