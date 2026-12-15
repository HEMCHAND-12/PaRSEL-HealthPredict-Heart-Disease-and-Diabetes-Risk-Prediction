from pathlib import Path
import sys,json,time
sys.path.insert(0,'/tmp/report_browser_deps')
from playwright.sync_api import sync_playwright
from PIL import Image
OUT=Path(__file__).resolve().parents[1]; DEST=OUT/'09_PROJECT_SCREENSHOTS_AND_OUTPUTS';DEST.mkdir(exist_ok=True)
records=[]
with sync_playwright() as p:
 browser=p.chromium.launch(executable_path='/usr/bin/google-chrome',headless=True,args=['--no-sandbox','--disable-dev-shm-usage'])
 page=browser.new_page(viewport={'width':1440,'height':1200},device_scale_factor=2)
 page.goto('http://localhost:18501',wait_until='networkidle',timeout=60000)
 page.get_by_role('button',name='Estimate',exact=True).wait_for(timeout=60000)
 def snap(name,note):
  page.screenshot(path=str(DEST/(name+'.png')),full_page=True)
  with Image.open(DEST/(name+'.png')) as im:im.save(DEST/(name+'.png'),dpi=(300,300))
  records.append({'filename':name+'.png','description':note,'source':'Actual local Streamlit app; synthetic inputs','captured_at':time.strftime('%Y-%m-%dT%H:%M:%S%z')})
 snap('Application_Home_Page','Actual default heart interface with synthetic default values.')
 page.get_by_role('button',name='Estimate',exact=True).click()
 page.get_by_text('Estimated heart-disease risk probability',exact=True).wait_for(timeout=60000)
 snap('Prediction_Output_01','Current heart model prediction for synthetic default values; fixed 0.50 threshold.')
 # Another synthetic, plausible form, not a real health record.
 page.get_by_label('Systolic blood pressure',exact=True).fill('160');page.get_by_label('Systolic blood pressure',exact=True).press('Tab')
 page.get_by_label('Diastolic blood pressure',exact=True).fill('95');page.get_by_label('Diastolic blood pressure',exact=True).press('Tab')
 page.get_by_role('button',name='Estimate',exact=True).click();page.wait_for_timeout(1500)
 snap('Prediction_Output_02','Synthetic heart input with pressure 160/95; no label or correctness claim.')
 page.get_by_label('Diastolic blood pressure',exact=True).fill('170');page.get_by_label('Diastolic blood pressure',exact=True).press('Tab')
 page.get_by_role('button',name='Estimate',exact=True).click();page.get_by_text('Prediction blocked. Correct the highlighted input values first.',exact=True).wait_for(timeout=30000)
 snap('Sample_Test_Cases','Actual validation blocking for synthetic invalid diastolic pressure.')
 # Streamlit task selectbox uses a combobox with visible choices.
 page.get_by_role('combobox').first.click();page.get_by_role('option',name='Diabetes risk',exact=True).click()
 page.get_by_text('Enter the eight model inputs',exact=True).wait_for(timeout=60000)
 snap('Input_Interface','Actual diabetes interface before estimation; synthetic defaults.')
 page.get_by_role('button',name='Estimate',exact=True).click();page.get_by_text('Estimated diabetes-risk probability',exact=True).wait_for(timeout=60000)
 snap('Prediction_Output_03','Deployed diabetes model with synthetic defaults and frozen max-F1 threshold.')
 (DEST/'Actual_UI_Text.txt').write_text(page.locator('body').inner_text())
 browser.close()
(DEST/'Screenshot_Manifest.json').write_text(json.dumps(records,indent=2))
print(json.dumps(records,indent=2))
