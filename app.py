from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
from fastapi.responses import HTMLResponse

# Load artifacts
model = joblib.load('decision_tree_model.joblib')
feature_columns = joblib.load('feature_columns.joblib')
gender_le = joblib.load('gender_encoder.joblib')


app = FastAPI(
    title= "Diabetes Diagnosis Prediction",
    description="Predicts diabetes diagnosis using Decision Tree (recall: 0.8125)",
    version="1.0"
)


class PatientData(BaseModel):
    age:int
    gender: str # "Male" / "Female"
    bmi: float 
    blood_pressure_systolic: int 
    blood_pressure_diastolic: int
    glucose_level:float 
    hba1c:float    
    physical_activity_hours_per_week:float
    family_history_diabetes:int # 0 or 1 
    smoking_status:str # "Former" "Never" "Current"

# @app.get("/")
# def home():
#     return {"status": "running", "expected_features": list(feature_columns)}

# ---- FRONTEND ----
@app.get("/", response_class=HTMLResponse)
def frontend():
    return """
    <html>
    <head><title>Diabetes Diagnosis Predictor</title>
    <style>

    body{font-family:Arial;max-width:600px;margin:40px auto;background:#f4f6f9;padding:20px}

    .card{background:white;padding:25px;border-radius:12px;box-shadow:0 4px 10px rgba(0,0,0,0.1)}

    input,select{width:100%;padding:10px;margin:8px 0 15px 0;border-radius:6px;border:1px solid #ccc}

    button{background:#007bff;color:white;padding:12px;width:100%;border:none;border-radius:6px;font-size:16px;cursor:pointer}

    button:hover{background:#0056b3}

    #result{margin-top:20px;padding:15px;background:#e8f5e9;border-radius:8px;font-size:18px;display:none}

    </style>

    </head>

    <body>

    <div class="card">

    <h2>Diabetes Diagnosis Predictor</h2>

    <label>Age</label><input id="age" type="number" value="45">

    <label>Gender</label><select id="gender"><option>Female</option><option>Male</option></select>

    <label>BMI</label><input id="bmi" type="number" step="0.1" value="27.5">

    <label>Systolic Blood Pressure</label><input id = "sbp" type="number" value = "120">

    <label>Diastolic Blood Pressure</label><input id = "dbp" type="number" value = "70">

    <label>Glucose Level</label><input id="gl" type="number" step="0.1" value="99.5">

    <label>Glycated Haemoglobin (HbA1c)</label><input id="hba1c" type="number" step="0.1" value="5.7">

    <label>Physical Activites Hours per Week</label><input id="phys" type="number" step="0.1" value="3.7">

    <label>Family Diabetes History (0=No, 1=Yes)</label><select id="hist"><option value="1">1 - Yes</option><option value="0">0 - No</option></select>

    <label>Smoking Status</label><select id="ss"><option>Former</option><option>Current</option><option>Never</option></select>

    <button onclick="predict()">Predict Diabetes Diagnosis</button>

    <div id="result"></div>

    </div>
    <script>
async function predict(){
  const resultDiv = document.getElementById('result');
  resultDiv.style.display='block';
  resultDiv.innerHTML = 'Loading... please wait...';

  try {
    const data = {
      age: parseInt(document.getElementById('age').value),
      gender: document.getElementById('gender').value,
      bmi: parseFloat(document.getElementById('bmi').value),
      blood_pressure_systolic: parseInt(document.getElementById('sbp').value),
      blood_pressure_diastolic: parseInt(document.getElementById('dbp').value),
      glucose_level: parseFloat(document.getElementById('gl').value),
      hba1c: parseFloat(document.getElementById('hba1c').value),
      physical_activity_hours_per_week: parseFloat(document.getElementById('phys').value),
      family_history_diabetes: parseInt(document.getElementById('hist').value),
      smoking_status: document.getElementById('ss').value
    };

    const res = await fetch('/predict', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(data)});
    const out = await res.json();

    if('predicted_diabetes_diagnosis' in out){
      const pred = out.predicted_diabetes_diagnosis;
      const text = pred === 1 ? 'Yes - Diabetes Predicted' : 'No - Diabetes Not Predicted';
      resultDiv.innerHTML = '<b>Predicted Diabetes Diagnosis: ' + pred + ' - ' + text + '</b><br>' + out.interpretation;
    } else {
      resultDiv.innerHTML = 'Server Error: ' + JSON.stringify(out);
    }
  } catch(err) {
    resultDiv.innerHTML = 'JS Error: ' + err.message;
  }
}
</script>
    </body></html>
    """

@app.post("/predict")
def predict(data: PatientData):
    raw = data.model_dump()
    df_input = pd.DataFrame([raw])

    #Same LabelEncoder as training
    df_input['gender_enc'] = gender_le.transform(df_input['gender'])
    df_input.drop('gender', axis=1, inplace=True)

    #Same get_dummies with drop_first=True
    df_input = pd.get_dummies(df_input, columns=['smoking_status'], drop_first=True)

    #CRITICAL for drop_first=True: Reindex to match training columns
    #If input was NHIS, it will create column. If not, it will fill 0.
    df_input = df_input.reindex(columns= list(feature_columns), fill_value=0)


    pred = int(model.predict(df_input)[0])

    return {
        "predicted_diabetes_diagnosis": int(pred),
        "interpretation": "(0 = No and 1 = Yes)"
    }

# document.getElementById('result').innerHTML = '<b>Predicted Diabetes Diagnosis: ' + out.predicted_diabetes_diagnosis + '</b>';
#   if(out.predicted_diabetes_diagnosis){
    #    document.getElementById('result').innerHTML = '<b>Predicted Diabetes Diagnosis: ' + out.predicted_diabetes_diagnosis + '</b>';
    #   } else {
    #     document.getElementById('result').innerHTML = 'Error: ' + JSON.stringify(out);
    #   }
    # }
    # <script>
    #     async function predict(){
    #       const data = {
    #         age: parseInt(document.getElementById('age').value),
    #         gender: document.getElementById('gender').value,
    #         bmi: parseFloat(document.getElementById('bmi').value),
    #         blood_pressure_systolic: parseInt(document.getElementById('sbp').value),
    #         blood_pressure_diastolic: parseInt(document.getElementById('dbp').value),
    #         glucose_level: parseFloat(document.getElementById('gl').value),
    #         hba1c: parseFloat(document.getElementById('hba1c').value), 
    #         physical_activity_hours_per_week:parseFloat(document.getElementById('phys').value),
    #         family_history_diabetes:parseInt(document.getElementById('hist').value),
    #         smoking_status: document.getElementById('ss').value
    #       };
    #       const res = await fetch('/predict', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(data)});
    #       const out = await res.json();
          
    #       document.getElementById('result').style.display='block';
      
    #       if('predicted_diabetes_diagnosis' in out){
    #         const pred = out.predicted_diabetes_diagnosis;
    #         const text = pred === 1 ? 'Yes - Diabetes Predicted' : 'No - Diabetes Not Predicted';
    #         resultDiv.innerHTML = '<b>Predicted Diabetes Diagnosis: ' + pred + ' - ' + text + '</b><br>' + out.interpretation;
    #       } else {
    #         resultDiv.innerHTML = 'Error: ' + JSON.stringify(out);
    #       }
    #     } catch(err){
    #       resultDiv.innerHTML = 'JS Error: ' + err.message;
    #     }
    #     </script>