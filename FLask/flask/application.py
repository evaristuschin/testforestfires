import pickle   
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler



from flask import Flask, request, jsonify, render_template
application = Flask(__name__)
app=application

##import ridge regressor and scaler
ridge_model = pickle.load(open('FLask/flask/ridge_model.pkl', 'rb'))
scaler=pickle.load(open('FLask/flask/scaler.pkl','rb'))




@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
       Temperature=float(request.form.get('Temperature'))
       RH=float(request.form.get('RH'))
       Ws=float(request.form.get('Ws'))
       Rain=float(request.form.get('Rain'))
       FFMC=float(request.form.get('FFMC'))
       DMC=float(request.form.get('DMC'))
       ISI=float(request.form.get('ISI'))
       Classes=float(request.form.get('Classes'))
       Region=float(request.form.get('Region'))

       # Scale the input features
       input_features = np.array([[Temperature, RH, Ws, Rain, FFMC, DMC, ISI, Classes, Region]])
       scaled_features = scaler.transform(input_features)

       # Make prediction
       prediction = ridge_model.predict(scaled_features)

       return render_template('home.html', predictions=prediction[0])

    else:
        return render_template('home.html')
 

if __name__ == '__main__':
    app.run(host="0.0.0.0")