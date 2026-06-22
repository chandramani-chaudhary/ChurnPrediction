import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report,confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
from sklearn.metrics import accuracy_score
from sklearn.metrics import recall_score
from sklearn.metrics import precision_score

df = pd.read_csv('/Users/chandramani/Desktop/Churn/churn/cleaned _churn_dataset.csv')

def predict_churn():
    features =['gender', 'SeniorCitizen', 'Partner', 'Dependents', 'tenure',
       'PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity',
       'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV',
       'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod',
       'MonthlyCharges', 'TotalCharges']
    target =['Churn']
    x=df[features]
    y=df[target]
    x_train,x_test,y_train,y_test=train_test_split(
      x,y,test_size=0.2,random_state=42
    )
    scaler=StandardScaler()
    x_train_scale=scaler.fit_transform(x_train) #xi=mean/sd
    x_test_scale = scaler.transform(x_test)
    model =LogisticRegression(
    solver='liblinear',class_weight ='balanced',random_state=42
    )
    model.fit(x_train_scale,y_train)
    y_pred = model.predict(x_test_scale)
    
    return features, target, x_train,x_test,y_train,y_test,y_pred,scaler,model 