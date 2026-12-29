#!/usr/bin/env python
# coding: utf-8

# In[69]:


import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import streamlit as st
st.title("CreditWise")
st.success("Application is running!")

# In[70]:


df = pd.read_csv("loan_approval_data.csv")


# In[71]:


df.head()
df.info()


# In[72]:


categorical_cols = df.select_dtypes(include = ["str"]).columns
numerical_cols = df.select_dtypes(include = ["float64"]).columns


# In[73]:


from sklearn.impute import SimpleImputer
num_imp = SimpleImputer(strategy = "mean")
df[numerical_cols] = num_imp.fit_transform(df[numerical_cols])
cat_imp = SimpleImputer(strategy = "most_frequent")
df[categorical_cols] = cat_imp.fit_transform(df[categorical_cols])


# In[74]:


df.head()


# EDA 

# In[17]:


class_count = df['Loan_Approved'].value_counts()
plt.pie(class_count,labels = ["No","Yes"],autopct = "%1.1f%%")


# In[18]:


#analyze categories
# gender_count = df["Gender"].value_counts()
# ax = sns.barplot(gender_count)
# ax.bar_label(ax.containers[0])
education_cnt = df["Education_Level"].value_counts()
sns.barplot(education_cnt)


# In[19]:


fig, axes = plt.subplots(2,2)
sns.boxplot(ax=axes[0,0],data=df,x="Loan_Approved",y="Applicant_Income")
sns.boxplot(ax=axes[0,1],data=df,x="Loan_Approved",y="Credit_Score")
sns.boxplot(ax=axes[1,0],data=df,x="Loan_Approved",y="DTI_Ratio")
sns.boxplot(ax=axes[1,1],data=df,x="Loan_Approved",y="Savings")
plt.tight_layout()


# In[20]:


#relation of credit score with loan approval
sns.histplot(
    data = df,
    x = "Credit_Score",
    hue = "Loan_Approved",
    bins = 20,
    multiple = "dodge"
)


# In[75]:


df = df.drop("Applicant_ID",axis = 1)


# In[76]:


df.head()


# In[77]:


#encode
from sklearn.preprocessing import LabelEncoder,OneHotEncoder
le = LabelEncoder()
df["Education_Level"] = le.fit_transform(df["Education_Level"])
df['Loan_Approved'] = le.fit_transform(df["Loan_Approved"])


# In[78]:


cols = cols = ["Employment_Status", "Marital_Status", "Loan_Purpose", "Property_Area", "Gender", "Employer_Category"]
ohe =  OneHotEncoder(drop = 'first',sparse_output=False,handle_unknown = 'ignore')
encoded = ohe.fit_transform(df[cols])
encoded_df = pd.DataFrame(encoded, columns=ohe.get_feature_names_out(cols), index=df.index)
df = pd.concat([df.drop(columns = cols),encoded_df],axis = 1)


# In[79]:


df.head()
df.info()


# In[80]:


nums_cols = df.select_dtypes(include="number")
corr_matrix = nums_cols.corr()

plt.figure(figsize=(15,8))
sns.heatmap(
    corr_matrix,
    annot = True,
    cmap = "coolwarm",
    fmt = ".2f"
)


# In[81]:


corr_matrix["Loan_Approved"].sort_values(ascending = False)


# In[89]:


X = df.drop('Loan_Approved',axis = 1)
y = df["Loan_Approved"]

X_train,X_test,y_train,y_test = train_test_split(
    X,y,test_size = 0.2,random_state = 42 
)
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# In[90]:


#logisticRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

model = LogisticRegression()
model.fit(X_train_scaled,y_train)

y_pred = model.predict(X_test_scaled)

print(f"cm:{confusion_matrix(y_test,y_pred)}")
print(f"accuracy_score:{accuracy_score(y_test,y_pred)*100}%")
print(f"precision_score:{precision_score(y_test,y_pred)*100}%")
print(f"recall_score:{recall_score(y_test,y_pred)*100}%")
print(f"f1_score:{f1_score(y_test,y_pred)*100}%")


# In[91]:


#knn
from sklearn.neighbors import KNeighborsClassifier
knn = KNeighborsClassifier(n_neighbors = 5)
knn.fit(X_train_scaled,y_train)

y_pred = knn.predict(X_test_scaled)

print(f"cm:{confusion_matrix(y_test,y_pred)}")
print(f"accuracy_score:{accuracy_score(y_test,y_pred)*100}%")
print(f"precision_score:{precision_score(y_test,y_pred)*100}%")
print(f"recall_score:{recall_score(y_test,y_pred)*100}%")
print(f"f1_score:{f1_score(y_test,y_pred)*100}%")


# In[92]:


#naive bayes
from sklearn.naive_bayes import GaussianNB

nb_model = GaussianNB()
nb_model.fit(X_train_scaled, y_train)
y_pred = nb_model.predict(X_test_scaled)

print(f"cm:{confusion_matrix(y_test,y_pred)}")
print(f"accuracy_score:{accuracy_score(y_test,y_pred)*100}%")
print(f"precision_score:{precision_score(y_test,y_pred)*100}%")
print(f"recall_score:{recall_score(y_test,y_pred)*100}%")
print(f"f1_score:{f1_score(y_test,y_pred)*100}%")


# In[93]:


#feature Engineering
df["Credit_Score_sq"] = df["Credit_Score"]**2
df["DTI_Ratio_sq"] = df["DTI_Ratio"]**2

X = df.drop(columns = ["Credit_Score","DTI_Ratio","Loan_Approved"])
y = df["Loan_Approved"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# In[94]:


model = LogisticRegression()
model.fit(X_train_scaled,y_train)

y_pred = model.predict(X_test_scaled)

print(f"cm:{confusion_matrix(y_test,y_pred)}")
print(f"accuracy_score:{accuracy_score(y_test,y_pred)*100}%")
print(f"precision_score:{precision_score(y_test,y_pred)*100}%")
print(f"recall_score:{recall_score(y_test,y_pred)*100}%")
print(f"f1_score:{f1_score(y_test,y_pred)*100}%")


# In[95]:


from sklearn.neighbors import KNeighborsClassifier
knn = KNeighborsClassifier(n_neighbors = 5)
knn.fit(X_train_scaled,y_train)

y_pred = knn.predict(X_test_scaled)

print(f"cm:{confusion_matrix(y_test,y_pred)}")
print(f"accuracy_score:{accuracy_score(y_test,y_pred)*100}%")
print(f"precision_score:{precision_score(y_test,y_pred)*100}%")
print(f"recall_score:{recall_score(y_test,y_pred)*100}%")
print(f"f1_score:{f1_score(y_test,y_pred)*100}%")


# In[96]:


from sklearn.naive_bayes import GaussianNB

nb_model = GaussianNB()
nb_model.fit(X_train_scaled, y_train)
y_pred = nb_model.predict(X_test_scaled)

print(f"cm:{confusion_matrix(y_test,y_pred)}")
print(f"accuracy_score:{accuracy_score(y_test,y_pred)*100}%")
print(f"precision_score:{precision_score(y_test,y_pred)*100}%")
print(f"recall_score:{recall_score(y_test,y_pred)*100}%")
print(f"f1_score:{f1_score(y_test,y_pred)*100}%")


# In[ ]:




