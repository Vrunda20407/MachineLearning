#!/usr/bin/env python
# coding: utf-8

# In[27]:


import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split


# In[28]:


df = pd.read_csv("shop_smart_ecommerce.csv")


# In[29]:


df.head()
df.info()


# In[30]:


X = df.drop("Revenue", axis = 1)
y = df["Revenue"].astype(int)


# In[31]:


num_data = X.select_dtypes(include = ['int64','float64']).columns
cat_data = X.select_dtypes(include = ['str','bool']).columns


# In[36]:


from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.pipeline import Pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_data),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_data)
    ]
)


# In[37]:


from sklearn.tree import DecisionTreeClassifier
dt = DecisionTreeClassifier(
    max_depth=6,              
    min_samples_leaf=30,      
    class_weight="balanced",  
    random_state=42
)


# In[40]:


pipe = Pipeline(
    steps=[
        ("preprocess", preprocessor),
        ("model", dt)
    ]
)


# In[42]:


X_train,X_test,y_train,y_test = train_test_split(
    X,y,test_size = 0.2,random_state = 42
)
pipe.fit(X_train,y_train)


# In[43]:


y_pred = pipe.predict(X_test)


# In[46]:


from sklearn.metrics import f1_score, classification_report, confusion_matrix
print(f"f1_score:{f1_score(y_pred,y_test)}")
print(f"\nclassification:\n{classification_report(y_pred,y_test)}")
print(f"\nconfusion_matrix:\n{confusion_matrix(y_pred,y_test)}")


# In[45]:


from sklearn.model_selection import GridSearchCV

param_grid = {
    "model__max_depth": [4, 6, 8],
    "model__min_samples_leaf": [20, 30, 50]
}

grid = GridSearchCV(
    pipe,
    param_grid,
    scoring="f1",
    cv=5,
    n_jobs=-1
)

grid.fit(X_train, y_train)

print("Best F1:", grid.best_score_)
print("Best params:", grid.best_params_)


# In[ ]:




