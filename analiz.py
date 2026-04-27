import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# rastgele bir dataset aldım bu dataseti öğrendiklerim ile analiz ettim bankanın
# müşteri kaybı yaş ile korelasyonu yüksek en çokta 45 yaşında peak yapıyorum bankadan ayrılma oranı
# aynı zamanda ülke olarakta almanyadaki müşterilerin ayrılma yüzdesi diğer ülkere göre daha fazla

df = pd.read_csv('data/Bank Customer Churn Prediction.csv')

#print(df.head())
#print(df.info())
#print(df['country'].value_counts())
pd.set_option('display.max_columns', None)
#print(df.describe())

#print(df['tenure'].value_counts())

df.drop('customer_id', axis=1, inplace=True)

#sns.pairplot(df)
#plt.show()
#plt.figure(figsize=(15,8))
#sns.heatmap(df.corr(numeric_only=True), annot=True)
#plt.show()

from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()

df['gender'] = le.fit_transform(df['gender'])

#print(df['gender'].head(10))

df = pd.get_dummies(df, columns=['country'], drop_first=True)


#print(df.columns)

#print(df.head())

#plt.figure(figsize=(7,5))
#sns.countplot(data=df, x='churn', palette='viridis')
#plt.title('Müşteri Kayıp Durumu (0: Kalan, 1: Giden)', fontsize=14)
#plt.xlabel('Churn Durumu')
#plt.ylabel('Müşteri Sayısı')
#plt.show()

#plt.figure(figsize=(15,8))
#korelasyon = df.corr()

#sns.heatmap(korelasyon, annot=True)
#plt.title('Hangi Özellik Churn (Terk Etme) ile İlişkili?', fontsize=15)
#plt.show()
#print(korelasyon['churn'].sort_values(ascending=False))


plt.figure(figsize=(10, 6))


#sns.kdeplot(data=df[df['churn'] == 0]['age'], label='Kalan Müşteriler', fill=True, color='blue')
#sns.kdeplot(data=df[df['churn'] == 1]['age'], label='Terk Eden Müşteriler', fill=True, color='red')

#plt.title('Yaş Gruplarına Göre Müşteri Kayıp Yoğunluğu', fontsize=14)
#plt.xlabel('Yaş')
#plt.ylabel('Yoğunluk')
#plt.legend()
#plt.show()

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

X = df.drop('churn', axis=1)
y = df['churn']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.25, random_state = 42)

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

models = {
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(),
    "Logistic Regression": LogisticRegression(),
    "SVM": SVC(),

}

def evaluate_models(models, X_train, y_train, X_test, y_test):
    results = []

    for name, model in models.items():

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)


        accuracy = accuracy_score(y_test, y_pred)
        confusion = confusion_matrix(y_test, y_pred)
        classification = classification_report(y_test, y_pred)


        results.append({
            "name": name,
            "accuracy": accuracy
        })


        print(f"\nMODEL: {name}")
        print("=" * 40)
        print("Karmaşıklık Matrisi:")
        print(confusion)
        print("\nSınıflandırma Raporu:")
        print(classification)
        print(f"Accuracy: {accuracy:.4f}")


    return pd.DataFrame(results).sort_values(by=['accuracy'], ascending=False)


summary_table = evaluate_models(models, X_train, y_train, X_test, y_test)

print("\n" + "-" * 20)
print("GENEL KARŞILAŞTIRMA")
print("-" * 20)
print(summary_table.to_string(index=False))


forest_params = {
    "n_estimators" : [1,50,200,1000],
    "criterion" : ["gini", "entropy"],
    "max_depth" : [1,10,200,400],
    "min_samples_split" : [2,10,50,100],

}


from sklearn.model_selection import GridSearchCV


searchin = GridSearchCV(estimator=RandomForestClassifier(), param_grid=forest_params, cv=5, n_jobs=-1)
searchin.fit(X_train, y_train)
y_pred = searchin.predict(X_test)

print(searchin.best_params_)
print(searchin.best_score_)
print(accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))