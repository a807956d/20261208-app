import pandas as pd
import seaborn as sns
import streamlit as st
import plotly.express as px
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

st.set_page_config(page_title='Titanic 生存預測', page_icon='🚢', layout='wide')
NUM = ['pclass', 'age', 'sibsp', 'parch', 'fare']
CAT = ['sex', 'embarked']
FEATURES = NUM + CAT

@st.cache_data
def load_data():
    return sns.load_dataset('titanic')[FEATURES + ['survived']].dropna(subset=['survived'])

@st.cache_resource
def train_model(df):
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df['survived'], test_size=0.2, random_state=42,
        stratify=df['survived'])
    preprocessor = ColumnTransformer([
        ('num', SimpleImputer(strategy='median'), NUM),
        ('cat', Pipeline([('impute', SimpleImputer(strategy='most_frequent')),
                          ('encode', OneHotEncoder(handle_unknown='ignore'))]), CAT)])
    model = Pipeline([('preprocess', preprocessor),
                      ('classifier', RandomForestClassifier(n_estimators=200, random_state=42))])
    model.fit(X_train, y_train)
    return model, accuracy_score(y_test, model.predict(X_test))

st.title('🚢 Titanic 鐵達尼號生存預測系統')
st.caption('歷史乘客資料分析與機器學習預測')
try:
    df = load_data()
except Exception as exc:
    st.error('無法讀取 Seaborn 資料集，請確認網路連線。')
    st.exception(exc)
    st.stop()
model, accuracy = train_model(df)
a,b,c,d = st.columns(4)
a.metric('乘客總數', len(df))
b.metric('生存人數', int(df.survived.sum()))
c.metric('整體生存率', f'{df.survived.mean():.1%}')
d.metric('測試集準確率', f'{accuracy:.1%}')
st.header('📊 乘客資料分析')
vis = df.copy()
vis['性別'] = vis.sex.map({'male':'男性','female':'女性'})
vis['艙等'] = vis.pclass.map({1:'一等艙',2:'二等艙',3:'三等艙'})
vis['生存狀態'] = vis.survived.map({0:'未生存',1:'生存'})
left,right = st.columns(2)
for col, field in [(left,'性別'),(right,'艙等')]:
    rates = vis.groupby(field)['survived'].mean().mul(100).reset_index(name='生存率 (%)')
    fig = px.bar(rates,x=field,y='生存率 (%)',color=field,title=f'不同{field}生存率',text_auto='.1f')
    fig.update_yaxes(range=[0,100])
    fig.update_layout(showlegend=False)
    col.plotly_chart(fig, use_container_width=True)
left,right = st.columns(2)
left.plotly_chart(px.pie(vis,names='生存狀態',title='生存人數分布'),use_container_width=True)
right.plotly_chart(px.histogram(vis,x='age',color='生存狀態',nbins=20,title='年齡與生存狀態分布',labels={'age':'年齡'},barmode='overlay',opacity=0.65),use_container_width=True)
st.caption('圖表採用原始有效觀測值；年齡圖不包含缺失年齡。模型缺失值填補僅使用訓練資料。')
st.divider()
st.header('🔮 乘客生存預測')
with st.form('prediction'):
    left,right = st.columns(2)
    with left:
        sex = st.selectbox('性別',['male','female'],format_func=lambda x: {'male':'男性','female':'女性'}[x])
        age = st.number_input('年齡',0.0,100.0,25.0,0.5)
        sibsp = st.number_input('同行兄弟姊妹及配偶數',0,20,0)
        embarked = st.selectbox('登船港口',['S','C','Q'],format_func=lambda x:{'S':'Southampton（南安普敦）','C':'Cherbourg（瑟堡）','Q':'Queenstown（皇后鎮）'}[x])
    with right:
        pclass = st.selectbox('乘客艙等',[1,2,3],format_func=lambda x:f'{x} 等艙')
        fare = st.number_input('船票價格（英鎊）',min_value=0.0,value=32.0,step=1.0)
        parch = st.number_input('同行父母及子女數',0,20,0)
    submitted = st.form_submit_button('開始預測',type='primary',use_container_width=True)
if submitted:
    passenger = pd.DataFrame([dict(pclass=pclass,age=age,sibsp=sibsp,parch=parch,fare=fare,sex=sex,embarked=embarked)])[FEATURES]
    prediction = model.predict(passenger)[0]
    probability = float(model.predict_proba(passenger)[0,list(model.classes_).index(1)])
    if prediction == 1:
        st.success('預測結果：可能生存')
    else:
        st.warning('預測結果：可能未生存')
    st.metric('模型估計生存機率',f'{probability:.1%}')
    st.progress(probability)
st.caption('本系統僅供歷史資料分析與機器學習教學使用，模型機率並非經校準的真實生存機率。')
