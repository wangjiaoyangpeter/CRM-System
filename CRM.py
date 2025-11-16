import streamlit as st
import pandas as pd
import random as r
import altair as alt
import numpy as np
from datetime import datetime,timedelta
from pathlib import Path
from scipy import stats
from scipy.stats import chi2_contingency
alt.renderers.set_embed_options(renderer="svg")

BASE_DIR = Path().parent
DATA_DIR = BASE_DIR / "data"
CSV_contact_PATH = DATA_DIR / "records_contact.csv"
CSV_tran_PATH = DATA_DIR / "records_transaction.csv"
DATA_DIR.mkdir(parents=True, exist_ok=True)

def stop(df):
    if df is None:
        st.error("请上传文件")
        st.stop()

def random_contact():
    return pd.DataFrame({"id":list(range(1,101)),
                         "name":[f"客户{i}" for i in range(100)],
                         "company":sorted([f"公司{r.randint(1,50)}" for _ in range(100)]),
                         "stage":[r.choice(["Qualified","Proposal","Lost","Lead","Won"])for _ in range(100)],
                         "Deal_value":[r.randint(6000,200000) for _ in range(100)]})
def random_transaction(contact):
    a=datetime(2025,1,1)-datetime(2005,1,1)
    return pd.DataFrame({"customer_id":[r.choice(range(1,101)) for _ in range(10000)],
                            "date":[datetime(2005,1,1)+timedelta(days=r.randint(0,a.days)) for _ in range(10000)],
                            "amount":[r.randint(6000,200000) for _ in range(10000)]},
                            )


with st.sidebar:
    st.subheader("基础数据生成与上传")
    demo=st.toggle("选择使用随机数据",value=True)
    if demo:
        contact=random_contact() if not CSV_contact_PATH.exists() else pd.read_csv(CSV_contact_PATH) 
        contact.to_csv(CSV_contact_PATH,index=False)
        
        tran=random_transaction(contact) if not CSV_tran_PATH.exists() else pd.read_csv(CSV_tran_PATH)
        tran.to_csv(CSV_tran_PATH,index=False)
        with st.form("刷新数据"):
            button=st.form_submit_button("刷新数据")
            if button:
                contact=random_contact() 
                contact.to_csv(CSV_contact_PATH,index=False)
                
                tran=random_transaction(contact) 
                tran.to_csv(CSV_tran_PATH,index=False)
                st.success("数据刷新完成")
    else:
        up_A = st.file_uploader("上传 CSV（列包含：name, company,stage,Deal_value）", type=["csv"])
        up_B = st.file_uploader("上传 CSV（列包含：customer_id,date,amount）", type=["csv"])
        contact=pd.read_csv(up_A) if up_A else None
        tran=pd.read_csv(up_B) if up_B else None
        if not up_A and not up_B:
            st.error("请上传文件")
            st.stop()
    if st.checkbox("显示数据"):
        st.write(contact)
        st.write(tran)


with st.expander("管道与成交分析"):
    stop(contact)
    g=contact.groupby("stage")
    cnt=g["id"].count().rename("leads")
    val=g["Deal_value"].sum().rename("values")
    stage_count=pd.concat([cnt,val],axis=1).reset_index()
    bara=alt.Chart(stage_count).mark_bar()
    chart1=bara.encode(x="stage:N",y="leads:Q")
    chart2=bara.encode(x="stage:N",y="values:Q")
    st.altair_chart(chart1,use_container_width=True)
    st.altair_chart(chart2,use_container_width=True)

    # 计算成交和流失数量
    won = (contact["stage"] == "Won").sum()
    lost = (contact["stage"] == "Lost").sum()
    total = won + lost
    won_rate = won / total if total > 0 else 0.0
    
    
    cols = st.columns(4)
    metrics = [
        ("Won 数", f"{won:.0f}"),
        ("Lost 数", f"{lost:.0f}"),
        ("Total 数", f"{total:.0f}"),
        ("Won 率", f"{won_rate:.2%}")
    ]
    
   
    for col, (label, value) in zip(cols, metrics):
        col.metric(label, value)
        
    if st.checkbox("显示数据"):
        st.write(stage_count)

with st.expander("RFM 分析"):
    stop(tran)
    tran["date"]=pd.to_datetime(tran["date"])
    points=st.slider("选择分位数",min_value=2,max_value=100,value=5)
    tran_cus=tran.groupby("customer_id")
    today=tran_cus.date.max()+pd.Timedelta(days=1)
    last_date=tran_cus.date.max().rename("last_date")
    freq=tran_cus.date.count().rename("freq")
    sum_amount=tran_cus.amount.sum().rename("sum_amount")
    
    rfm_df = pd.concat([last_date, freq, sum_amount], axis=1).reset_index()
    rfm_df['r_score'] = pd.qcut(rfm_df['last_date'], q=points, labels=False, duplicates='drop') + 1
    rfm_df['f_score'] = pd.qcut(rfm_df['freq'], q=points, labels=False, duplicates='drop') + 1
    rfm_df['m_score'] = pd.qcut(rfm_df['sum_amount'], q=points, labels=False, duplicates='drop') + 1
    rfm_df['rfm_score'] = rfm_df['r_score'] + rfm_df['f_score'] + rfm_df['m_score']
    
    chart1=alt.Chart(rfm_df).mark_circle(size=90).encode(
        x="f_score:Q",
        y="m_score:Q",
        color="rfm_score:Q"
    )
    st.altair_chart(chart1,use_container_width=True)
    


with st.expander("A/B测试数据管理"):
    
    stop(contact)
    mask = contact.stage.isin(["Lead","Qualified","Proposal"])
    
    with st.expander("查看符合条件的潜在客户"):
        st.write(contact[mask])
    
    CSV_conv_PATH = DATA_DIR / "records_conversation.csv"
    
 
    st.subheader("A/B测试数据管理")
    col1, col2 = st.columns(2)
    
    with col1:
        with st.form("修改响应数据", clear_on_submit=True):
            st.write("重置现有测试数据")
            button = st.form_submit_button("删除当前响应数据")
        if button and CSV_conv_PATH.exists():
            CSV_conv_PATH.unlink()
            st.success("原响应数据已删除，可以重新开始测试")
    
    with col2:
        st.info("💡 提示：删除数据后可以重新分配变体并标记响应情况")
    
    if CSV_conv_PATH.exists():
        st.success("检测到已存在的测试数据，将基于现有数据进行分析")
        eligible = pd.read_csv(CSV_conv_PATH)
    else:
        st.info("未检测到测试数据，请为潜在客户分配变体并标记响应情况")
        with st.form("响应数据", clear_on_submit=True):
            contact.loc[mask, "variant"] = np.random.choice(["A","B"], size=mask.sum())
            contact.loc[mask, "responded"] = False
            
            st.write("请标记每个客户是否响应了您的营销活动：")
            uploaded_file = st.file_uploader("上传 CSV（列包含：id,variant,responded）(若无则随机分配)", type=["csv"])
            if uploaded_file is not None:
                eligible = pd.read_csv(uploaded_file)
            else:
                eligible = contact[mask][["id","variant","responded"]].sample(frac=r.random())

            submit = st.form_submit_button("提交响应数据", type="primary")
        if submit:
            for i in eligible.index:
                contact.loc[i,"responded"]=True
            eligible=contact[mask][["id","variant","responded"]]
            eligible.to_csv(CSV_conv_PATH, index=0)
            st.success("响应数据已保存，正在进行分析...")

 
    st.subheader("详细A/B测试指标")


    conv = eligible.groupby("variant").responded.mean().reset_index(name="conversation")
    
    
    
    
    st.subheader("A/B变体响应率对比")
    
   
    chart = alt.Chart(conv).mark_bar(size=100).encode(
        x=alt.X('variant:N', title='变体'),
        y=alt.Y('conversation:Q', 
                title='响应率',
                axis=alt.Axis(format='.1%')),
        color=alt.Color('variant:N', 
                       scale=alt.Scale(range=['#3498db', '#e74c3c']),
                       legend=None),
        tooltip=[
            alt.Tooltip('variant:N', title='变体'),
            alt.Tooltip('conversation:Q', title='响应率', format='.2%')
        ]
    ).properties(
        width=400,
        height=300
    )
    
  
    text = chart.mark_text(
        align='center',
        baseline='bottom',
        dy=-5
    ).encode(
        text=alt.Text('conversation:Q', format='.1%')
    )
    
    
    final_chart = (chart + text).configure_view(strokeWidth=0)
    
    st.altair_chart(final_chart, use_container_width=True)
    
    
    
