import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.ensemble import IsolationForest

st.set_page_config(page_title="InsiderWatch", page_icon="📊", layout="wide")

st.markdown("""
<style>
.stApp{background:#f4f7fc;color:#17233b}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#101b2d,#17263d)}
[data-testid="stSidebar"] *{color:#f8fafc}
.block-container{padding-top:1.8rem;max-width:1600px}
[data-testid="stMetric"]{background:#fff;border:1px solid #e2e8f0;border-radius:14px;padding:16px;box-shadow:0 3px 12px #0f172a0d}
[data-testid="stMetricLabel"]{color:#42516b!important;font-weight:700}
[data-testid="stMetricValue"]{color:#1456d9!important;font-weight:800}
h1,h2,h3{color:#17233b}
.section-title{font-size:1.15rem;font-weight:800;color:#173a78;margin:1rem 0}
[data-testid="stDataFrame"]{background:white;border:1px solid #e2e8f0;border-radius:10px}
.stDownloadButton button{background:#2463eb;color:white;border-radius:8px}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def generate_data():
    np.random.seed(42)
    companies = [
        ("RELIANCE","Reliance Industries"),("TCS","Tata Consultancy Services"),
        ("INFY","Infosys"),("HDFCBANK","HDFC Bank"),("WIPRO","Wipro"),
        ("ICICIBANK","ICICI Bank"),("ITC","ITC Limited"),("SBIN","State Bank of India")
    ]
    rows=[]
    for i in range(150):
        symbol, company=companies[i%len(companies)]
        qty=int(np.random.randint(100,12000))
        price=round(np.random.uniform(100,3000),2)
        rows.append({
            "Company":company,"Symbol":symbol,"Insider":f"Insider {i+1}",
            "Designation":np.random.choice(["Director","CEO","CFO","Promoter"]),
            "Exchange":np.random.choice(["NSE","BSE"]),
            "Transaction Type":np.random.choice(["Buy","Sell"]),
            "Quantity":qty,"Price":price,
            "Transaction Date":pd.Timestamp("2026-01-01")+pd.Timedelta(days=int(np.random.randint(0,340))),
            "Disclosure Date":pd.Timestamp("2026-12-01")+pd.Timedelta(days=int(np.random.randint(0,10)))
        })
    return pd.DataFrame(rows)

def build_anomalies(data):
    analysis=data.copy()
    features=np.log1p(analysis[["Transaction Value","Quantity"]])
    model=IsolationForest(contamination=0.08,random_state=42)
    analysis["Model Result"]=model.fit_predict(features)
    vlim=analysis["Transaction Value"].quantile(.95)
    qlim=analysis["Quantity"].quantile(.95)
    analysis["Review Reason"]=""
    analysis.loc[analysis["Transaction Value"]>vlim,"Review Reason"]+="High transaction value; "
    analysis.loc[analysis["Quantity"]>qlim,"Review Reason"]+="High share quantity; "
    analysis["Review Status"]=np.where(
        (analysis["Model Result"]==-1)|(analysis["Review Reason"]!=""),
        "Flagged for review","Normal"
    )
    analysis.loc[(analysis["Model Result"]==-1)&(analysis["Review Reason"]==""),"Review Reason"]="Unusual combination of transaction features"
    return analysis

# Sidebar navigation
st.sidebar.markdown("## 📊 InsiderWatch")
st.sidebar.caption("INDIAN STOCK MARKET  |  NSE & BSE")
st.sidebar.markdown("---")
page=st.sidebar.radio(
    "NAVIGATION",
    ["Dashboard","Market Overview","Transaction Analytics","Insider Tracking",
     "Anomaly Detection","Transactions","Upload Data","About"],
    label_visibility="visible"
)
st.sidebar.markdown("---")
st.sidebar.markdown("### Data controls")
uploaded_file=st.sidebar.file_uploader("Upload transaction CSV",type=["csv"])

if uploaded_file:
    try:
        df=pd.read_csv(uploaded_file)
        data_source="Uploaded CSV"
    except Exception as exc:
        st.error(f"Could not read CSV: {exc}")
        st.stop()
else:
    df=generate_data()
    data_source="Synthetic demonstration data"

required=["Company","Symbol","Insider","Designation","Exchange","Transaction Type","Quantity","Price","Transaction Date","Disclosure Date"]
if not all(c in df.columns for c in required):
    st.error("Your CSV is missing required columns.")
    st.write("Required columns:",required)
    st.stop()

df["Quantity"]=pd.to_numeric(df["Quantity"],errors="coerce")
df["Price"]=pd.to_numeric(df["Price"],errors="coerce")
df["Transaction Value"]=df["Quantity"]*df["Price"]
df["Transaction Type"]=df["Transaction Type"].astype(str).str.strip().str.title()
df["Transaction Date"]=pd.to_datetime(df["Transaction Date"],errors="coerce")
df=df.dropna(subset=["Quantity","Price","Transaction Value","Transaction Date"])
df=df[df["Transaction Type"].isin(["Buy","Sell"])].copy()
if df.empty:
    st.warning("No valid transactions found.")
    st.stop()

st.sidebar.markdown("### Transaction filters")
company_options=["All"]+sorted(df["Company"].astype(str).unique().tolist())
exchange_options=["All"]+sorted(df["Exchange"].astype(str).unique().tolist())
company_filter=st.sidebar.selectbox("Company",company_options)
exchange_filter=st.sidebar.selectbox("Exchange",exchange_options)
type_filter=st.sidebar.selectbox("Transaction type",["All","Buy","Sell"])

filtered=df.copy()
if company_filter!="All": filtered=filtered[filtered["Company"]==company_filter]
if exchange_filter!="All": filtered=filtered[filtered["Exchange"]==exchange_filter]
if type_filter!="All": filtered=filtered[filtered["Transaction Type"]==type_filter]
if filtered.empty:
    st.warning("No transactions match the selected filters.")
    st.stop()

buy=int((filtered["Transaction Type"]=="Buy").sum())
sell=int((filtered["Transaction Type"]=="Sell").sum())
total_value=filtered["Transaction Value"].sum()
analyzed=build_anomalies(filtered) if len(filtered)>=10 else pd.DataFrame()
flagged=analyzed[analyzed["Review Status"]=="Flagged for review"] if not analyzed.empty else pd.DataFrame()

def show_kpis():
    a,b,c,d=st.columns(4)
    a.metric("Total Transactions",f"{len(filtered):,}")
    b.metric("Buy Transactions",f"{buy:,}",f"{buy/len(filtered)*100:.1f}% of total")
    c.metric("Sell Transactions",f"{sell:,}",f"{sell/len(filtered)*100:.1f}% of total")
    d.metric("Transaction Value",f"₹{total_value/100000:.2f} L")

def show_charts():
    left,right=st.columns(2)
    with left:
        p=filtered["Transaction Type"].value_counts().rename_axis("Type").reset_index(name="Count")
        fig=px.pie(p,names="Type",values="Count",hole=.55,title="Buy vs Sell Transactions",
                   color="Type",color_discrete_map={"Buy":"#20a34a","Sell":"#ef4444"})
        fig.update_layout(template="plotly_white",height=360,margin=dict(l=15,r=15,t=55,b=15),legend_title_text="")
        st.plotly_chart(fig,use_container_width=True)
    with right:
        comp=filtered.groupby("Company",as_index=False)["Transaction Value"].sum().sort_values("Transaction Value")
        fig=px.bar(comp,x="Transaction Value",y="Company",orientation="h",title="Company-wise Transaction Value",
                   color_discrete_sequence=["#2864eb"])
        fig.update_layout(template="plotly_white",height=360,margin=dict(l=15,r=15,t=55,b=15),yaxis_title="")
        st.plotly_chart(fig,use_container_width=True)

def show_anomalies():
    if len(filtered)<10:
        st.info("At least 10 records are required for anomaly detection.")
        return
    a,b=st.columns(2)
    a.metric("Flagged Transactions",len(flagged))
    b.metric("Flagging Percentage",f"{len(flagged)/len(analyzed)*100:.1f}%")
    st.markdown("**Transactions requiring attention**")
    st.dataframe(flagged[["Company","Symbol","Insider","Transaction Type","Quantity","Transaction Value","Review Reason","Review Status"]],
                 use_container_width=True,hide_index=True)
    st.info("Flags indicate statistical outliers within the uploaded dataset. They do not establish illegal activity.")

# Main page content
if page=="Dashboard":
    st.title("Dashboard Overview")
    st.caption("Summary of insider trading activity in NSE & BSE")
    show_kpis()
    st.caption(f"Data source: {data_source}")
    st.markdown('<div class="section-title">📊 Transaction Analytics</div>',unsafe_allow_html=True)
    show_charts()
    st.markdown('<div class="section-title">🚨 Intelligent Anomaly Detection</div>',unsafe_allow_html=True)
    show_anomalies()

elif page=="Market Overview":
    st.title("📈 Market Overview")
    st.caption("High-level summary of the selected transaction records")
    show_kpis()
    show_charts()
    st.markdown("#### Transaction activity by exchange")
    exchange_summary=filtered.groupby(["Exchange","Transaction Type"]).size().reset_index(name="Transactions")
    fig=px.bar(exchange_summary,x="Exchange",y="Transactions",color="Transaction Type",barmode="group",
               color_discrete_map={"Buy":"#20a34a","Sell":"#ef4444"})
    fig.update_layout(template="plotly_white")
    st.plotly_chart(fig,use_container_width=True)

elif page=="Transaction Analytics":
    st.title("📊 Transaction Analytics")
    st.caption("Explore transaction patterns over time and by company")
    show_charts()
    trend=filtered.copy()
    trend["Month"]=trend["Transaction Date"].dt.to_period("M").astype(str)
    monthly=trend.groupby(["Month","Transaction Type"]).size().reset_index(name="Transactions")
    fig=px.line(monthly,x="Month",y="Transactions",color="Transaction Type",markers=True,
                color_discrete_map={"Buy":"#20a34a","Sell":"#ef4444"},title="Monthly Insider Activity")
    fig.update_layout(template="plotly_white",height=400)
    st.plotly_chart(fig,use_container_width=True)

elif page=="Insider Tracking":
    st.title("👤 Insider Tracking")
    st.caption("Review insiders appearing in the selected transaction data")
    insider_summary=filtered.groupby(["Insider","Designation","Company"],as_index=False).agg(
        Transactions=("Insider","size"),Total_Quantity=("Quantity","sum"),Total_Value=("Transaction Value","sum"))
    insider_summary=insider_summary.sort_values("Total_Value",ascending=False)
    st.dataframe(insider_summary,use_container_width=True,hide_index=True)
    st.caption("The demonstration dataset uses fictional insider labels.")

elif page=="Anomaly Detection":
    st.title("🚨 Anomaly Detection")
    st.caption("Statistical screening of unusual transaction records")
    show_anomalies()

elif page=="Transactions":
    st.title("📋 All Transactions")
    st.caption(f"{len(filtered)} records match the current filters")
    st.dataframe(filtered,use_container_width=True,hide_index=True)
    csv=filtered.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download Transaction Report",csv,"insiderwatch_report.csv","text/csv")

elif page=="Upload Data":
    st.title("⬆️ Upload Transaction Data")
    st.write("Upload a CSV using the uploader in the sidebar. The file must contain these columns:")
    st.code(", ".join(required))
    st.info(f"Current data source: {data_source}")
    st.write(f"Records currently loaded: **{len(df)}**")
    st.write("After uploading, choose Dashboard or Transactions from the sidebar to explore the data.")

elif page=="About":
    st.title("ℹ️ About InsiderWatch")
    st.write("InsiderWatch is an academic demonstration dashboard for exploring insider transaction disclosures.")
    st.markdown("""
    **Current capabilities**
    - Transaction summaries for buy and sell activity
    - Company and exchange filters
    - Charts for transaction distribution and value
    - Insider-level summaries
    - Isolation Forest anomaly screening
    - CSV upload and report download
    """)
    st.warning("The built-in records are synthetic demonstration data, not actual NSE/BSE disclosures. Anomaly flags are not evidence of illegal activity.")

st.markdown("---")
st.caption("InsiderWatch | Academic demonstration project | Synthetic records are not actual NSE/BSE disclosures.")