import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from model import generate,solve,check
st.set_page_config(page_title='Network Office | China',layout='wide')
st.markdown('''<style>
.stApp{background:#F2F2F0;color:#292929}
[data-testid="stSidebar"]{background:#292929;color:#FFFFFF}
[data-testid="stSidebar"] h2,[data-testid="stSidebar"] label,[data-testid="stSidebar"] [data-testid="stCaptionContainer"]{color:#FFFFFF!important}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p{color:#FFFFFF}
[data-testid="stHeader"]{background:#F2F2F0}
h1,h2,h3{font-family:Arial,Helvetica,sans-serif!important;color:#292929!important;letter-spacing:-.035em}
[data-testid="stMetric"]{background:#FFFFFF;border-top:4px solid #FFC72C;padding:16px 12px;border-radius:0}
.stButton button[kind="primary"]{background:#FFC72C;color:#292929;border:1px solid #FFC72C;border-radius:4px;font-weight:700}
.stButton button[kind="primary"]:hover{background:#E8B323;color:#292929}
.stTabs [role="tablist"]{border-bottom:1px solid #D0D0CE}
.stTabs [aria-selected="true"]{color:#292929;font-weight:700}
[data-testid="stAlert"]{border-radius:4px}
</style>''',unsafe_allow_html=True)
st.caption('McDONALD’S CHINA  /  SUPPLY CHAIN INTELLIGENCE  /  STUDY 01')
st.title('Distribution network planner')
st.write('McDonald’s China · Academic decision-support prototype · Annual planning horizon')
with st.sidebar:
 st.header('Scenario controls')
 stores=st.slider('Restaurants',4000,10000,10000,500); transport=st.slider('Transport cost (% of base)',50,200,100,10,format='%d%%')/100; cap=st.slider('DC capacity (% of base)',50,150,100,10,format='%d%%')/100
 names=generate()['i'].city.tolist(); opened=st.multiselect('Force open',names); closed=st.multiselect('Force closed',[n for n in names if n not in opened]); run=st.button('Run network optimization',type='primary')
 st.caption('Seed 42 · USD/year · synthetic operating inputs')
@st.cache_data(show_spinner=False)
def compute(stores,transport,cap,opened,closed):
 m=generate(stores,transport,cap); o={names.index(n):1 for n in opened}|{names.index(n):0 for n in closed}; return m,solve(m,o),solve(m,o,True)
if run or 'result' not in st.session_state:
 with st.spinner('Solving mixed-integer model…'): st.session_state.result=compute(stores,transport,cap,tuple(opened),tuple(closed)); st.session_state.scenario=(stores,transport,cap,tuple(opened),tuple(closed))
m,r,b=st.session_state.result
if st.session_state.scenario!=(stores,transport,cap,tuple(opened),tuple(closed)): st.warning('Controls changed. Run optimization to update results.')
view,data,method,validation,research=st.tabs(['Network & economics','Input ledger','Model specification','Verification & sensitivity','Research & limitations'])
with view:
 if r is None: st.error('No feasible solution found. Increase capacity or relax facility closures. No results are fabricated.')
 else:
  a,c,d,e=st.columns(4); a.metric('Annual logistics cost (USD/year)',f'${r["cost"]:,.0f}'); c.metric('Active centers',f"{round(r['z'].sum())} of {len(r['z'])} DCs"); d.metric('Restaurant equivalents >300 km',f'{r["long"]:,.0f}'); e.metric('Savings vs baseline',f'{100*(1-r["cost"]/b["cost"]):.0f}%' if b else 'Unavailable')
  st.caption('Displayed operating totals are rounded to whole units; solver and CSV exports retain full precision. Restaurant equivalents are estimates, not exact store counts.')
  st.caption(f'Solver: {r["status"]} | {r["seconds"]:.2f}s | relative gap {r["gap"]:.2%}')
  fig=go.Figure()
  for i,j in zip(*np.where(r['out']>1)):
   fig.add_trace(go.Scattergeo(lon=[m['i'].lon.iloc[i],m['d'].lon.iloc[j]],lat=[m['i'].lat.iloc[i],m['d'].lat.iloc[j]],mode='lines',line=dict(width=.7,color='#A3A3A3'),showlegend=False,hoverinfo='skip'))
  for frame,label,symbol,color in [(m['d'],'Demand','circle','#666666'),(m['i'][r['z']>.5],'Open DC','square','#FFC72C'),(m['f'],'Factory','triangle-up','#292929')]:
   fig.add_trace(go.Scattergeo(lon=frame.lon,lat=frame.lat,text=frame.city,mode='markers',name=label,marker=dict(size=8 if label!='Demand' else 4,symbol=symbol,color=color,line=dict(color='#292929',width=1 if label=='Open DC' else 0))))
  fig.update_geos(scope='asia',projection_type='mercator',lonaxis_range=[75,135],lataxis_range=[17,53],showland=True,landcolor='#FFFFFF',showcountries=True,countrycolor='#BDBDBD',bgcolor='#F2F2F0'); fig.update_layout(height=500,margin=dict(l=0,r=0,t=0,b=0),paper_bgcolor='#F2F2F0',font=dict(color='#292929',family='Arial')); st.plotly_chart(fig,use_container_width=True)
  st.subheader('Before / after ledger')
  if b:
   st.dataframe(pd.DataFrame({'Measure':['Total (USD/year)','Fixed (USD/year)','Inbound + handling (USD/year)','Outbound (USD/year)','Active DCs (count)','Restaurant equivalents >300 km (count)','Freight movement (case-km/year)'],'Nearest center':[b['cost'],*b['parts'],round(b['z'].sum()),b['long'],b['casekm']],'MILP':[r['cost'],*r['parts'],round(r['z'].sum()),r['long'],r['casekm']]}).style.format({'Nearest center':'{:,.0f}','MILP':'{:,.0f}'}),hide_index=True)
  else: st.warning('Nearest-center baseline infeasible.')
  ledger=m['i'][['city','capacity']].copy(); ledger['open']=r['z']>.5; ledger['annual cases']=r['out'].sum(axis=1); ledger['utilization']=100*ledger['annual cases']/ledger.capacity; ledger=ledger.rename(columns={'capacity':'Capacity (cases/year)','annual cases':'Throughput (cases/year)','utilization':'Utilization (%)','city':'City','open':'Open'}); st.dataframe(ledger.style.format({'Capacity (cases/year)':'{:,.0f}','Throughput (cases/year)':'{:,.0f}','Utilization (%)':'{:.0f}%'}),hide_index=True)
  for label,arr,rows,cols in [('Inbound',r['inbound'],m['f'].city,m['i'].city),('Outbound',r['out'],m['i'].city,m['d'].city)]:
   table=pd.DataFrame(arr,index=rows,columns=cols); st.download_button('Export '+label+' flows',table.to_csv(),label.lower()+'.csv')
with data:
 st.write('All operating values are synthetic. City coordinates are approximate illustrative city centers. Demand = 10,000 cases per restaurant annually; 100 million cases at 10,000 stores is a scale assumption informed by the paper’s 2026 forecast, not an observed per-store rate. Inbound $0.00012/case-km; outbound $0.00025/case-km; Haversine distances, not road mileage. Seed 42.')
 for key in ['f','i','d']:
  frame=m[key].copy(); frame=frame.rename(columns={'city':'City','lat':'Latitude (°)','lon':'Longitude (°)','capacity':'Capacity (cases/year)','setup':'Setup (USD/year)','operating':'Operating (USD/year)','handling':'Handling (USD/1,000 cases)','restaurants':'Restaurants (count)','demand':'Demand (cases/year)'}); rate='Handling (USD/1,000 cases)';
  if rate in frame: frame[rate]*=1000
  st.dataframe(frame.style.format({c:('{:.2f}' if c in ['Latitude (°)','Longitude (°)'] else '{:,.0f}') for c in frame.select_dtypes(include='number').columns}),hide_index=True); st.download_button('Export '+key,m[key].to_csv(index=False),key+'.csv')
 for key,label in [('a','Factory–DC distance (km)'),('b','DC–city distance (km)'),('ci','Inbound + handling (USD/case)'),('co','Outbound (USD/case)')]:
  st.download_button('Export '+label,pd.DataFrame(m[key]).to_csv(index=False),key+'.csv')
with method:
 st.latex(r'\min \sum_{fi}(\lambda_{fi}+\theta_i)x_{fi}+\sum_{id}\mu_{id}y_{id}+\sum_i(\alpha_i+\beta_i)z_i')
 st.write('x = inbound cases; y = outbound cases; z = binary DC activation. 1,320 variables; 105 structural constraints plus variable bounds.')
 for eq in [r'\sum_i x_{fi}\le C_f',r'\sum_f x_{fi}=\sum_d y_{id}',r'\sum_d y_{id}\le C_i z_i',r'\sum_i y_{id}=D_d',r'x,y\ge0,\quad z_i\in\{0,1\}']: st.latex(eq)
 st.write('Overrides fix z to zero or one. SciPy HiGHS MILP, 0.5% relative gap target, 30-second limit. Single year and aggregate product replace multi-year, SKU and temperature-zone decisions. Fixed annual setup and operating costs approximate facility economics; no inventory, carbon factors or road routing. Baseline assigns cities in fixed order to nearest available candidate with capacity overflow, then optimizes inbound flows; this is a classroom proxy, not the documented historical network.')
with validation:
 st.subheader('Independent hand check')
 st.write('2 factories × 3 DCs × 5 cities. Each city requires 10 units; factories have 30 units each. DC capacities 30, 60, 30; fixed costs 10, 100, 10. Inbound unit costs [[1,3,5],[5,3,1]], outbound costs all 1. Open DCs 1 and 3, route 30 and 20 units from their cheap factories. Lower bound: 50 inbound + 50 outbound + 20 fixed = 120 for any solution without DC2; any solution with DC2 costs at least 200. The feasible solution reaches 120.')
 v=check(); st.metric('Solver result (cost units)',f'{v["cost"]:,.0f}'); st.success('PASS — matches hand calculation' if abs(v['cost']-120)<1e-6 else 'FAIL')
 if st.button('Run growth sensitivity (4,000 / 7,000 / 10,000)'):
  rows=[]
  for n in [4000,7000,10000]:
   mm,rr,bb=compute(n,1.,1.,(),()); rows.append({'Restaurants':n,'MILP (USD/year)':rr['cost'] if rr else None,'Baseline (USD/year)':bb['cost'] if bb else None,'Open DCs':round(rr['z'].sum()) if rr else None})
  st.dataframe(pd.DataFrame(rows).style.format('{:,.0f}',na_rep='Unavailable'),hide_index=True)
with research:
 st.write('Tang et al. (2025), INFORMS Journal on Applied Analytics 55(1), 36–47. [Original paper](https://doi.org/10.1287/inte.2024.0179).')
 st.table(pd.DataFrame({'Published benchmark':['2020 calibration error','Annual savings (expected)','Annual freight reduction (expected)','CO₂ reduction (expected)','Planning scale','2026 volume forecast'],'Value':['<1%','$8.9 million','28.5 million ton-km','10.6%','10,000 restaurants by 2028','100 million cases']}))
 st.write('The paper used a calibrated historical baseline and multi-year facility planning. Our synthetic nearest-center comparison is not directly comparable to its dollar savings. Case-km is not ton-km or CO₂; no conversion is assumed. Split city demand makes the >300 km KPI a restaurant-equivalent estimate, not an exact store count. The published operational dataset is not available here; no claim of replication is made.')
