from pathlib import Path
import pandas as pd
from scipy.stats import spearmanr
p=Path(__file__).resolve().parent
flights=pd.read_csv(p/'air_arrivals_2019.csv')
assert len(flights)==72 and not flights.duplicated(['Reporting airport','Month']).any()
assert flights['Arrival/departure'].eq('Arrivals').all()
cols=['Total Number of passengers','International Number of passengers']
flights[cols]=flights[cols].apply(pd.to_numeric,errors='coerce')
assert flights[cols].notna().all().all()
flights['region']=flights['Reporting airport'].map(lambda name:'Uusimaa' if name=='Helsinki-Vantaa' else 'Lapland')
flights['month']=flights['Month'].str[-2:].astype(int)
pairs=flights.groupby(['region','month'],as_index=False)[cols].sum()
study=pd.read_csv(p.parent/'prepared/tourism_monthly.csv')
base=study[study.year.lt(2019)].groupby(['region','month'])['demand_index'].mean().rename('calendar')
pairs=pairs.merge(study[study.year.eq(2019)][['region','month','demand']],validate='1:1').merge(base,on=['region','month'],validate='1:1')
rows=[]
for region,d in pairs.groupby('region'):
 for k in ['calendar',*cols]:
  peaks=set(d.nlargest(3,'demand').month)
  lows=set(d.nsmallest(3,'demand').month)
  rows.append([region,k,int(d.loc[d[k].idxmax(),'month']),len(peaks&set(d.nlargest(3,k).month)),len(lows&set(d.nsmallest(3,k).month)),spearmanr(d[k],d.demand).statistic])
out=pd.DataFrame(rows,columns=['region','series','peak_month','top3_matches','bottom3_matches','spearman'])
out.to_csv(p/'air_comparison.csv',index=False)
pairs.to_csv(p/'air_joined.csv',index=False)
print(out.to_string(index=False))
