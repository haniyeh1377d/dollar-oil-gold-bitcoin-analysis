# ---- CONFIG: edit these paths to where your files are ----
DXY_CSV   = 'data/US Dollar Index Historical Data.csv'
GOLD_CSV  = 'data/monthly_csv.csv'
OIL_CSV   = 'data/crude-oil-price.csv'
BTC_CSV   = 'data/data.csv'          # 1-minute Bitcoin file (large)
BTC_DAILY = 'btc_daily.csv'          # cache created on first run
OUT = 'out'
import os, pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, seaborn as sns
os.makedirs(OUT,exist_ok=True)
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.decomposition import PCA
sns.set_theme(style='whitegrid'); plt.rcParams['figure.dpi']=110
log=[]
# ---- load & clean
dx=pd.read_csv(DXY_CSV)
dx['Date']=pd.to_datetime(dx['Date'],format='%b %d, %Y'); dx=dx.set_index('Date').sort_index()
log.append(f"DXY: {len(dx)} daily rows, no missing/duplicates; Date parsed from text; sorted ascending")
dxm=dx['Price'].resample('MS').mean()
g=pd.read_csv(GOLD_CSV); g['Date']=pd.to_datetime(g['Date']); gm=g.set_index('Date')['Price']
o=pd.read_csv(OIL_CSV); o['date']=pd.to_datetime(o['date']).dt.tz_localize(None); om=o.set_index('date')['price']
log.append(f"Oil: {len(o)} monthly rows ({om.index.min():%Y-%m}..{om.index.max():%Y-%m}); only missing = first row's change (no impact on price)")
log.append(f"Gold: {len(g)} monthly rows ({gm.index.min():%Y-%m}..{gm.index.max():%Y-%m}); no missing")
if not os.path.exists(BTC_DAILY):
    _m=pd.read_csv(BTC_CSV,usecols=['Date','Close'],parse_dates=['Date'])
    _m.set_index('Date').Close.resample('D').last().to_csv(BTC_DAILY)
btc=pd.read_csv(BTC_DAILY,parse_dates=['Date']).set_index('Date')['Close']
log.append(f"Bitcoin: 3.77M one-minute rows -> resampled to daily (last close of day); {btc.isna().sum()} empty days forward-filled; resampled to monthly mean")
btc=btc.ffill(); bm=btc.resample('MS').mean()
df=pd.concat({'Dollar Index':dxm,'Oil':om,'Gold':gm,'Bitcoin':bm},axis=1).dropna()
log.append(f"Common monthly window: {df.index.min():%Y-%m} to {df.index.max():%Y-%m} ({len(df)} months)")
cols=list(df.columns); colors=dict(zip(cols,['#2a6fdb','#444444','#d4a017','#f7931a']))
df.to_csv(OUT+'/merged_monthly.csv')
ret=df.pct_change().dropna()
# ---- UNSCALED
st=df.describe().T; st['skew']=df.skew(); st['CV %']=df.std()/df.mean()*100
st.round(2).to_csv(OUT+'/unscaled_stats.csv')
fig,ax=plt.subplots(4,1,figsize=(9,9),sharex=True)
for a,c in zip(ax,cols): a.plot(df.index,df[c],color=colors[c]); a.set_ylabel(c)
fig.suptitle('Unscaled: monthly prices (each on own axis)'); plt.tight_layout(); plt.savefig(OUT+'/u1_lines.png'); plt.close()
fig,ax=plt.subplots(1,1,figsize=(9,4))
for c in cols: ax.plot(df.index,df[c],label=c,color=colors[c])
ax.set_yscale('log'); ax.legend(); ax.set_title('Unscaled on one axis (log scale needed because magnitudes differ ~100x)')
plt.tight_layout(); plt.savefig(OUT+'/u2_oneaxis.png'); plt.close()
fig,ax=plt.subplots(2,4,figsize=(12,5))
for i,c in enumerate(cols):
    sns.histplot(df[c],ax=ax[0,i],color=colors[c],kde=True); sns.boxplot(y=df[c],ax=ax[1,i],color=colors[c])
plt.tight_layout(); plt.savefig(OUT+'/u3_dist.png'); plt.close()
cu=df.corr(); fig,ax=plt.subplots(figsize=(5.5,4.5)); sns.heatmap(cu,annot=True,fmt='.2f',cmap='RdBu_r',vmin=-1,vmax=1,ax=ax); ax.set_title('Unscaled: price-level correlation'); plt.tight_layout(); plt.savefig(OUT+'/u4_corr.png'); plt.close()
sns.pairplot(df,corner=True,plot_kws=dict(s=12,alpha=.6)).savefig(OUT+'/u5_pair.png'); plt.close('all')
cr=ret.corr(); fig,ax=plt.subplots(figsize=(5.5,4.5)); sns.heatmap(cr,annot=True,fmt='.2f',cmap='RdBu_r',vmin=-1,vmax=1,ax=ax); ax.set_title('Unscaled: monthly RETURN correlation'); plt.tight_layout(); plt.savefig(OUT+'/u6_retcorr.png'); plt.close()
roll=pd.DataFrame({f'Dollar vs {c}':ret['Dollar Index'].rolling(12).corr(ret[c]) for c in cols[1:]})
fig,ax=plt.subplots(figsize=(9,4)); roll.plot(ax=ax); ax.axhline(0,color='k',lw=.8); ax.set_title('Unscaled: 12-month rolling correlation of returns with Dollar Index'); plt.tight_layout(); plt.savefig(OUT+'/u7_roll.png'); plt.close()
vol=pd.DataFrame({'Monthly volatility %':ret.std()*100,'Mean monthly return %':ret.mean()*100}); vol.round(2).to_csv(OUT+'/risk.csv')
pcaU=PCA().fit(df); 
# ---- SCALED
mm=pd.DataFrame(MinMaxScaler().fit_transform(df),index=df.index,columns=cols)
zs=pd.DataFrame(StandardScaler().fit_transform(df),index=df.index,columns=cols)
fig,ax=plt.subplots(2,1,figsize=(9,7),sharex=True)
for c in cols: ax[0].plot(mm.index,mm[c],label=c,color=colors[c]); ax[1].plot(zs.index,zs[c],label=c,color=colors[c])
ax[0].set_title('Scaled: Min-Max (0-1)'); ax[1].set_title('Scaled: Z-score'); ax[0].legend(ncol=4)
plt.tight_layout(); plt.savefig(OUT+'/s1_lines.png'); plt.close()
fig,ax=plt.subplots(1,2,figsize=(10,4))
sns.boxplot(data=zs,ax=ax[0],palette=list(colors.values())); ax[0].set_title('Z-score boxplot')
sns.boxplot(data=mm,ax=ax[1],palette=list(colors.values())); ax[1].set_title('Min-Max boxplot')
plt.tight_layout(); plt.savefig(OUT+'/s2_box.png'); plt.close()
cs=zs.corr(); same=np.allclose(cs.values,cu.values)
fig,ax=plt.subplots(figsize=(5.5,4.5)); sns.heatmap(cs,annot=True,fmt='.2f',cmap='RdBu_r',vmin=-1,vmax=1,ax=ax); ax.set_title('Scaled: correlation'); plt.tight_layout(); plt.savefig(OUT+'/s3_corr.png'); plt.close()
pcaS=PCA().fit(zs); pcaM=PCA().fit(mm)
fig,ax=plt.subplots(1,2,figsize=(10,4))
ax[0].bar(range(1,5),pcaU.explained_variance_ratio_*100); ax[0].set_title('PCA unscaled'); ax[1].bar(range(1,5),pcaS.explained_variance_ratio_*100,color='C1'); ax[1].set_title('PCA scaled (z-score)')
for a in ax: a.set_xlabel('Component'); a.set_ylabel('% variance')
plt.tight_layout(); plt.savefig(OUT+'/s4_pca.png'); plt.close()
load=pd.DataFrame(pcaS.components_[:2].T,index=cols,columns=['PC1','PC2']).round(2); load.to_csv(OUT+'/pca_loadings.csv')
sc=pcaS.transform(zs); fig,ax=plt.subplots(figsize=(6,5)); s=ax.scatter(sc[:,0],sc[:,1],c=np.arange(len(df)),cmap='viridis'); plt.colorbar(s,label='time ->'); ax.set_xlabel('PC1'); ax.set_ylabel('PC2'); ax.set_title('Scaled PCA: months over time'); plt.tight_layout(); plt.savefig(OUT+'/s5_pcascatter.png'); plt.close()
# lag corr of returns
lags=pd.DataFrame({c:[ret['Dollar Index'].corr(ret[c].shift(-l)) for l in range(0,4)] for c in cols[1:]},index=range(0,4)).round(2)
# ---- extended: dollar vs bitcoin vs oil 2015-10..2022-09 daily dollar/btc
dd=pd.concat({'Dollar':dx['Price'],'Bitcoin':btc},axis=1).dropna(); dr=dd.pct_change().dropna()
print('daily n',len(dd),'ret corr',dr.corr().iloc[0,1].round(3))
ext=pd.concat({'Dollar Index':dxm,'Oil':om,'Bitcoin':bm},axis=1).dropna(); er=ext.pct_change().dropna()
print(ext.index.min(),ext.index.max(),len(ext)); print(er.corr().round(2))
fig,ax=plt.subplots(figsize=(9,4)); 
(ext/ext.iloc[0]*100).plot(ax=ax,logy=True,color=[colors[c] for c in ext.columns]); ax.set_title('Extended window to 2023 (no gold): indexed to 100, log scale'); plt.tight_layout(); plt.savefig(OUT+'/x1_ext.png'); plt.close()
print('\n'.join(log)); print(st.round(2)); print(cu.round(2)); print(cr.round(2)); print(vol.round(2)); print(pcaU.explained_variance_ratio_.round(3), pcaS.explained_variance_ratio_.round(3), pcaM.explained_variance_ratio_.round(3)); print(load); print(lags); print('corr identical scaled/unscaled',same)
print(df.index.min(),df.index.max())
open(OUT+'/log.txt','w').write('\n'.join(log))
