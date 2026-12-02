"""Análisis pareado por bootstrap y cortes para las predicciones del benchmark."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
r=pd.read_csv(HERE/'comparacion_por_escenario.csv')
r['improvement_m']=r.extra_trees_distance_m - r.distance_m
rng=np.random.default_rng(20261111)
N=len(r)
B=10000
indices=rng.integers(0,N,size=(B,N))
lsmean=r.distance_m.to_numpy()[indices].mean(axis=1)
etmean=r.extra_trees_distance_m.to_numpy()[indices].mean(axis=1)
diffmean=(r.improvement_m.to_numpy()[indices]).mean(axis=1)
ci=lambda x: [float(np.quantile(x,.025)),float(np.quantile(x,.975))]
summary=json.loads((HERE/'resumen_resultados.json').read_text())
summary.update({
 'bootstrap':{'repetitions':B,'seed':20261111,
              'least_squares_mean_ci95_m':ci(lsmean),
              'extra_trees_mean_ci95_m':ci(etmean),
              'mean_paired_difference_extra_trees_minus_ls_m':float(r.improvement_m.mean()),
              'paired_difference_ci95_m':ci(diffmean)},
 'least_squares_better_pct':float((r.distance_m<r.extra_trees_distance_m).mean()*100),
 'ls_more_than_500m_count':int((r.distance_m>500).sum()),
 'et_more_than_500m_count':int((r.extra_trees_distance_m>500).sum()),
 'ls_more_than_1000m_count':int((r.distance_m>1000).sum()),
 'et_more_than_1000m_count':int((r.extra_trees_distance_m>1000).sum())
})

r['wind_bin']=pd.cut(r.wind_speed_m_s, [0.5,2,4,6,8], include_lowest=True,labels=['0,5–2','2–4','4–6','6–8'])
r['intensity_bin']=pd.cut(r.true_intensity,[60,100,140,180,220],include_lowest=True,labels=['60–100','100–140','140–180','180–220'])
groups={}
for var in ['wind_bin','intensity_bin']:
    g=r.groupby(var,observed=True).agg(n=('distance_m','count'),
                                    ls_mean_m=('distance_m','mean'),
                                    et_mean_m=('extra_trees_distance_m','mean'),
                                    ls_p90_m=('distance_m',lambda x:np.quantile(x,.9)),
                                    et_p90_m=('extra_trees_distance_m',lambda x:np.quantile(x,.9)))
    g.to_csv(HERE/f'resultados_por_{var}.csv')
    groups[var]=g.round(1).to_dict(orient='index')
summary['groups']=groups
(HERE/'resumen_resultados.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))

# Two clean chart panels, each standalone figure.
for cat,name,xlab in [('wind_bin','error_por_viento','Velocidad del viento (m/s)'),
                      ('intensity_bin','error_por_intensidad','Intensidad relativa (unidades internas)')]:
    data=pd.read_csv(HERE/f'resultados_por_{cat}.csv')
    xs=np.arange(len(data));w=.36
    fig,ax=plt.subplots(figsize=(9.5,5.2))
    ax.bar(xs-w/2,data['et_mean_m'],width=w,label='Extra Trees')
    ax.bar(xs+w/2,data['ls_mean_m'],width=w,label='Mínimos cuadrados')
    ax.set_xticks(xs,data.iloc[:,0]);ax.set_xlabel(xlab)
    ax.set_ylabel('Error espacial medio (metros)')
    ax.set_title('Error de localización según '+('el viento' if cat=='wind_bin' else 'la intensidad'))
    ax.legend(loc='upper left', bbox_to_anchor=(0.02,.98));ax.grid(axis='y',alpha=.23)
    for x,y in zip(xs-w/2,data['et_mean_m']):ax.annotate(f'{y:.0f}',(x,y),ha='center',xytext=(0,3),textcoords='offset points',fontsize=9)
    for x,y in zip(xs+w/2,data['ls_mean_m']):ax.annotate(f'{y:.0f}',(x,y),ha='center',xytext=(0,3),textcoords='offset points',fontsize=9)
    fig.tight_layout();fig.savefig(HERE/f'{name}.png',dpi=170);plt.close(fig)

# Spatial heatmap: equal bins of x/y true position within domain of simulation.
xedges=np.linspace(1200,6800,9)
yedges=np.linspace(900,5100,7)
for metric,title,filename in [('distance_m','Mínimos cuadrados','mapa_error_minimos_cuadrados'),
                             ('extra_trees_distance_m','Extra Trees','mapa_error_extra_trees')]:
    vals=np.full((len(yedges)-1,len(xedges)-1),np.nan)
    counts=np.zeros_like(vals,dtype=int)
    for iy in range(len(yedges)-1):
        for ix in range(len(xedges)-1):
            fil=(r.true_x_m>=xedges[ix])&(r.true_x_m<(xedges[ix+1] if ix<len(xedges)-2 else xedges[ix+1]+1))&(r.true_y_m>=yedges[iy])&(r.true_y_m<(yedges[iy+1] if iy<len(yedges)-2 else yedges[iy+1]+1))
            if fil.any():vals[iy,ix]=r.loc[fil,metric].mean();counts[iy,ix]=fil.sum()
    fig,ax=plt.subplots(figsize=(10,6))
    im=ax.imshow(vals,origin='lower',extent=[xedges[0],xedges[-1],yedges[0],yedges[-1]],aspect='auto',cmap='viridis')
    ax.set_xlabel('X real de la fuente (m)');ax.set_ylabel('Y real de la fuente (m)')
    ax.set_title(f'Error espacial medio por ubicación del foco — {title}')
    for iy in range(vals.shape[0]):
        for ix in range(vals.shape[1]):
            if counts[iy,ix]>0:
                ax.text((xedges[ix]+xedges[ix+1])/2,(yedges[iy]+yedges[iy+1])/2,
                        f'{vals[iy,ix]:.0f}',ha='center',va='center',fontsize=8,color='white')
    fig.colorbar(im,ax=ax,label='Error medio (m)');fig.tight_layout()
    fig.savefig(HERE/f'{filename}.png',dpi=170);plt.close(fig)

print(json.dumps({k:summary[k] for k in ['bootstrap','least_squares_better_pct','ls_more_than_500m_count','et_more_than_500m_count','groups']},ensure_ascii=False,indent=2))
print('top LS failures')
print(r.nlargest(5,'distance_m')[['scenario_id','distance_m','extra_trees_distance_m','true_x_m','true_y_m','wind_speed_m_s','true_intensity']].to_string(index=False))
