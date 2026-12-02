#!/usr/bin/env python3
"""Analiza predicciones ya fijadas. No ajusta ningún modelo."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
frames=[]
for label in ['original','gaussianas','robusto']:
    df=pd.read_csv(HERE/f'prediccion_{label}_confirmacion.csv')
    if label=='original': all=df
    else: all=all.merge(df[['scenario_id','regimen',f'error_{label}_m',f'pred_{label}_x_m',f'pred_{label}_y_m']],on=['scenario_id','regimen'],validate='one_to_one')
assert len(all)==10500
assert all.groupby('regimen').size().eq(1500).all()
all.to_csv(HERE/'predicciones_confirmacion_10500.csv',index=False)
models=['original','gaussianas','robusto']
orders=['original_interno','gauss_urbana_CDE_entrenada','gauss_rural_D_parametros_nuevos','viento_variable_25grados_entrenado','viento_variable_40grados_no_visto','sesgos_sensores_fijos_2_7','sesgos_sensores_fijos_3_10_no_visto']
titles=['Original','Gaussiana urbana C/D/E','Gaussiana rural D (no vista)','Viento variable ±25°','Viento variable ±40°','Sesgo de sensores (2 µg/m³, 7%)','Sesgo de sensores (3 µg/m³, 10%)']
rng=np.random.default_rng(20261124)
rows=[];result={}
for key,name in zip(orders,titles):
    group=all[all.regimen==key]
    assert len(group)==1500
    vals={i:group[f'error_{i}_m'].to_numpy(dtype=float) for i in models}
    rec={'Condicion':name,'Escenarios':1500}
    for label in models:
        xs=vals[label]
        rec[f'{label}_media_m']=float(xs.mean())
        rec[f'{label}_mediana_m']=float(np.median(xs))
        rec[f'{label}_p90_m']=float(np.quantile(xs,.9))
        rec[f'{label}_500m_pct']=float(100*np.mean(xs<=500))
    for a,b in [('original','robusto'),('gaussianas','robusto')]:
        diff=vals[a]-vals[b]
        boot=np.array([diff[rng.integers(0,len(diff),len(diff))].mean() for _ in range(5000)])
        rec[f'mejora_{b}_vs_{a}_m']=float(diff.mean())
        rec[f'ci95_mejora_{b}_vs_{a}_inf']=float(np.quantile(boot,.025))
        rec[f'ci95_mejora_{b}_vs_{a}_sup']=float(np.quantile(boot,.975))
    rows.append(rec)
    result[key]=rec
summary=pd.DataFrame(rows)
summary.to_csv(HERE/'resumen_confirmacion.csv',index=False)
(HERE/'informe_confirmacion.json').write_text(json.dumps({
    'status':'Finalizado / nuevo conjunto independiente de escenarios',
    'training_models':'Original 8500 registros; Gaussianas 34000: original+3 urbanas; Robusto 34000: original, una urbana aleatoria, viento variable, sesgos aleatorios por escenario',
    'test_unique_scenarios':1500,'test_conditions':7,
    'test_all_predictions':10500,'note':'10500 evaluaciones son 1500 escenarios subyacentes repetidos bajo 7 condiciones; los IC son pareados por escenario y condicion',
    'unit':'Error en metros, dos coordenadas locales',
    'warnings':['Prueba sintética: NO mide precisión con sensores reales',
        'Modelos reconstruidos a partir de anexo, no artefactos originales de la tesis',
        'Gaussiana rural D es una variante de parametros de pluma, no una nueva familia fisica',
        'Un único patron de sesgos por test; no implica desempeño poblacional de redes',
        'El modelo robusto fue elegido por resultados de una evaluación previa, por eso la confirmación usa 1500 escenarios nuevos'],
    'results':result},ensure_ascii=False,indent=2))

# Gráfico: solo promedios sin intervalos, cifras exactas en CSV
fig,ax=plt.subplots(figsize=(12.4,6.4))
y=np.arange(len(titles))
w=.25
for j,label in enumerate(models):
    arr=np.array([result[k][f'{label}_media_m'] for k in orders])
    ax.barh(y+(j-1)*w,arr,height=w,label={'original':'Extra Trees original','gaussianas':'Extra Trees gaussianas','robusto':'Extra Trees robusto'}[label])
ax.set_yticks(y,labels=titles)
ax.invert_yaxis()
ax.set_xlabel('Error medio de localización (metros) — menor es mejor')
ax.set_title('Generalización sintética: tres entrenamientos, 1.500 escenarios nuevos')
ax.legend(ncol=3,loc='lower right')
ax.grid(axis='x',alpha=.2)
fig.tight_layout()
fig.savefig(HERE/'grafico_tres_modelos.png',dpi=170)
plt.close(fig)

fig,ax=plt.subplots(figsize=(11.8,6))
for label in models:
    values=[result[k][f'{label}_500m_pct'] for k in orders]
    ax.plot(range(len(orders)),values,marker='o',label={'original':'Original','gaussianas':'Gaussianas','robusto':'Robusto'}[label])
ax.set_xticks(range(len(orders)),labels=titles,rotation=32,ha='right')
ax.set_ylim(0,100)
ax.set_ylabel('Escenarios con error ≤500 m (%)')
ax.set_title('Porcentaje de localización dentro de 500 m')
ax.grid(axis='y',alpha=.2)
ax.legend()
fig.tight_layout()
fig.savefig(HERE/'grafico_tasa_500m.png',dpi=170)
plt.close(fig)
print(summary[['Condicion','original_media_m','gaussianas_media_m','robusto_media_m','mejora_robusto_vs_original_m','ci95_mejora_robusto_vs_original_inf','ci95_mejora_robusto_vs_original_sup']].to_string(index=False,float_format=lambda v:f'{v:,.1f}'))
