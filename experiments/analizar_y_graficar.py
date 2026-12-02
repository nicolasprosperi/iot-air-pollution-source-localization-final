"""Estadísticas descriptivas, pruebas de sensibilidad y gráficos del experimento OOD."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
summary=json.loads((HERE/'informe_prueba.json').read_text())
original=pd.read_csv(HERE/'dataset_reconstruido.csv')
train=original[original.split!='test']
cols=[f'pm25_S{i:02d}_mean' for i in range(1,49)]
background=8+.03*np.maximum(0,train.humidity_pct.to_numpy()-50)
peak_train=(train[cols].to_numpy()-background[:,None]).max(axis=1)
p99=float(np.quantile(peak_train,.99))
summary['sensitivity']={'original_training_p99_max_signal_ugm3':p99}
for case in ['gauss_urbana_D','gauss_urbana_CDE']:
    r=pd.read_csv(HERE/f'predicciones_{case}.csv')
    masks={
      'all':np.full(len(r),True),
      'signal_in_training_99pct':r.source_signal_peak_ugm3<=p99,
      'signal_5_to_train99':(r.source_signal_peak_ugm3>=5)&(r.source_signal_peak_ugm3<=p99),
      'signal_in_training_99pct_and_3_informative_sensors':(r.source_signal_peak_ugm3<=p99)&(r.sensor_count_signal_gt_1_5_ugm3>=3)
    }
    d={}
    for key,m in masks.items():
        subset=r[m]
        d[key]={'n':len(subset),'et_original_m':float(subset.error_et_baseline_m.mean()),
                'et_ood_m':float(subset.error_et_m.mean()),'ls_ood_m':float(subset.error_ls_m.mean()),
                'et_better_pct':float((subset.error_et_m<subset.error_ls_m).mean()*100)}
    summary['sensitivity'][case]=d

# Specific CI by atmospheric class for the paired difference.
r=pd.read_csv(HERE/'predicciones_gauss_urbana_CDE.csv')
rng=np.random.default_rng(20261115)
for cl,g in r.groupby('stability_class'):
    delta=(g.error_et_m-g.error_ls_m).to_numpy()
    boots=np.array([rng.choice(delta,size=len(delta),replace=True).mean() for _ in range(3000)])
    summary['gauss_urbana_CDE']['by_class'][cl]['paired_ET_minus_LS_IC95_m']=[float(np.quantile(boots,.025)),float(np.quantile(boots,.975))]
(HERE/'informe_prueba.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))

# Chart 1: mean error grouped by original control / Gaussian D / Gaussian mixture.
cases=['Control: fórmula original','Gaussiana: clase D','Gaussiana: C / D / E']
et=[summary['control_original']['ET']['mean_distance_m'],summary['gauss_urbana_D']['ET']['mean_distance_m'],summary['gauss_urbana_CDE']['ET']['mean_distance_m']]
ls=[summary['control_original']['LS']['mean_distance_m'],summary['gauss_urbana_D']['LS']['mean_distance_m'],summary['gauss_urbana_CDE']['LS']['mean_distance_m']]
fig,ax=plt.subplots(figsize=(9,5))
x=np.arange(len(cases)); width=.36
b1=ax.bar(x-width/2,et,width,label='Extra Trees')
b2=ax.bar(x+width/2,ls,width,label='Mínimos cuadrados')
ax.bar_label(b1,fmt='%.0f m',padding=3);ax.bar_label(b2,fmt='%.0f m',padding=3)
ax.set_xticks(x,cases);ax.set_ylabel('Error espacial medio (m)')
ax.set_title('Cambio de la función generadora: degradación de ambos métodos')
ax.set_ylim(0,max(et+ls)*1.16);ax.grid(axis='y',alpha=.2);ax.legend()
fig.tight_layout();fig.savefig(HERE/'grafico_degradacion.png',dpi=165);plt.close(fig)

# Chart 2: average error by PG classes C/D/E.
cl_labels=['C','D','E']
et2=[summary['gauss_urbana_CDE']['by_class'][x]['error_et_mean_m'] for x in cl_labels]
ls2=[summary['gauss_urbana_CDE']['by_class'][x]['error_ls_mean_m'] for x in cl_labels]
fig,ax=plt.subplots(figsize=(8,5))
x=np.arange(3)
b1=ax.bar(x-width/2,et2,width,label='Extra Trees')
b2=ax.bar(x+width/2,ls2,width,label='Mínimos cuadrados')
ax.bar_label(b1,fmt='%.0f m',padding=3);ax.bar_label(b2,fmt='%.0f m',padding=3)
ax.set_xticks(x,cl_labels);ax.set_xlabel('Clase de estabilidad atmosférica simulada')
ax.set_ylabel('Error espacial medio (m)');ax.set_title('Resultados según la clase de estabilidad')
ax.set_ylim(0,max(et2+ls2)*1.16);ax.grid(axis='y',alpha=.2);ax.legend()
fig.tight_layout();fig.savefig(HERE/'grafico_por_estabilidad.png',dpi=165);plt.close(fig)

# Empirical comparison of signal histograms between control and test stress.
original_test=original[original.split=='test']
b=8+.03*np.maximum(0,original_test.humidity_pct.to_numpy()-50)
original_max=(original_test[cols].to_numpy()-b[:,None]).max(axis=1)
gauss=pd.read_csv(HERE/'predicciones_gauss_urbana_D.csv')
fig,ax=plt.subplots(figsize=(8,5))
ax.hist(original_max,bins=np.linspace(0,140,40),alpha=.55,label='Original (control)',density=True)
ax.hist(gauss.source_signal_peak_ugm3.to_numpy(),bins=np.linspace(0,140,40),alpha=.55,
        label='Gaussiana clase D (valores >140 fuera del rango mostrado)',density=True)
ax.set_xlabel('Mayor aporte de la fuente registrado en un sensor (µg/m³)')
ax.set_ylabel('Densidad (rango visible)')
ax.set_title('Distribución de intensidad observada: comparación de señales')
ax.legend();fig.tight_layout();fig.savefig(HERE/'grafico_señal.png',dpi=165);plt.close(fig)
print('DONE; sensitivity',json.dumps(summary['sensitivity'],ensure_ascii=False))
