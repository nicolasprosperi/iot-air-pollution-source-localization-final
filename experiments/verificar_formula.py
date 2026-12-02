"""Prueba de equivalencia entre la implementación del anexo y la nueva versión vectorizada."""
import sys,random
from pathlib import Path
from math import isclose
import numpy as np
DIR=Path(__file__).resolve().parent
sys.path.insert(0,str(DIR/'from_appendix'))
from simulation import generate_sensors, load_area, new_scenario, calculate_pm25
from benchmark_inversion import profile
class NoNoise:
    def gauss(self,mean,std):return 0.0
area=load_area(DIR/'from_appendix'/'area.json')
sensors=generate_sensors(area)
rng=random.Random(123)
for i in range(100):
    s=new_scenario(area,rng)
    expect=np.array([calculate_pm25(sensor,s,NoNoise()) for sensor in sensors])
    formula=8.0+max(0,s.humidity_pct-50)*.03+profile(np.array([s.source_x_m,s.source_y_m,s.source_intensity]),s.wind_speed_m_s,s.wind_direction_deg)
    assert np.max(np.abs(expect-formula))<0.00501,(i,np.max(np.abs(expect-formula)))
print('OK: 100 escenarios x 48 sensores, diferencia maxima menor que 0,0051 ug/m3 por redondeo de 2 decimales')
