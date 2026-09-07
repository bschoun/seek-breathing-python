import numpy as np
from sklearn.linear_model import LinearRegression

# From 9V temp data
orig_data = [{'speed_ms': 1.2, 'total_energy': np.float64(35.77709325681133), 'mean_frequency': np.float64(11.12619612064777), 'spectral_width': np.float64(22.502185557885216), 'spectral_slope': np.float64(-1.3060491113478145)}, # 9V data
             {'speed_ms': 1.9, 'total_energy': np.float64(27.779824708101632), 'mean_frequency': np.float64(12.84300632910191), 'spectral_width': np.float64(24.94009237421591), 'spectral_slope': np.float64(-1.248940987168769)}, 
             {'speed_ms': 2.25, 'total_energy': np.float64(19.771664340818415), 'mean_frequency': np.float64(15.248567219883215), 'spectral_width': np.float64(27.98194805869731), 'spectral_slope': np.float64(-1.1915332476398106)}, 
             {'speed_ms': 2.5, 'total_energy': np.float64(15.369047889045524), 'mean_frequency': np.float64(17.643083845655195), 'spectral_width': np.float64(30.47848796669964), 'spectral_slope': np.float64(-1.1410967934729388)}, 
             {'speed_ms': 2.7, 'total_energy': np.float64(14.570379008839756), 'mean_frequency': np.float64(19.748142916901546), 'spectral_width': np.float64(32.04842568492693), 'spectral_slope': np.float64(-1.129916870296166)}, 
             {'speed_ms': 3.05, 'total_energy': np.float64(12.563572044040376), 'mean_frequency': np.float64(20.568792502272284), 'spectral_width': np.float64(33.0054694720339), 'spectral_slope': np.float64(-1.108566966135111)}, 
             {'speed_ms': 3.3, 'total_energy': np.float64(11.358210590182706), 'mean_frequency': np.float64(20.481956985357385), 'spectral_width': np.float64(33.38663106204345), 'spectral_slope': np.float64(-1.0986784543379229)}, 
             {'speed_ms': 3.5, 'total_energy': np.float64(10.536548251624364), 'mean_frequency': np.float64(20.947919143533106), 'spectral_width': np.float64(33.764678365693), 'spectral_slope': np.float64(-1.0856350111233444)}, 
             {'speed_ms': 3.8, 'total_energy': np.float64(9.343377700903105), 'mean_frequency': np.float64(23.077327400189564), 'spectral_width': np.float64(35.378427885962225), 'spectral_slope': np.float64(-1.0602721697917927)},
             {'speed_ms': 1.2, 'total_energy': np.float64(35.75707375487511), 'mean_frequency': np.float64(12.077500020994274), 'spectral_width': np.float64(23.528535860237515), 'spectral_slope': np.float64(-1.298955265864819)}, # 10V data
             {'speed_ms': 1.9, 'total_energy': np.float64(37.37104977137307), 'mean_frequency': np.float64(11.514630998635413), 'spectral_width': np.float64(23.063491604133397), 'spectral_slope': np.float64(-1.3056598084548472)}, 
             {'speed_ms': 2.25, 'total_energy': np.float64(24.284952104745216), 'mean_frequency': np.float64(13.897496349815256), 'spectral_width': np.float64(26.318124175587407), 'spectral_slope': np.float64(-1.2354092348030432)}, 
             {'speed_ms': 2.7, 'total_energy': np.float64(15.310047224944872), 'mean_frequency': np.float64(18.605584807315356), 'spectral_width': np.float64(31.30387660997783), 'spectral_slope': np.float64(-1.1397735788097447)}, 
             {'speed_ms': 3.05, 'total_energy': np.float64(13.626184731774336), 'mean_frequency': np.float64(17.868816436139472), 'spectral_width': np.float64(31.024138766482054), 'spectral_slope': np.float64(-1.1419931218558552)}, 
             {'speed_ms': 3.3, 'total_energy': np.float64(12.421027703189747), 'mean_frequency': np.float64(18.98532838558748), 'spectral_width': np.float64(31.702648834665165), 'spectral_slope': np.float64(-1.1285059553733054)}, 
             {'speed_ms': 3.5, 'total_energy': np.float64(11.578554386969344), 'mean_frequency': np.float64(18.341180671655042), 'spectral_width': np.float64(31.692650302615867), 'spectral_slope': np.float64(-1.1332747179131346)}, 
             {'speed_ms': 3.8, 'total_energy': np.float64(10.26565454738554), 'mean_frequency': np.float64(19.37884678026892), 'spectral_width': np.float64(32.729641559629464), 'spectral_slope': np.float64(-1.1202649135401284)}, 
             {'speed_ms': 4.0, 'total_energy': np.float64(8.690903336999597), 'mean_frequency': np.float64(21.827876261775778), 'spectral_width': np.float64(34.679390614366476), 'spectral_slope': np.float64(-1.0786086540322501)}]

speed_ms = []
inputs = []

for d in orig_data:
    #speed_vs_energy['speed_ms'].append(d['speed_ms'])
    #speed_vs_energy['total_energy'].append([d['total_energy']])
    speed_ms.append(d['speed_ms'])
    #inputs.append([d['total_energy'], d['mean_frequency'], d['spectral_width'], d['spectral_slope']])
    inputs.append([d['total_energy'], d['mean_frequency']])

# 2. Initialize and fit the model
model = LinearRegression()
#model.fit(speed_vs_energy['total_energy'], speed_vs_energy['speed_ms'])
model.fit(np.array(inputs), np.array(speed_ms))

# 3. Extract parameters and predict
print(f"Intercept: {model.intercept_}")
print(f"Coefficients: {model.coef_}")

test = [[20, 16]]
predictions = model.predict(test)
print(f"Prediction for X={test}: {predictions[0]}")
