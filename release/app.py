from pathlib import Path
import pandas as pd
import streamlit as st
from inference import predict, schema, report
st.set_page_config(page_title='Saudi Used-Car Price Regression',page_icon='🚗')
st.title('Saudi Used-Car Price Regression')
st.warning('Historical 2021 advertised-price model. Not a current-market valuation or a verified sale price.')
st.caption('Start with aggregate-derived example inputs or edit the specifications. No sign-in required.')
st.caption('Mileage is treated as kilometres by project assumption; the original files do not explicitly state the unit.')
st.write('Selected model:',report['selected_model'])
st.caption('Holdout MAE: SAR {:,.0f}. This average error is not an individual confidence interval.'.format(report['holdout']['MAE_SAR']))
values = dict(schema['example'])
options = schema['options']['Make']
values['Make'] = st.selectbox('Make',options,index=options.index(values['Make']))
values['Type'] = st.selectbox('Model',schema['model_pairs'][values['Make']])
with st.form('specifications'):
    for name in schema['categorical']:
        if name not in ['Make','Type']:
            options = schema['options'][name]
            values[name] = st.selectbox(name.replace('_',' '),options,index=options.index(values[name]))
    for name in schema['numeric']:
        label = 'Mileage (km)' if name=='Mileage' else name.replace('_',' ')
        values[name] = st.number_input(label,value=float(values[name]),min_value=0.0)
    submitted = st.form_submit_button('Estimate historical advertised price',type='primary')
if submitted:
    outside = [name for name in schema['numeric'] if not schema['ranges'][name][0]<=values[name]<=schema['ranges'][name][1]]
    if outside:
        st.error('Outside training coverage: '+', '.join(outside)+'. Check the training ranges below.')
    else:
        prediction = float(predict(pd.DataFrame([values]))[0])
        st.metric('Estimated historical advertised price','SAR {:,.0f}'.format(prediction))
        st.caption('A statistical estimate with potentially large errors; not an appraisal or a purchase recommendation.')
with st.expander('Coverage and evaluation'):
    st.json(schema['ranges'])
    st.json(report['holdout'])
    for note in report['limitations']:
        st.write('• '+note)
