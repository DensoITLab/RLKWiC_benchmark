import pandas as pd
import numpy as np
import json
import os

## combine Recommendations.csv and Scores.csv and order Recommendations.csv by context ID

df = pd.read_csv('label/Recommendations.csv',header=0,dtype={0:int,1:int,2:str,3:'int64',4:str,5:str,6:int})

df['Content'] = df['Content'].apply(lambda x: x.rstrip().lstrip().replace('"',''))

df['Recommended'] = True
df = df.rename(columns={'Recommended Entity': 'Entity'})
df_s = pd.read_csv('label/Scores.csv', header=0, dtype={0:int,1:int,2:str,4:int}, converters={3: lambda x: x.strip().lower() == 'true'})

df_s = df_s[df_s['Recommended'] == False]

df_s['Event'] = 'not recommended'
df_s['Timestamp'] = 9999999999999
df_s['Content'] = df_s['Entity'].apply(lambda x: x.split('/')[-1])

df = pd.concat([df,df_s],axis=0,ignore_index=True)
#df['id'] = 'p'+df['Participant ID'].astype(str)+'-c'+ df['Context ID'].astype(str)+'-t'+df['Timestamp'].astype(str)
#df = df.set_index('id')

sorted_df = df.sort_values(by=['Participant ID', 'Context ID', 'Timestamp'], ascending=[True, True, True])
sorted_df.to_csv('label/Recommendations_ordered.tsv',encoding='utf8',sep='\t',index=None)

recom = {}

with open('label/Recommendations_ordered.tsv',encoding='utf8') as f:
    i = 0
    p_prev = 0
    for line in f:
        i += 1
        if i == 1:
            continue
        d = line.rstrip().split('\t')
        p = int(d[0])
        c = int(d[1])
        if p != p_prev:
            df_event = pd.read_csv(f'p{p}/events.csv',header=0,dtype={1:'int64'})
            #df_context = pd.read_csv(f'p{p}/contexts.csv',header=0,dtype={5:'int64'})
            df_session = pd.read_csv(f'p{p}/sessions.csv',header=0)
            recom[f'p{p}'] = {}

        if d[2] == 'not recommended':
            #d[3] = str(df_context[df_context['id'] == np.int64(d[1])]['last_selected'].values[-1])
            events_list = df_session[df_session['context_id'] == c]['events_list'].values
            if len(events_list) == 0:
                print(f'events missing for {p} {c}')
                continue
            eid = eval(events_list[-1])[-1]
            d[3] = str(df_event[df_event['id'] == eid]['timestamp_received'].values[0])

        event_id = str(df_event[df_event['timestamp_received'] == np.int64(d[3])]['id'].values[0])
        if event_id not in recom[f'p{p}']:
            recom[f'p{p}'][event_id] = []
        recom[f'p{p}'][event_id].append({'c':c,'timestamp':int(d[3]), 'content':d[4], 'entity':d[5], 'score':int(d[6]), 'recommended':d[7].lower()=='true'})
        
        p_prev = p

for p in range(1,9):
    os.makedirs(f'p{p}/json_files',exist_ok=True)
    with open(os.path.join(f'p{p}/json_files/score.json'),'wt') as fout:
        json.dump(recom[f'p{p}'],fout,indent=2)

