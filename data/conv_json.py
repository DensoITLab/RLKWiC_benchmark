import ast
import json
import numpy as np
import os
import re
import pandas as pd
from utils import pickup_domain, normalize_app_name, time_str_to_minutes, connect_files_to_event

def read_context(context_file):
    df_context = pd.read_csv(context_file,header=0,dtype={0:int,1:int,5:'int64',6:'int64',12:int,13:int},index_col=0)
    for c in ['termvec_label','stemtermvec_label','tags','kg_resources','files','webs','DBpedia','kw_actions']:
        df_context[c] = df_context[c].fillna('{}')
        df_context[c] = df_context[c].apply(lambda x: ast.literal_eval(x))

    #df_context['files'] = df_context['files'].apply(lambda x: ['file_contents/'+str(x)+'.txt' for x in x])
    #df_context['webs'] = df_context['webs'].apply(lambda x: ['web_contents/'+str(x)+'.html' for x in x])

    return df_context

def read_session(session_file):
    df_session = pd.read_csv(session_file,header=0,dtype={1:int,2:int,3:bool},index_col=0)
    df_session['start'] = df_session['start'].apply(lambda x: pd.to_datetime(x, format="%A - %Y/%m/%d - %H:%M:%S").isoformat())
    df_session['approximate_duration'] = df_session['approximate_duration'].apply(lambda x: time_str_to_minutes(x))

    for c in range(3,len(df_session.columns)-3):
        df_session.iloc[:,c] = df_session.iloc[:,c].fillna('{}')
        df_session.iloc[:,c] = df_session.iloc[:,c].apply(lambda x: '[]' if x == 'Unknown' or x == 'nan' else x)
        df_session.iloc[:,c] = df_session.iloc[:,c].apply(lambda x: x.replace('nan',"''"))
        df_session.iloc[:,c] = df_session.iloc[:,c].apply(lambda x: ast.literal_eval(x))
    
    df_session['KW_action(s)'] = df_session['KW_action(s)'].apply(lambda x: [x for x in x if x != 'Unknown' and x != 'None'])

    return df_session


def read_term(term_file):
    return pd.read_csv(term_file,header=0,dtype={0:int},index_col=0).fillna('').to_dict(orient='index')

def read_kgresource(kg_resources,kg_spo):
    kgr = pd.read_csv(kg_resources,header=0,dtype={0:int,2:'int64',4:int},index_col=0)
    kgspo = pd.read_csv(kg_spo,header=0,dtype={0:int,1:int,2:int,3:int,4:'int64'},index_col=0)

    kgr['label'] = kgr['label'].fillna(kgr['uri'])
    kgr = kgr.to_dict(orient='index')

    for k in kgr.keys():
        triplet = []
        s = []
        p = []
        o = []
        for tri in ['s','p','o']:
            idx = (kgspo[tri] == k)
            if len(idx) == 0:
                continue
            s.extend(list(kgspo[idx]['s'].values))
            p.extend(list(kgspo[idx]['p'].values))
            o.extend(list(kgspo[idx]['o'].values))
        
        for s,p,o in zip(s,p,o):
            t = (kgr[s]['label'], kgr[p]['label'], kgr[o]['label'])
            if t not in triplet:
                triplet.append(t)
        kgr[k]['triplet'] = triplet

    
    return kgr,kgspo.to_dict(orient='index')

def read_event(event_file):
    df_event = pd.read_csv(event_file,header=0,dtype={1:'int64',2:'int64',7:int},index_col=0)
    df_event = df_event.fillna('')
    df_event['active_app'] = df_event['active_app'].apply(lambda x: normalize_app_name(x))

    return df_event

def read_file(file):
    df_file = pd.read_csv(file,header=0,dtype={0:int,1:int,4:'int64',5:int},index_col=0)
    for c in range(5,len(df_file.columns)):
        df_file.iloc[:,c] = df_file.iloc[:,c].apply(lambda x: ast.literal_eval(x))
    
    if 'title' in df_file.columns:
        df_file['title'] = df_file['title'].fillna(df_file['url'])

    return df_file

def read_score(recom_score_file):
    with open(recom_score_file,'rt') as f:
        j = json.load(f)
    return j



if __name__ == '__main__':
    # context > session > eventの順

    context_file = 'contexts.csv'
    session_file = 'sessions.csv'
    event_file = 'events.csv'
    
    term_file = 'terms.csv'
    sterm_file = 'stemterms.csv'
    
    kg_resources = 'kg_resources.csv'
    kg_spo = 'kg_spo.csv'
    
    files_file = 'files.csv'
    webs_file = 'webs.csv'

    json_dir = 'json_files'
    recom_score_file = json_dir+'/score.json'


    term = read_term(term_file)
    sterm = read_term(sterm_file)
    kgr,kgspo = read_kgresource(kg_resources,kg_spo)
    score = read_score(recom_score_file)

    def contexts1():
        context = read_context(context_file)

        context['termvec_label'] = context['termvec_label'].apply(lambda x: [(term[x[0]]['term'],x[1]) for x in x])
        context['stemtermvec_label'] = context['stemtermvec_label'].apply(lambda x: [(sterm[x[0]]['term'],x[1]) for x in x])
        context['kg_resid'] = context['kg_resid'].apply(lambda x: kgr[x])
        context['tags'] = context['tags'].apply(lambda x: [kgr[x] for x in x])
        context['kg_resources'] = context['kg_resources'].apply(lambda x: [kgr[x] for x in x])

        with open(json_dir+'/1_contexts.json',mode='w',encoding='utf8') as fout:
            json.dump(context.to_dict(orient='index'),fout,indent=2,ensure_ascii=False)


    def sessions2():
        sessions = read_session(session_file)
        sessions = sessions.to_dict(orient='index')
        
        ev_set = set([int(x) for x in score.keys()])
        for ses in sessions.keys():
            s = ev_set & set(sessions[ses]['events_list'])
            if len(s) > 0:
                sessions[ses]['recom_events_list'] = list(s)
        
        sessions_new = {}
        for ses in sessions.keys():
            s = sessions[ses]
            c = s['context_id']
            sn = s['session_number']
            if c not in sessions_new:
                sessions_new[c] = {}
            del s['context_id']
            del s['session_number']
            s['clipboard'] = s['clipboard'].replace('nan',"''")
            s['clipboard'] = s['clipboard'].replace('"','')
            if s['clipboard'] != '[]':
                s['clipboard'] = s['clipboard'][2:-2].split("', '")
            else:
                s['clipboard'] = []
            s['events_list'] = np.sort(s['events_list']).tolist() # make sure events list is in ascending order
            del s['sidebar_actions']
            del s['window_titles']
            del s['browsed_webpages']
            del s['used_apps']
            
            sessions_new[c][sn] = s
        
        with open(json_dir+'/2_sessions.json',mode='w',encoding='utf8') as fout:
            json.dump(sessions_new,fout,indent=2,ensure_ascii=False)

    def events3():
        events = read_event(event_file).to_dict(orient='index')
        for ev in score.keys():
            s = []
            for s1 in score[ev]:
                del s1['c']
                del s1['timestamp']
                s.append(s1)
            events[int(ev)]['recom'] = s

        remove_x_from_title = [
            'Google Chrome','Opera',
            'Visual Studio Code',
            'Microsoft​ Edge',
            'Personal',
            'Python',
            'Word','Excel',
            'Adobe Acrobat Reader (64-bit)',
            'Foxit PDF Reader','Foxit Reader',
            'VMware Workstation 17 Player (Non-commercial use only)',
            'Notepad'
        ]

        remove_x_from_title = [' - '+x for x in remove_x_from_title]
        regex = '|'.join(map(re.escape, remove_x_from_title))

        for event in events.values():
            event['title'] = re.sub(regex, '', event['title']).strip()
            if ' ' not in event['title'] and '/' in event['title']:
                if event['address'] == '':
                    if 'http' not in event['title']:
                        event['address'] = 'https://'+ event['title']
                    else:
                        event['address'] = event['title']
        
        for event in events.values():
            event['domain'] = pickup_domain(event['address'])

        missing_spo = []
        for ev in events.keys():
            spoid = events[ev]['spo_id']
            if spoid != '':
                spoid = int(spoid)
                if spoid in kgspo:
                    k = kgspo[spoid]
                    events[ev]['spo'] = (kgr[k['s']]['label'],kgr[k['p']]['label'],kgr[k['o']]['label'])
                else:
                    missing_spo.append(spoid)
            del events[ev]['spo_id']
        if len(missing_spo) > 0:
            print(f'WARN: missing spos {set(missing_spo)}')

        with open(json_dir+'/3_events.json',mode='w',encoding='utf8') as fout:
            json.dump(events,fout,indent=2,ensure_ascii=False)
        return events
        
    def files4():
        files = read_file(files_file)
        for t in ['path','name','content']:
            files['termvec_'+t] = files['termvec_'+t].apply(lambda x: [(term[x[0]]['term'],x[1]) for x in x])
            files['stemtermvec_'+t] = files['stemtermvec_'+t].apply(lambda x: [(sterm[x[0]]['term'],x[1]) for x in x])
            files['convec_'+t] = files['convec_'+t].apply(lambda x: [(sterm[x[0]]['term'],x[1]) for x in x])

        files['kg_resid'] = files['kg_resid'].apply(lambda x: 'no_kg' if x == 0 else kgr[x])

        files = files.to_dict(orient='index')
        with open(json_dir+'/4_files.json',mode='w',encoding='utf8') as fout:
            json.dump(files,fout,indent=2,ensure_ascii=False)
        return files

    def webs5():
        webs = read_file(webs_file)
        for t in ['title','content']:
            webs['termvec_'+t] = webs['termvec_'+t].apply(lambda x: [(term[x[0]]['term'],x[1]) for x in x])
            webs['stemtermvec_'+t] = webs['stemtermvec_'+t].apply(lambda x: [(sterm[x[0]]['term'],x[1]) for x in x])
            webs['convec_'+t] = webs['convec_'+t].apply(lambda x: [(sterm[x[0]]['term'],x[1]) for x in x])

        webs['kg_resid'] = webs['kg_resid'].apply(lambda x: 'no_kg' if x == 0 else kgr[x])

        webs = webs.to_dict(orient='index')
        with open(json_dir+'/5_webs.json',mode='w',encoding='utf8') as fout:
            json.dump(webs,fout,indent=2,ensure_ascii=False)
        return webs

    #contexts1()
    #sessions2()
    events = events3()
    files = files4()
    webs = webs5()
    events = connect_files_to_event(events,files,webs)
    with open(json_dir+'/3_events.json',mode='w',encoding='utf8') as fout:
        json.dump(events,fout,indent=2,ensure_ascii=False)
