import json
import numpy as np
from collections import Counter, defaultdict
import re

metadata = {
    'cause':defaultdict(int),
    'KW_action(s)':[],
    'domain':defaultdict(int),
    'title': defaultdict(int),
    'active_app':defaultdict(int),
    'duration(total)':{},
    'duration(in context)':{},
}

num_sessions = []
num_events = []

pattern = re.compile(r' and \d+ more page(s)?')

for p in range(1,9):
    with open(f'p{p}/json_files/3_events.json') as f:
        ev = json.load(f)
        for event in ev.values():
            c, t, d = event['cause'], event['title'], event['domain']
            assert c != ""
            metadata['cause'][c] += 1
            t = pattern.sub('', t)
            if t != "" and '@|@|@' not in t:
                metadata['title'][t] += 1
            if d != '':
                metadata['domain'][d] += 1
            if event['active_app'] != "":
                metadata['active_app'][event['active_app']] += 1

    with open(f'p{p}/json_files/2_sessions.json') as f:
        duration = 0
        duration_in = 0
        s = json.load(f)
        for c in s.keys():
            num_sessions.append(len(s[c]))
            for ses in s[c]:
                metadata['KW_action(s)'] += s[c][ses]['KW_action(s)']
                num_events.append(len(s[c][ses]['events_list']))
                if s[c][ses]['in_context']:
                    duration_in += s[c][ses]['approximate_duration']
                duration += s[c][ses]['approximate_duration']
        metadata['duration(total)'][f'p{p}'] = duration
        metadata['duration(in context)'][f'p{p}'] = duration_in

def sort_dict(d):
    return dict(sorted(d.items(), key=lambda item: item[1], reverse=True))

metadata['KW_action(s)'] = dict(Counter(metadata['KW_action(s)']).items())

for k in ['cause','domain','KW_action(s)','title','active_app']:
    metadata[k] = sort_dict(metadata[k])

#metadata['active_app_sorted'] = dict(sorted(metadata['active_app'].items(), key=lambda x: x[0].lower()))

num_events = np.array(num_events,dtype=int)
metadata['events_per_session'] = {'max': int(np.max(num_events)), 'min': int(np.min(num_events)), 'mean': np.mean(num_events)}
num_sessions = np.array(num_sessions,dtype=int)
metadata['sessions_per_context'] = {'max': int(np.max(num_sessions)), 'min': int(np.min(num_sessions)), 'mean': np.mean(num_sessions)}

with open('metadata.json',mode='wt',encoding='utf8') as fout:
    json.dump(metadata,fout,indent=2,ensure_ascii=False)

