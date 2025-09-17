import re

def pickup_domain(address):
    d = ''
    if address != '':
        if 'http://' in address or 'https://' in address:
            # url
            d = address.split('/')[2].replace('www.','')
        elif '\\' in address:
            # file (windows) e.g., C:\Users\Documents\...\A.docx --> A.docx
            d = address.split('\\')[-1]
        elif 'file:/' in address:
            d = address.split('/')[-1]
        elif 'url=' in address:
            d = address.split('%2f')[2]
        elif 'redirectUrl' in address:
            d = address.split('%2F')[2]
        elif '@|@|@' == address:
            # private info (masked)
            d = ''
        else:
            assert 0, f'unknown address format {address}'
    return d

def normalize_app_name(app_name: str) -> str:
    # 小文字化
    app = app_name.strip().lower()
    
    # 明示的な正規化辞書（必要に応じて拡張）
    normalization_dict = {
        "notepad": "Notepad",
        "notepad++": "Notepad++",
        "explorer": "Explorer",
        "winword": "Word",
        "outlook": "Outlook",
        "excel": "Excel",
        "powerpnt": "PowerPoint",
        "cmd": "Command Prompt",
        "powershell": "PowerShell",
        "python": "Python",
        "python3.10": "Python",
        "pythonw": "Python",
        "python-3.8.2-amd64": "Python",
        "python-3.11.1-amd64": "Python",
        "matlab": "MATLAB",
        "matlabwindow": "MATLAB",
        "java": "Java",
        "javaw": "Java",
        "foxitpdfreader": "FoxitPDFReader",
        "foxitreader": "FoxitPDFReader",
        "foxitpdfreaderupdater": "FoxitPDFReader",
        "code": "VSCode",
        "codesetup-stable-4cb974a7aed77a74c7813bdccd99ee0d04901215": "VSCode",
        "codesetup-stable-695af097c7bd098fbf017ce3ac85e09bbc5dda06": "VSCode",
        "vscodeusersetup-x64-1.78.2": "VSCode",
        "vscodeusersetup-x64-1.79.1": "VSCode",
        "chrome": "Chrome",
        "msedge": "Edge",
        "opera": "Opera",
        "acrobat": "Acrobat",
        "cspaces": "Cspaces",
        "shellexperiencehost": "ShellExperienceHost",
        "searchapp": "SearchApp",
        "windowsterminal": "Windows Terminal",
        "googledrivefs": "Google Drive",
        "screenclippinghost": "ScreenClippingHost",
        "eduroam-w10-rkl": "Eduroam",
        "openvpn-gui": "OpenVPN",
        "kmplayer64": "KMPlayer",
        "captureone23.win.16.2.2.1406" : "CaptureOne",
        "pycharm64" : "pycharm",
        "py" : "Python",
        "werfault" : "WerFault",
        "slack" : "Slack",
        "wmplayer" : "Windows Media Player",
        "vmplayer" : "VM Player",
    }
    
    # 前方一致などのルール（例: “python-” で始まる → Python）
    prefix_rules = [
        (r'^python-', 'Python'),
        (r'^foxit', 'FoxitPDFReader'),
        (r'^code(setup)?', 'VSCode'),
    ]
    
    # まず辞書で正規化
    if app in normalization_dict:
        return normalization_dict[app]
    
    # パターンによる補助
    for pattern, replacement in prefix_rules:
        if re.match(pattern, app):
            return replacement

    # 見つからない場合はタイトルケースで返す（例: "spotify" → "Spotify"）
    return app_name.strip()

def time_str_to_minutes(time_str):
    pattern = r'(?:(\d+)\s*hours?)?\s*(?:and\s*)?(\d+)?\s*mins?'
    match = re.search(pattern, time_str)
    
    hours = int(match.group(1)) if match and match.group(1) else 0
    minutes = int(match.group(2)) if match and match.group(2) else 0
    
    total_minutes = hours * 60 + minutes
    return total_minutes


def connect_files_to_event(ev,files,webs):
    ev_processed = {}
    for k in ev.keys():
        t = ev[k]['timestamp_processed']
        if t not in ev_processed:
            ev_processed[t] = []
        c = ev[k]['cause']
        ev_processed[t].append((c,k))

    #print(ev_processed)

    file_processed = {}
    for k in files.keys():
        t = files[k]['created']
        assert t not in file_processed
        file_processed[t] = k

    #print(file_processed)

    for t in file_processed.keys():
        if len(ev_processed[t]) == 1:
            ev[ev_processed[t][0][1]]['file'] = file_processed[t]
        else:
            assert 0, f'same timestamp {t} for multiple events {ev_processed[t]}'

    web_processed = {}
    for k in webs.keys():
        t = webs[k]['created']
        assert t not in web_processed
        web_processed[t] = k

    #print(web_processed)

    for t in web_processed.keys():
        if len(ev_processed[t]) == 1:
            ev[ev_processed[t][0][1]]['web'] = web_processed[t]
        else:
            assert 0, f'same timestamp {t} for multiple events {ev_processed[t]}'
    
    return ev

